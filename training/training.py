#!/usr/bin/env python3
"""
MONAS — ALL-IN-ONE LOCAL FINETUNE OMNIVOICE (GIỌNG NỮ BẮC + ANH-VIỆT + CẢM XÚC)
Thiết kế riêng cho PC Windows 16GB VRAM + 48GB RAM + Ổ đĩa giới hạn 100GB.

Chạy: python training.py  (script tự tạo .venv rồi tự chạy lại trong .venv)

- Step 1 : tự cắt VAD + Seed-VC đồng bộ giọng nữ Bắc + lọc chất lượng -> final_train_manifest.json
- Step 2 : trộn 85/15 (fp32 CPU, lưu bf16) + trích audio tokens bằng pipeline chính thức của
           omnivoice (Higgs 24kHz, 8 codebook) -> workspace_monas/tokens/data.lst
- Step 3 : train LoRA bằng `python -m omnivoice.cli.train` (config-driven, resume chuẩn
           checkpoint-<step>), bọc Thermal Guard 72°C -> 62°C và Power Limit GPU
- Step 4 : gộp LoRA bằng `python -m omnivoice.cli.merge_lora` + nghe thử 4 câu test

Mọi bước nặng đều do package `omnivoice` upstream lo, không tự viết lại forward/collator.
"""

import os
import sys
from pathlib import Path

# ==============================================================================
# KHÓA TOÀN BỘ CACHE VÀO CÙNG Ổ DỰ ÁN (PHẢI CHẠY TRƯỚC KHI IMPORT THƯ VIỆN ML)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["HF_DATASETS_CACHE"] = str(CACHE_DIR / "huggingface" / "datasets")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
os.environ["SPEECHBRAIN_CACHE"] = str(CACHE_DIR / "speechbrain")
os.environ["PIP_NO_CACHE_DIR"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# transformers>=5 tự tải hub-kernel (liger) -> cần triton, không có trên Windows
os.environ.setdefault("USE_HUB_KERNELS", "NO")
if os.name == "nt":
    # webdataset.gopen hiểu "D:\\..." là URL scheme "d" -> đọc shard .tar trên Windows sẽ lỗi
    # "no gopen handler defined". Rewrite drive-letter -> file: để nó mở file cục bộ.
    os.environ.setdefault("GOPEN_REWRITE", r"^([A-Za-z]):=file:\1:")

import argparse
import atexit
import ctypes
import gc
import json
import math
import re
import shutil
import subprocess
import time

# ==============================================================================
# 0. CẤU HÌNH TRUNG TÂM — MONAS
# ==============================================================================
VENV_DIR = BASE_DIR / ".venv"
REPOS_DIR = BASE_DIR / "repos"
WORK_DIR = BASE_DIR / "workspace_monas"
SETUP_MARKER = VENV_DIR / ".monas_setup_v3"
CUDA_INDEX = "https://download.pytorch.org/whl/cu128"  # RTX 50xx (sm_120) cần cu128

CONFIG = {
    "assistant_name": "Monas",
    "vn_model_id": "splendor1811/omnivoice-vietnamese",
    "base_model_id": "k2-fsa/OmniVoice",
    "merge_vn_ratio": 0.85,  # 85% OmniVoice-VN + 15% OmniVoice gốc (trộn fp32 trên RAM, lưu bf16)
    "sample_rate": 24000,
    # Ngân sách dữ liệu (3.5 giờ sạch: ~1.5 GB WAV PCM_16, rất gọn cho ổ 100GB)
    "target_hours": 3.5,
    "ratios": {
        "vn_replay": 0.30,  # Tiếng Việt trung tính giọng nữ Bắc gốc
        "vn_emotion": 0.30,  # Tiếng Việt cảm xúc đồng bộ giọng nữ Bắc
        "en_paralinguistic": 0.25,  # Tiếng Anh có [laughter], [sigh], [surprise-*]
        "code_switch": 0.15,  # Pha trộn Anh-Việt chủ đề trợ lý PC
    },
    "min_sec": 2.5,
    "max_sec": 11.0,
    "scan_report_every": 200,  # in tiến độ khi stream dataset (item)
    "max_miss_streak": 4000,  # bỏ nguồn nếu quét liên tiếp ngần này item không match
    "min_speaker_sim": 0.78,
    # === BẢO VỆ Ổ ĐĨA 100GB ===
    "min_free_disk_gb": 8.0,  # Tự dừng an toàn nếu ổ còn dưới 8 GB trống
    "keep_last_n_checkpoints": 2,  # omnivoice.cli.train tự xoay vòng checkpoint-<step>
    # === BẢO VỆ GPU ===
    "max_temp_c": 72,  # Chạm 72°C -> tự động tạm dừng (suspend) tiến trình train
    "resume_temp_c": 62,  # Hạ xuống 62°C -> tự động chạy tiếp
    "step_cooldown_sec": 0.25,  # Nghỉ 250ms sau mỗi optimizer step (Step 1 dùng)
    "vc_cooldown_sec": 0.20,  # Nhịp nghỉ khi sinh dữ liệu
    "seed_vc_steps": 25,  # diffusion steps của Seed-VC (25 = chất lượng; 15 nhanh hơn ~40%)
    # === LORA / TRAIN — khớp đúng field của omnivoice.training.config.TrainingConfig ===
    # OmniVoice chỉ ~0.63B (Qwen3-0.6B + audio head) nên 16GB VRAM là quá dư.
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lr": 1e-4,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "epochs": 12,
    "samples_per_step": 32,  # ước lượng để quy đổi epoch -> steps
    "batch_tokens": 8192,
    "grad_accum": 1,
    "num_workers": 2,
    "max_sample_tokens": 2000,
    "min_sample_tokens": 50,
    "max_batch_size": 64,
    "save_steps": 200,
    "logging_steps": 20,
    "warmup_ratio": 0.03,
    "attn_implementation": "sdpa",
}

# --- TAG CHÍNH THỨC của OmniVoice: regex _NONVERBAL_PATTERN trong omnivoice/models/omnivoice.py ---
OFFICIAL_TAGS = (
    "[laughter]",
    "[sigh]",
    "[confirmation-en]",
    "[question-en]",
    "[question-ah]",
    "[question-oh]",
    "[question-ei]",
    "[question-yi]",
    "[surprise-ah]",
    "[surprise-oh]",
    "[surprise-wa]",
    "[surprise-yo]",
    "[dissatisfaction-hnn]",
)

# Cảm xúc dataset -> chỉ map sang tag chính thức; không có tag tương ứng thì để trống.
# Âm sắc cảm xúc vẫn được giữ vì Seed-VC chuyển giọng theo prosody của clip nguồn.
EMOTION_MAP = {
    "laugh": "[laughter]",
    "laughing": "[laughter]",
    "sigh": "[sigh]",
    "sighing": "[sigh]",
    "surprise": "[surprise-ah]",
    "surprised": "[surprise-ah]",
}

INLINE_TAG_NORMALIZER = {
    r"\[laugh(?:ter|ing|s)?\]|<laugh>|\(laugh(?:s|ing)?\)": "[laughter]",
    r"\[chuckle\]|<chuckle>|\(chuckle\)": "[laughter]",
    r"\[sigh(?:ing)?\]|<sigh>|\(sigh(?:ing)?\)": "[sigh]",
    # Tag cũ không được upstream hỗ trợ -> xoá hẳn, tránh model đọc thành chữ
    r"\[(?:neutral|happy|sad|sadness|serious|tired|angry|joy|excited|calm|whisper)\]": "",
    r"\[(?:cry(?:ing)?|sob)\]|<cry>": "",
    r"\[breath(?:ing)?\]|\[gasp\]|<breath>": "",
}

CODE_SWITCH_SAMPLES = [
    "[sigh] Sếp ơi, file server chấm py lại bị timeout ở hàm async rồi.",
    "Monas mở xong VS Code và pull nhánh main mới nhất về cho sếp rồi nhé!",
    "Khoan đã, RAM máy đang lên chín mươi hai phần trăm, Chrome ngốn tới sáu ghi đấy.",
    "CPU đang ở mức ba mươi lăm phần trăm, nhiệt độ GPU ổn định quanh năm mươi tám độ.",
    "[laughter] Đỉnh thật đấy, toàn bộ bốn test case vừa chạy pass hết không lỗi nào luôn!",
    "[sigh] Làm xuyên từ sáng đến giờ rồi, sếp nghỉ tay để Monas bật chút nhạc lo-fi nhé.",
    "Nghe giọng sếp hôm nay mệt lắm rồi, mấy lỗi docker đó để mai xử lý tiếp cũng được mà.",
    "Cảnh báo nhé, lệnh này sẽ xóa sạch thư mục build hiện tại, sếp xác nhận chắc chắn chứ?",
    "Monas đã đẩy task debug này sang Sub-Agent qua chín router chạy ngầm rồi nhé.",
    "Okay sếp, để Monas mở Terminal, kích hoạt môi trường Python rồi chạy script ngay.",
]

TEST_CASES = {
    "01_vn_neutral": "Monas đã kiểm tra xong, bộ nhớ còn trống tám ghi và nhiệt độ GPU hoàn toàn ổn định.",
    "02_vn_emotion": "[sigh] Haizz, lại tràn bộ nhớ nữa rồi. [laughter] Nhưng không sao, Monas vừa dọn xong hết cho sếp rồi đấy!",
    "03_en_same_voice": "[laughter] Monas is online and all systems are running smoothly. [sigh] Just try not to open fifty Chrome tabs again, okay?",
    "04_code_switch": "[sigh] Sếp ơi, file server chấm py bị timeout ở hàm async, để Monas đẩy qua Sub-Agent xử lý ngay nhé.",
}

GPU_POWER_STATE = {"applied": False, "default_w": None}


# ==============================================================================
# TIỆN ÍCH GIÁM SÁT Ổ ĐĨA 100GB & NHIỆT ĐỘ GPU
# ==============================================================================
def get_free_disk_gb() -> float:
    return shutil.disk_usage(BASE_DIR).free / (1024**3)


def check_disk_space(min_free_gb: float = None, context: str = ""):
    limit = CONFIG["min_free_disk_gb"] if min_free_gb is None else min_free_gb
    free_gb = get_free_disk_gb()
    if free_gb < limit:
        raise RuntimeError(
            f"[DISK GUARD - {context}] Ổ đĩa chỉ còn {free_gb:.2f} GB trống (dưới ngưỡng an toàn {limit:.1f} GB). "
            "Hãy chạy mục [C] Dọn dẹp file tạm trên menu trước khi tiếp tục!"
        )
    return free_gb


def folder_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024**3)


def make_gpu_thermal_guard():
    """Khởi tạo bộ giám sát nhiệt độ & công suất GPU (chỉ gọi bên trong .venv)."""
    nvml_handle = None
    try:
        import pynvml

        pynvml.nvmlInit()
        nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        pass

    def read_stats():
        if nvml_handle is None:
            return None, None, None
        import pynvml

        t = pynvml.nvmlDeviceGetTemperature(nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
        pw = pynvml.nvmlDeviceGetPowerUsage(nvml_handle) / 1000.0
        util = pynvml.nvmlDeviceGetUtilizationRates(nvml_handle).gpu
        return t, pw, util

    def pace_and_cool(cooldown_sec: float = None):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cd = CONFIG["step_cooldown_sec"] if cooldown_sec is None else cooldown_sec
        if cd > 0:
            time.sleep(cd)
        temp, pw, _ = read_stats()
        if temp is not None and temp >= CONFIG["max_temp_c"]:
            print(
                f"\n[Thermal Guard] GPU chạm {temp}°C ({pw:.0f}W) -> Tạm nghỉ làm mát về {CONFIG['resume_temp_c']}°C..."
            )
            while True:
                time.sleep(3.0)
                curr_t, _, _ = read_stats()
                if curr_t is None or curr_t <= CONFIG["resume_temp_c"]:
                    print(f"[Thermal Guard] GPU đã mát ({curr_t}°C) -> Tiếp tục!")
                    break

    return read_stats, pace_and_cool


# ==============================================================================
# GHI CHÚ API OMNIVOICE (0.2.x) — dùng đúng hàm upstream, không tự viết forward
# ==============================================================================
# - Load     : from omnivoice import OmniVoice
#              OmniVoice.from_pretrained(path, device_map="cuda", dtype=torch.bfloat16)
#              (train=True chỉ nạp LLM + audio head, không nạp tokenizer/audio codec)
# - Sinh thử : model.generate(text=..., voice_clone_prompt=vp, num_step=8) -> list[np.ndarray]
# - Voice    : model.create_voice_clone_prompt(ref_audio=..., ref_text=...)
# - Train    : Không gọi forward thủ công. omnivoice.cli.train lo toàn bộ
#              (input_ids đã fuse text+audio token, nhãn, collator, loss, optimizer).
# - LoRA     : modules_to_save mặc định đúng là ["audio_embeddings", "audio_heads"]
#              (KHÔNG phải embed_tokens/lm_head như script cũ).
# - Audio    : token do HiggsAudioV2TokenizerModel (bosonai/higgs-audio-v2-tokenizer)
#              sinh ra: 24 kHz, 8 codebook, vocab 1025. Không có model.encode_audio().



# ==============================================================================
# STEP 0A: TỰ TẠO .VENV, CÀI THƯ VIỆN AN TOÀN CUDA & TỰ CHẠY LẠI TRONG .VENV
# ==============================================================================
def get_venv_python() -> Path:
    return (
        (VENV_DIR / "Scripts" / "python.exe")
        if os.name == "nt"
        else (VENV_DIR / "bin" / "python")
    )


def is_running_in_target_venv() -> bool:
    venv_py = get_venv_python()
    return venv_py.exists() and Path(sys.executable).resolve() == venv_py.resolve()


def run_cmd(cmd, desc="", cwd=None):
    if desc:
        print(f"\n[CMD] {desc}...")
    subprocess.run(cmd, check=True, cwd=cwd)


def install_filtered_requirements(venv_py: Path, req_file: Path):
    """Lọc bỏ các gói lõi (torch/transformers/peft...) để Seed-VC không ghi đè PyTorch CUDA 12.4."""
    # Không cho seed-vc ghi đè bộ lõi (đặc biệt numpy: req pin 1.26.4)
    protected = (
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "numpy",
        "scipy",
        "huggingface-hub",
        "soundfile",
        "librosa",
    )
    # Chỉ cần phần suy luận của seed-vc; UI/eval kéo theo cả trăm MB vô ích
    skipped = (
        "gradio",
        "modelscope",
        "funasr",
        "resemblyzer",
        "freesimplegui",
        "sounddevice",
        "jiwer",
        "wetextprocessing",
    )
    filtered_lines = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg_name = re.split(r"[=<>!~\[\s]", line, maxsplit=1)[0].strip().lower()
        if pkg_name in protected or pkg_name in skipped:
            continue
        filtered_lines.append(line)

    if not filtered_lines:
        return
    tmp_req = CACHE_DIR / "seedvc_req_safe.txt"
    tmp_req.write_text("\n".join(filtered_lines), encoding="utf-8")
    run_cmd(
        [str(venv_py), "-m", "pip", "install", "--no-cache-dir", "-r", str(tmp_req)],
        "Cài phụ thuộc Seed-VC (đã bảo vệ PyTorch CUDA)",
    )


def bootstrap_venv_and_relaunch(force_reinstall: bool = False):
    check_disk_space(min_free_gb=25.0, context="Step 0 Setup")
    if not ((3, 10) <= sys.version_info[:2] < (3, 14)):
        print(
            f"[LỖI] Python {sys.version_info.major}.{sys.version_info.minor} không có wheel torch 2.8/cu128. "
            "Hãy chạy lại bằng Python 3.11 hoặc 3.12 (vd: `py -3.12 training.py`)."
        )
        sys.exit(1)

    if not shutil.which("git"):
        print("[LỖI] Máy chưa cài Git. Hãy cài Git for Windows rồi chạy lại.")
        sys.exit(1)

    venv_py = get_venv_python()
    if not venv_py.exists():
        run_cmd(
            [sys.executable, "-m", "venv", str(VENV_DIR)],
            f"Tạo môi trường ảo tại {VENV_DIR}",
        )

    if force_reinstall or not SETUP_MARKER.exists():
        run_cmd(
            [
                str(venv_py),
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--upgrade",
                "pip",
            ],
            "Cập nhật pip",
        )
        run_cmd(
            [
                str(venv_py),
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "torch==2.8.0",
                "torchaudio==2.8.0",
                "--index-url",
                CUDA_INDEX,
            ],
            "Cài PyTorch 2.8 + TorchAudio (CUDA 12.8 — bắt buộc cho RTX 50xx / sm_120)",
        )

        run_cmd(
            [
                str(venv_py),
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                # PyPI 0.2.1 KHÔNG có LoRA (thiếu utils/lora.py + cli/merge_lora.py)
                # -> cài từ git, ghim commit đã kiểm tra chạy được
                "omnivoice @ git+https://github.com/k2-fsa/OmniVoice@4d5ed0f0621507e8aebd4560bde316549e85c553",
                "peft>=0.20.0",
                "datasets>=3.2.0",
                "soundfile",
                "librosa",
                "faster-whisper",
                "silero-vad",
                "speechbrain",
                "nvidia-ml-py",
                "psutil",
                "tqdm",
                "huggingface_hub",
                "tensorboard",  # omnivoice.cli.train dùng log_with="tensorboard"
            ],
            "Cài omnivoice (train + LoRA + Higgs tokenizer), Audio, Lọc giọng, Giám sát GPU",
        )

        REPOS_DIR.mkdir(parents=True, exist_ok=True)
        seedvc_repo = REPOS_DIR / "seed-vc"

        if not seedvc_repo.exists():
            run_cmd(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://github.com/Plachtaa/seed-vc.git",
                    str(seedvc_repo),
                ],
                "Clone Plachtaa/seed-vc (shallow)",
            )
        if (seedvc_repo / "requirements.txt").exists():
            install_filtered_requirements(venv_py, seedvc_repo / "requirements.txt")

        # Xác nhận PyTorch CUDA chạy được thật trên kiến trúc GPU này (chặn lỗi "no kernel image")
        verify_code = (
            "import torch, omnivoice, transformers;"
            "assert torch.cuda.is_available(), 'CUDA không khả dụng!';"
            "print('torch', torch.__version__, '| cuda', torch.version.cuda,"
            " '| gpu', torch.cuda.get_device_name(0),"
            " '| cc', torch.cuda.get_device_capability(0),"
            " '| omnivoice', omnivoice.__version__, '| transformers', transformers.__version__);"
            "x = torch.ones(8, device='cuda').add_(1); assert x.sum().item() == 16, 'kernel CUDA sai arch'"
        )
        run_cmd([str(venv_py), "-c", verify_code], "Xác minh PyTorch CUDA + omnivoice trong .venv")

        SETUP_MARKER.write_text("ok_v3", encoding="utf-8")
        print(
            f"\n[Step 0] Thiết lập .venv hoàn tất! Ổ đĩa còn trống: {get_free_disk_gb():.1f} GB.\n"
        )

    forwarded = [a for a in sys.argv[1:] if a != "--reinstall"]
    sys.exit(subprocess.call([str(venv_py), str(Path(__file__).resolve()), *forwarded]))


# ==============================================================================
# STEP 0B: GIỚI HẠN CÔNG SUẤT GPU & TỰ KHÔI PHỤC KHI THOÁT
# ==============================================================================
def is_admin() -> bool:
    if os.name == "nt":
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return False
    return os.geteuid() == 0


def query_gpu_power_info():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,power.default_limit,power.min_limit,power.max_limit,power.limit,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .splitlines()[0]
        )
        parts = [p.strip() for p in out.split(",")]
        _f = lambda v: None if ("N/A" in v or not v) else float(v)
        return {
            "name": parts[0],
            "default_w": _f(parts[1]),
            "min_w": _f(parts[2]),
            "max_w": _f(parts[3]),
            "current_w": _f(parts[4]),
            "temp_c": _f(parts[5]),
        }
    except Exception:
        return None


def restore_gpu_power_limit():
    if GPU_POWER_STATE["applied"] and GPU_POWER_STATE["default_w"] is not None:
        w = int(round(GPU_POWER_STATE["default_w"]))
        try:
            subprocess.run(
                ["nvidia-smi", "-pl", str(w)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"\n[GPU Guard] Đã khôi phục Power Limit GPU về mặc định ({w}W).")
        except Exception:
            pass
        GPU_POWER_STATE["applied"] = False


def step0_configure_gpu_limit(non_interactive_pct=None):
    info = query_gpu_power_info()
    print("\n" + "=" * 70)
    print(
        f"MONAS STEP 0: BẢO VỆ GPU & KIỂM TRA Ổ ĐĨA (Còn trống: {get_free_disk_gb():.1f} GB)"
    )
    print("=" * 70)
    if not info:
        print("[Lưu ý] Không thấy nvidia-smi. Dùng Thermal Guard phần mềm.")
        return

    print(f"GPU      : {info['name']} | Nhiệt hiện tại: {info['temp_c']}°C")
    print(
        f"Công suất: {info['current_w']}W | Mặc định: {info['default_w']}W | Dải: {info['min_w']}W - {info['max_w']}W"
    )

    if info["default_w"] is None or info["min_w"] is None:
        print(
            "[Lưu ý] Card/Driver này khóa chỉnh Watt qua nvidia-smi -> Dùng Thermal Guard + Cooldown."
        )
        return

    w70 = max(int(info["min_w"]), int(round(info["default_w"] * 0.70)))
    w75 = max(int(info["min_w"]), int(round(info["default_w"] * 0.75)))
    w80 = max(int(info["min_w"]), int(round(info["default_w"] * 0.80)))

    if not is_admin():
        print(
            "\n[Lưu ý] Terminal không có quyền Admin nên không gọi được `nvidia-smi -pl`."
        )
        print(
            f"        Mẹo: Mở PowerShell quyền Administrator để khóa {w70}W–{w75}W, hoặc dùng MSI Afterburner."
        )
        print(
            f"        (Script vẫn tự giữ nhiệt tối đa {CONFIG['max_temp_c']}°C và tự suspend khi GPU chạm {CONFIG['max_temp_c']}°C.)"
        )
        return

    if non_interactive_pct is not None:
        target_w = max(
            int(info["min_w"]),
            min(
                int(info["max_w"]),
                int(round(info["default_w"] * non_interactive_pct / 100)),
            ),
        )
    else:
        print("\nChọn giới hạn công suất GPU (tự trả về mặc định khi thoát):")
        print(f"  1. 70% ({w70}W) - Siêu mát, êm quạt (Khuyên dùng)")
        print(f"  2. 75% ({w75}W) - Cân bằng nhiệt và tốc độ")
        print(f"  3. 80% ({w80}W) - Nhanh hơn")
        print("  4. Tự nhập số Watt")
        print("  5. Giữ nguyên hiện tại")
        choice = input("Chọn [1-5] (Enter = 1): ").strip() or "1"
        if choice == "1":
            target_w = w70
        elif choice == "2":
            target_w = w75
        elif choice == "3":
            target_w = w80
        elif choice == "4":
            raw_w = input(
                f"Nhập Watt ({int(info['min_w'])} - {int(info['max_w'])}): "
            ).strip()
            target_w = max(int(info["min_w"]), min(int(info["max_w"]), int(raw_w)))
        else:
            return

    try:
        subprocess.run(["nvidia-smi", "-pl", str(target_w)], check=True)
        GPU_POWER_STATE["applied"] = True
        GPU_POWER_STATE["default_w"] = info["default_w"]
        atexit.register(restore_gpu_power_limit)
        print(
            f"[GPU Guard] Đã khóa Power Limit ở {target_w}W (tự trả {int(info['default_w'])}W khi thoát)."
        )
    except Exception as e:
        print(
            f"[Cảnh báo] Không đặt được Power Limit ({e}). Dùng Thermal Guard phần mềm."
        )


# ==============================================================================
# CÁC HÀM TIỆN ÍCH CHUNG
# ==============================================================================
def ensure_work_dirs():
    subs = [
        "preview_speakers",
        "raw_anchor",
        "raw_vn_replay",
        "raw_to_vc",
        "vc_synced",
        "code_switch",
        "tokens",
        "base_85_15",
        "lora_out",
        "eval_outputs",
        "exported_model",
    ]
    for s in subs:
        (WORK_DIR / s).mkdir(parents=True, exist_ok=True)


def open_folder_in_explorer(folder: Path):
    if os.name == "nt":
        try:
            os.startfile(str(folder))
        except Exception:
            pass


def _stream_dataset(path: str, split: str = "train"):
    """load_dataset streaming + tắt decode audio (datasets 5 cần torchcodec nếu decode).

    Trả về {"bytes","path"} -> load_audio_field() tự giải mã bằng soundfile.
    """
    from datasets import Audio, load_dataset

    ds = load_dataset(path, split=split, streaming=True)
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass  # dataset không có cột audio chuẩn -> để nguyên
    return ds


def make_stream_reporter(label: str):
    """In tiến độ khi stream dataset: quét bao nhiêu item, gom được bao nhiêu giây."""
    state = {"i": 0, "t0": time.time()}

    def bump(acc_sec: float):
        state["i"] += 1
        i = state["i"]
        if i % CONFIG["scan_report_every"] == 0:
            el = time.time() - state["t0"]
            print(
                f"  [{label}] quét {i} item | gom {acc_sec / 60:.1f} phút | "
                f"{el:.0f}s ({i / max(el, 1):.0f} item/s)"
            )
        return i

    return bump


def load_audio_field(audio_field):
    """datasets streaming trả audio = {"bytes", "path"} (KHÔNG có array/sampling_rate)."""
    import io as _io

    import numpy as _np
    import soundfile as _sf

    if isinstance(audio_field, dict):
        raw = audio_field.get("bytes")
        if raw is not None:
            arr, sr = _sf.read(_io.BytesIO(raw), dtype="float32", always_2d=False)
            return _np.asarray(arr, dtype=_np.float32), int(sr)
        if audio_field.get("array") is not None:
            return (
                _np.asarray(audio_field["array"], dtype=_np.float32),
                int(audio_field["sampling_rate"]),
            )
    raise ValueError(f"Không đọc được field audio: {type(audio_field)}")


def normalize_tags(text: str) -> str:
    for pat, repl in INLINE_TAG_NORMALIZER.items():
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)

    def _drop_unknown(m):
        tag = m.group(0)
        return tag if tag.lower() in {t.lower() for t in OFFICIAL_TAGS} else ""

    # chỉ xoá dạng [Word]/[word-word]; phoneme [B EY1 S] và pinyin [ni3] không khớp regex này
    text = re.sub(r"\[[A-Za-z][A-Za-z-]*\]", _drop_unknown, text)
    return re.sub(r"\s+", " ", text).strip()


# ==============================================================================
# STEP 1: CHỌN GIỌNG NỮ BẮC, STREAM 4 NGUỒN, SEED-VC CHIA LÔ MÁT GPU & LỌC
# ==============================================================================
def step1_preview_speakers(limit: int = 10):
    import soundfile as sf

    ensure_work_dirs()
    check_disk_space(context="Step 1A Preview")
    out_dir = WORK_DIR / "preview_speakers"
    print(
        f"\n[Step 1A] Đang stream {limit} mẫu giọng từ dolly-vn/dolly-audio-1000h-vietnamese..."
    )
    ds = _stream_dataset("dolly-vn/dolly-audio-1000h-vietnamese")
    seen = set()
    for item in ds:
        spk = str(
            item.get("speaker_id")
            or item.get("speaker")
            or item.get("voice_id")
            or "unknown"
        )
        arr, sr = load_audio_field(item["audio"])
        dur = len(arr) / sr
        if spk not in seen and 4.0 <= dur <= 7.0:
            seen.add(spk)
            safe_spk = re.sub(r"[^a-zA-Z0-9_-]", "_", spk)
            wav_file = out_dir / f"speaker_{safe_spk}.wav"
            sf.write(wav_file, arr, sr, subtype="PCM_16")
            print(
                f"  [{len(seen)}/{limit}] Speaker ID = {spk} ({dur:.1f}s) -> {wav_file.name}"
            )
        if len(seen) >= limit:
            break

    print(f"\nĐã lưu mẫu nghe thử tại: {out_dir}")
    open_folder_in_explorer(out_dir)


def _patch_seedvc_hub_compat():
    """BigVGAN vendored của seed-vc dùng API huggingface_hub cũ (proxies/resume_download)."""
    import huggingface_hub as _hh

    _orig = _hh.hf_hub_download

    def _dl(*args, **kw):
        kw.pop("proxies", None)
        kw.pop("resume_download", None)
        return _orig(*args, **kw)

    _hh.hf_hub_download = _dl
    try:
        from modules.bigvgan import bigvgan as _bg
    except Exception:
        return  # repo không có bigvgan (bản seed-vc khác) -> bỏ qua

    _bg.hf_hub_download = _dl
    _orig_from = _bg.BigVGAN._from_pretrained.__func__

    def _from_pretrained(
        cls,
        *,
        model_id,
        revision=None,
        cache_dir=None,
        force_download=False,
        proxies=None,
        resume_download=None,
        local_files_only=False,
        token=None,
        **kw,
    ):
        return _orig_from(
            cls,
            model_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            resume_download=resume_download,
            local_files_only=local_files_only,
            token=token,
            **kw,
        )

    _bg.BigVGAN._from_pretrained = classmethod(_from_pretrained)


def run_seed_vc(source_dir: Path, anchor_wav: Path, out_dir: Path):
    """Đồng bộ giọng bằng Seed-VC, nạp model 1 LẦN rồi convert từng file (API chính thức)."""
    import numpy as np
    import soundfile as sf
    from tqdm import tqdm

    repo = REPOS_DIR / "seed-vc"
    if not (repo / "seed_vc_wrapper.py").exists():
        raise FileNotFoundError(
            "Thiếu repos/seed-vc/seed_vc_wrapper.py. Chạy lại `python training.py --reinstall` để clone."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    _patch_seedvc_hub_compat()

    todo = [
        f
        for f in sorted(source_dir.glob("*.wav"))
        if not (out_dir / f"{f.stem}.wav").exists()
    ]
    if not todo:
        print("[Seed-VC] Toàn bộ file đã đồng bộ giọng từ trước -> Bỏ qua.")
        return
    print(
        f"[Seed-VC] Đồng bộ {len(todo)}/{len(list(source_dir.glob('*.wav')))} file "
        "(f0-condition, 44.1 kHz, model nạp 1 lần)..."
    )

    from seed_vc_wrapper import SeedVCWrapper

    vc = SeedVCWrapper()
    sr = int(getattr(vc, "sr_f0", 44100))
    _, pace_and_cool = make_gpu_thermal_guard()
    try:
        for i, f in enumerate(tqdm(todo, desc="Seed-VC"), 1):
            if i % 50 == 0:
                check_disk_space(context=f"Seed-VC {i}/{len(todo)}")
            wav = vc.convert_voice(
                str(f),
                str(anchor_wav),
                diffusion_steps=CONFIG["seed_vc_steps"],
                inference_cfg_rate=0.7,
                f0_condition=True,
                stream_output=False,
            )
            sf.write(
                out_dir / f"{f.stem}.wav",
                np.asarray(wav, dtype=np.float32).reshape(-1),
                sr,
                subtype="PCM_16",
            )
            pace_and_cool(cooldown_sec=CONFIG["vc_cooldown_sec"])
    finally:
        del vc
        gc.collect()


def step1_build_dataset(selected_speaker: str):
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from faster_whisper import WhisperModel
    from silero_vad import get_speech_timestamps, load_silero_vad
    from speechbrain.inference.speaker import EncoderClassifier
    from tqdm import tqdm

    ensure_work_dirs()
    check_disk_space(min_free_gb=15.0, context="Step 1B Dataset")
    sr_target = CONFIG["sample_rate"]
    vad_model = load_silero_vad()

    def normalize_and_trim(audio_arr, orig_sr, pad_ms=120):
        arr = np.asarray(audio_arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if orig_sr != sr_target:
            arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=sr_target)

        arr_16k = librosa.resample(arr, orig_sr=sr_target, target_sr=16000)
        ts = get_speech_timestamps(
            torch.from_numpy(arr_16k), vad_model, sampling_rate=16000
        )
        if ts:
            s0 = max(0, int((ts[0]["start"] / 16000 - pad_ms / 1000) * sr_target))
            s1 = min(len(arr), int((ts[-1]["end"] / 16000 + pad_ms / 1000) * sr_target))
            arr = arr[s0:s1]

        peak = np.max(np.abs(arr)) + 1e-8
        return (arr / peak * 0.89).astype(np.float32)

    def save_clip(rec_list, path, arr, text, group):
        dur = len(arr) / sr_target
        if not (CONFIG["min_sec"] <= dur <= CONFIG["max_sec"]):
            return 0.0
        sf.write(path, arr, sr_target, subtype="PCM_16")
        rec_list.append(
            {
                "audio": str(path),
                "text": text.strip(),
                "duration": round(dur, 2),
                "group": group,
            }
        )
        return dur

    anchor_wav = WORK_DIR / "raw_anchor" / "anchor_monas.wav"
    anchor_txt = WORK_DIR / "raw_anchor" / "anchor_monas.txt"
    vn_manifest_p = WORK_DIR / "vn_replay_manifest.json"
    tovc_manifest_p = WORK_DIR / "to_vc_manifest.json"

    # 1. Tập Replay tiếng Việt (30%) + chọn Anchor Monas (có resume nếu đã tải xong)
    if vn_manifest_p.exists() and anchor_wav.exists():
        vn_replay = json.loads(vn_manifest_p.read_text(encoding="utf-8"))
        print(
            f"[Step 1] Đã có sẵn VN Replay ({len(vn_replay)} clip) + anchor_monas.wav -> Bỏ qua tải lại."
        )
    else:
        target_vn_sec = CONFIG["target_hours"] * 3600 * CONFIG["ratios"]["vn_replay"]
        vn_replay, acc = [], 0.0
        best_anchor = {"diff": 999.0, "arr": None, "text": ""}

        ds_dolly = _stream_dataset("dolly-vn/dolly-audio-1000h-vietnamese")
        bump_scan = make_stream_reporter("1/4 VN Replay")
        for item in tqdm(ds_dolly, desc="1/4 Stream VN Replay"):
            spk = str(
                item.get("speaker_id")
                or item.get("speaker")
                or item.get("voice_id")
                or ""
            )
            if spk != selected_speaker:
                continue
            text = str(item.get("text") or item.get("transcription") or "").strip()
            if not text:
                continue
            bump_scan(acc)
            raw_arr, raw_sr = load_audio_field(item["audio"])
            arr = normalize_and_trim(raw_arr, raw_sr)
            dur = len(arr) / sr_target

            # Tìm clip sạch gần 5.5s nhất trong dải 3.5-8.0s làm giọng gốc cố định của Monas
            if 3.5 <= dur <= 8.0 and abs(dur - 5.5) < best_anchor["diff"]:
                best_anchor = {"diff": abs(dur - 5.5), "arr": arr.copy(), "text": text}

            out_p = WORK_DIR / "raw_vn_replay" / f"vn_replay_{len(vn_replay):05d}.wav"
            acc += save_clip(vn_replay, out_p, arr, text, "vn_replay")
            if acc >= target_vn_sec:
                break

        if acc < target_vn_sec * 0.5:
            print(
                f"[Cảnh báo] Speaker '{selected_speaker}' chỉ gom được {acc / 60:.1f} phút "
                f"(mục tiêu {target_vn_sec / 60:.0f} phút). Chọn speaker khác hoặc giảm "
                f"CONFIG['target_hours']."
            )
        if best_anchor["arr"] is None:
            raise RuntimeError(
                f"Không tìm thấy audio hợp lệ cho Speaker ID '{selected_speaker}'."
            )

        sf.write(anchor_wav, best_anchor["arr"], sr_target, subtype="PCM_16")
        anchor_txt.write_text(best_anchor["text"], encoding="utf-8")
        vn_manifest_p.write_text(
            json.dumps(vn_replay, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[Step 1] Đã lưu VN Replay: {len(vn_replay)} clip ({acc / 60:.1f} phút) + anchor_monas.wav."
        )

    # 2. Nguồn cảm xúc VN (30%) + Tiếng Anh phi ngôn ngữ (25%)
    if tovc_manifest_p.exists():
        to_vc = json.loads(tovc_manifest_p.read_text(encoding="utf-8"))
        print(
            f"[Step 1] Đã có sẵn danh sách nguồn chờ chuyển giọng ({len(to_vc)} clip) -> Bỏ qua tải lại."
        )
    else:
        to_vc = []
        target_emo_sec = CONFIG["target_hours"] * 3600 * CONFIG["ratios"]["vn_emotion"]
        acc_emo = 0.0
        try:
            ds_emo = _stream_dataset("basis-ai/basis-global-emotions")
            bump_scan = make_stream_reporter("2/4 VN Emotion")
            for item in tqdm(ds_emo, desc="2/4 Stream VN Emotion"):
                bump_scan(acc_emo)
                lang = str(item.get("language") or item.get("lang") or "").lower()
                gender = str(item.get("gender") or "").lower()
                if "vi" not in lang or (
                    gender and "female" not in gender and gender != "f"
                ):
                    continue
                emo = EMOTION_MAP.get(
                    str(item.get("emotion") or "neutral").lower(), ""
                )
                txt = f"{emo} {normalize_tags(str(item.get('text') or ''))}".strip()
                raw_arr, raw_sr = load_audio_field(item["audio"])
                arr = normalize_and_trim(raw_arr, raw_sr)
                acc_emo += save_clip(
                    to_vc,
                    WORK_DIR / "raw_to_vc" / f"vn_emo_{len(to_vc):05d}.wav",
                    arr,
                    txt,
                    "vn_emotion",
                )
                if acc_emo >= target_emo_sec:
                    break
        except Exception as e:
            print(
                "[Lưu ý] Chưa tải được basis-global-emotions (thử mục [H] đăng nhập HF nếu cần):",
                e,
            )

        target_en_sec = (
            CONFIG["target_hours"] * 3600 * CONFIG["ratios"]["en_paralinguistic"]
        )
        acc_en = 0.0
        ds_exp = _stream_dataset("ylacombe/expresso")
        bump_scan = make_stream_reporter("3/4 Expresso EN")
        for item in tqdm(ds_exp, desc="3/4 Stream Expresso EN (Nữ)"):
            bump_scan(acc_en)
            if str(item.get("speaker_id", "")).lower() not in {"ex02", "ex04"}:
                continue
            style = str(item.get("style", "default")).lower()
            if style not in {"happy", "sad", "laughing", "whisper", "default"}:
                continue
            prefix = EMOTION_MAP.get(style, "")
            raw = normalize_tags(str(item.get("text", "")))
            if style == "laughing" and "[laughter]" not in raw:
                raw = f"[laughter] {raw}"
            if not prefix:
                prefix = ""
            raw_arr, raw_sr = load_audio_field(item["audio"])
            arr = normalize_and_trim(raw_arr, raw_sr)
            acc_en += save_clip(
                to_vc,
                WORK_DIR / "raw_to_vc" / f"en_exp_{len(to_vc):05d}.wav",
                arr,
                f"{prefix} {raw}".strip(),
                "en_paralinguistic",
            )
            if acc_en >= target_en_sec * 0.45:
                break

        try:
            ds_emi = _stream_dataset("Amphion/Emilia-NV")
            bump_scan = make_stream_reporter("3/4 Emilia-NV EN")
            for item in tqdm(ds_emi, desc="3/4 Stream Emilia-NV EN (Tag)"):
                bump_scan(acc_en)
                if str(item.get("language", "en")).lower() != "en":
                    continue
                raw = normalize_tags(str(item.get("text") or ""))
                if not any(t in raw for t in OFFICIAL_TAGS):
                    continue  # normalize_tags đã đổi biến thể về tag chính thức / xoá tag lạ
                raw_arr, raw_sr = load_audio_field(item["audio"])
                arr = normalize_and_trim(raw_arr, raw_sr)
                acc_en += save_clip(
                    to_vc,
                    WORK_DIR / "raw_to_vc" / f"en_emi_{len(to_vc):05d}.wav",
                    arr,
                    raw,
                    "en_paralinguistic",
                )
                if acc_en >= target_en_sec:
                    break
        except Exception as e:
            print("[Lưu ý] Chưa tải được Emilia-NV:", e)

        tovc_manifest_p.write_text(
            json.dumps(to_vc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 3. Đồng bộ giọng nữ Bắc qua Seed-VC (load model 1 lần, resume theo từng file)
    if to_vc:
        run_seed_vc(WORK_DIR / "raw_to_vc", anchor_wav, WORK_DIR / "vc_synced")

    # 4. Sinh câu Code-switching Anh-Việt bằng OmniVoice gốc từ chính anchor_monas.wav
    cs_json = WORK_DIR / "custom_code_switch.json"
    cs_texts = (
        json.loads(cs_json.read_text(encoding="utf-8"))
        if cs_json.exists()
        else CODE_SWITCH_SAMPLES
    )
    cs_records = []
    try:
        from omnivoice import OmniVoice

        _, pace_and_cool = make_gpu_thermal_guard()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ov = OmniVoice.from_pretrained(
            CONFIG["base_model_id"], device_map="cuda", dtype=dtype
        )
        v_prompt = ov.create_voice_clone_prompt(
            ref_audio=str(anchor_wav),
            ref_text=anchor_txt.read_text(encoding="utf-8").strip(),
        )
        for i, txt in enumerate(tqdm(cs_texts, desc="4/4 Sinh Code-Switch Monas")):
            out_p = WORK_DIR / "code_switch" / f"cs_{i:04d}.wav"
            if not out_p.exists():
                # generate() trả về list[np.ndarray] (T,) ở 24 kHz
                wavs = ov.generate(text=txt, voice_clone_prompt=v_prompt, num_step=12)
                wav_np = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
                sf.write(out_p, wav_np, sr_target, subtype="PCM_16")
                pace_and_cool(cooldown_sec=CONFIG["vc_cooldown_sec"])
            else:
                wav_np, _ = sf.read(out_p, dtype="float32")
            cs_records.append(
                {
                    "audio": str(out_p),
                    "text": txt,
                    "duration": round(len(wav_np) / sr_target, 2),
                    "group": "code_switch",
                }
            )
        del ov
        torch.cuda.empty_cache()
    except Exception as e:
        print("[Lưu ý] Kiểm tra API sinh Code-Switch trong repos/OmniVoice:", e)

    # 5. Lọc chất lượng kép trên CPU (language=None để kiểm tra chuẩn cả Anh lẫn Việt)
    print(
        "\n[Step 1] Lọc độ giống giọng Monas (>= 0.78) và kiểm tra lỗi chữ trên CPU..."
    )
    spk_enc = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"}
    )
    whisper = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=8)

    def get_emb(path):
        w, s = sf.read(path, dtype="float32")
        if s != 16000:
            w = librosa.resample(w, orig_sr=s, target_sr=16000)
        with torch.no_grad():
            e = spk_enc.encode_batch(torch.tensor(w).unsqueeze(0))
        return torch.nn.functional.normalize(e.squeeze(), dim=-1)

    anchor_emb = get_emb(str(anchor_wav))
    vc_dir = WORK_DIR / "vc_synced"

    final_data = list(vn_replay)
    kept, dropped = 0, 0
    for rec in tqdm(to_vc + cs_records, desc="Filtering"):
        if rec["group"] == "code_switch":
            wp = Path(rec["audio"])
        else:
            wp = vc_dir / f"{Path(rec['audio']).stem}.wav"
            if not wp.exists():
                dropped += 1
                continue

        sim = float(torch.dot(anchor_emb, get_emb(str(wp))))
        if sim < CONFIG["min_speaker_sim"]:
            dropped += 1
            continue

        # language=None cho phép Whisper tự nhận diện cả tiếng Anh, tiếng Việt và câu pha trộn
        segs, _ = whisper.transcribe(str(wp), language=None, beam_size=1)
        if len(" ".join(s.text for s in segs).strip()) < 3:
            dropped += 1
            continue

        final_data.append(
            {
                "audio": str(wp),
                "text": rec["text"],
                "duration": rec["duration"],
                "group": rec["group"],
                "speaker_sim": round(sim, 3),
            }
        )
        kept += 1

    manifest_p = WORK_DIR / "final_train_manifest.json"
    manifest_p.write_text(
        json.dumps(final_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    total_m = sum(x["duration"] for x in final_data) / 60
    print(
        f"\n[HOÀN TẤT STEP 1] {len(final_data)} mẫu ({total_m:.1f} phút) | Giữ VC/CS: {kept}, Loại: {dropped}"
    )
    print(f"                  Dung lượng ổ đĩa còn trống: {get_free_disk_gb():.1f} GB")


# ==============================================================================
# STEP 2: TRỘN NỀN 85/15 (BF16) & TRÍCH AUDIO TOKENS BẰNG PIPELINE CHÍNH THỨC
# ==============================================================================
def step2_inspect_api():
    import inspect as _inspect

    from omnivoice import OmniVoice

    print("\n[Inspect] Chữ ký API OmniVoice (không cần tải model)...")
    print("from_pretrained :", _inspect.signature(OmniVoice.from_pretrained))
    print("forward         :", _inspect.signature(OmniVoice.forward))
    print("generate        :", _inspect.signature(OmniVoice.generate))
    print("clone prompt    :", _inspect.signature(OmniVoice.create_voice_clone_prompt))


def step2_merge_and_extract():
    import torch
    from omnivoice import OmniVoice
    from transformers import AutoTokenizer

    ensure_work_dirs()
    check_disk_space(min_free_gb=12.0, context="Step 2 Merge & Extract")

    # 2A. Trộn 85% VN + 15% Base: fp32 trên CPU, lưu bf16 (~1.3 GB) cho gọn ổ 100GB
    out_dir = WORK_DIR / "base_85_15"
    alpha = CONFIG["merge_vn_ratio"]
    save_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if alpha < 1.0 and not (out_dir / "config.json").exists():
        print(
            f"\n[Step 2A] Trộn {alpha * 100:.0f}% VN + {(1 - alpha) * 100:.0f}% base "
            f"(fp32 CPU -> {save_dtype})..."
        )
        m_vn = OmniVoice.from_pretrained(
            CONFIG["vn_model_id"], train=True, dtype=torch.float32, device_map="cpu"
        )
        m_base = OmniVoice.from_pretrained(
            CONFIG["base_model_id"], train=True, dtype=torch.float32, device_map="cpu"
        )
        sd_vn, sd_base = m_vn.state_dict(), m_base.state_dict()
        cnt = 0
        with torch.no_grad():
            for k, v in sd_vn.items():
                b = sd_base.get(k)
                if b is not None and b.shape == v.shape and v.is_floating_point():
                    v.mul_(alpha).add_(b, alpha=1.0 - alpha)
                    cnt += 1
        m_vn.to(dtype=save_dtype)
        m_vn.save_pretrained(out_dir)
        # tokenizer phải nằm cùng thư mục vì omnivoice.cli.train load init_from_checkpoint
        AutoTokenizer.from_pretrained(CONFIG["vn_model_id"]).save_pretrained(out_dir)
        print(
            f"[Step 2A] Đã trộn {cnt} tensor -> {out_dir} ({folder_size_gb(out_dir):.2f} GB)"
        )
        del m_vn, m_base, sd_vn, sd_base
        gc.collect()
    else:
        print("[Step 2A] Bỏ qua trộn trọng số (đã tồn tại hoặc dùng 100% VN).")

    # 2B. JSONL -> audio tokens bằng pipeline chính thức (Higgs 24kHz, 8 codebook)
    manifest_file = WORK_DIR / "final_train_manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(
            "Chưa có final_train_manifest.json. Hãy chạy Step 1B trước."
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not manifest:
        raise RuntimeError("final_train_manifest.json rỗng — chạy lại Step 1B.")

    tok_dir = WORK_DIR / "tokens"
    data_lst = tok_dir / "data.lst"
    if not data_lst.exists():
        raw_jsonl = tok_dir / "train_raw.jsonl"
        with open(raw_jsonl, "w", encoding="utf-8") as f:
            for i, row in enumerate(manifest):
                f.write(
                    json.dumps(
                        {
                            "id": f"monas_{i:06d}",
                            "audio_path": str(Path(row["audio"]).resolve()),
                            "text": row["text"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        check_disk_space(min_free_gb=10.0, context="Step 2B Extract tokens")
        run_cmd(
            [
                sys.executable,
                "-m",
                "omnivoice.scripts.extract_audio_tokens",
                "--input_jsonl",
                str(raw_jsonl),
                "--tar_output_pattern",
                str(tok_dir / "audios" / "shard-%06d.tar"),
                "--jsonl_output_pattern",
                str(tok_dir / "txts" / "shard-%06d.jsonl"),
                "--samples_per_shard",
                "1000",
                # phải >= num_workers, nếu không worker không có shard nào -> "No samples found"
                "--min_num_shards",
                "16",
                "--skip_errors",
            ],
            "Trích audio tokens (Higgs 24kHz, 8 codebook)",
        )
    else:
        print("[Step 2B] Đã có tokens/data.lst -> Bỏ qua trích xuất.")

    shards = (
        sum(1 for _ in open(data_lst, encoding="utf-8")) if data_lst.exists() else 0
    )
    print(
        f"\n[HOÀN TẤT STEP 2] {len(manifest)} clip | {shards} shard | "
        f"{folder_size_gb(tok_dir):.2f} GB. Ổ còn trống: {get_free_disk_gb():.1f} GB"
    )


# ==============================================================================
# STEP 3: TRAIN LORA BẰNG PIPELINE CHÍNH THỨC (RESUME checkpoint-<step> + THERMAL GUARD)
# ==============================================================================
LORA_OUT = WORK_DIR / "lora_out"


def _latest_checkpoint(root: Path):
    best = None
    if root.exists():
        for c in root.glob("checkpoint-*"):
            try:
                n = int(c.name.split("-", 1)[1])
            except ValueError:
                continue
            if best is None or n > best[0]:
                best = (n, c)
    return best[1] if best else None


def _base_path() -> str:
    merged = WORK_DIR / "base_85_15"
    if CONFIG["merge_vn_ratio"] < 1.0 and (merged / "config.json").exists():
        return str(merged)
    return CONFIG["vn_model_id"]


def _write_train_configs(steps, resume_from):
    data_lst = WORK_DIR / "tokens" / "data.lst"
    if not data_lst.exists():
        raise FileNotFoundError("Chưa có tokens/data.lst. Hãy chạy Step 2 trước.")

    train_cfg = {
        "llm_name_or_path": "Qwen/Qwen3-0.6B",
        "audio_vocab_size": 1025,
        "audio_mask_id": 1024,
        "num_audio_codebook": 8,
        "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2],
        "drop_cond_ratio": 0.1,
        "prompt_ratio_range": [0.0, 0.3],
        "mask_ratio_range": [0.0, 1.0],
        "language_ratio": 0.8,
        "use_pinyin_ratio": 0.0,
        "instruct_ratio": 0.0,
        "only_instruct_ratio": 0.0,
        "resume_from_checkpoint": resume_from,
        "init_from_checkpoint": _base_path(),
        "use_lora": True,
        "lora_r": CONFIG["lora_r"],
        "lora_alpha": CONFIG["lora_alpha"],
        "lora_dropout": CONFIG["lora_dropout"],
        "lora_bias": "none",
        "lora_target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
        "learning_rate": CONFIG["lr"],
        "weight_decay": CONFIG["weight_decay"],
        "max_grad_norm": CONFIG["max_grad_norm"],
        "steps": steps,
        "seed": 42,
        "warmup_type": "ratio",
        "warmup_ratio": CONFIG["warmup_ratio"],
        "warmup_steps": 0,
        "attn_implementation": CONFIG["attn_implementation"],
        "max_sample_tokens": CONFIG["max_sample_tokens"],
        "min_sample_tokens": CONFIG["min_sample_tokens"],
        "max_batch_size": CONFIG["max_batch_size"],
        "batch_tokens": CONFIG["batch_tokens"],
        "gradient_accumulation_steps": CONFIG["grad_accum"],
        "num_workers": CONFIG["num_workers"],
        "mixed_precision": "bf16",
        "allow_tf32": True,
        "logging_steps": CONFIG["logging_steps"],
        "eval_steps": 1000,
        "save_steps": CONFIG["save_steps"],
        "keep_last_n_checkpoints": CONFIG["keep_last_n_checkpoints"],
    }
    cfg_p = WORK_DIR / "train_config.json"
    cfg_p.write_text(
        json.dumps(train_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    data_p = WORK_DIR / "data_config.json"
    data_p.write_text(
        json.dumps({"train": [{"manifest_path": [data_lst.as_posix()]}]}, indent=2),
        encoding="utf-8",
    )
    return cfg_p, data_p


def run_with_thermal_guard(cmd, desc: str = ""):
    """Chạy subprocess train, tự suspend khi GPU >= max_temp_c và resume khi <= resume_temp_c."""
    read_stats, _ = make_gpu_thermal_guard()
    if desc:
        print(f"\n[Step 3] {desc}...")
    try:
        import psutil
    except ImportError:
        psutil = None

    proc = subprocess.Popen(cmd)
    paused = False
    try:
        while proc.poll() is None:
            time.sleep(5)
            temp, pw, _ = read_stats()
            if temp is None or psutil is None:
                continue
            try:
                p = psutil.Process(proc.pid)
            except Exception:
                continue  # tiến trình con vừa kết thúc
            if not paused and temp >= CONFIG["max_temp_c"]:
                p.suspend()
                paused = True
                print(
                    f"[Thermal Guard] GPU {temp}°C/{pw:.0f}W -> tạm dừng, "
                    f"chờ về {CONFIG['resume_temp_c']}°C..."
                )
            elif paused and temp <= CONFIG["resume_temp_c"]:
                p.resume()
                paused = False
                print(f"[Thermal Guard] GPU {temp}°C -> chạy tiếp.")
    except KeyboardInterrupt:
        print(
            "\n[Ctrl+C] Dừng training. Chạy lại mục [3R] để nối tiếp checkpoint gần nhất."
        )
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except Exception:
            proc.kill()
    finally:
        if paused and psutil is not None:
            try:
                psutil.Process(proc.pid).resume()
            except Exception:
                pass

    if proc.returncode not in (0, None):
        raise RuntimeError(
            f"{desc} lỗi (exit {proc.returncode}). Xem log: {LORA_OUT / 'train.log'}"
        )


def step3_train_safe(resume: bool = False):
    check_disk_space(context="Step 3 Train")
    if not (WORK_DIR / "tokens" / "data.lst").exists():
        raise FileNotFoundError("Chưa có tokens/data.lst. Hãy chạy Step 2 trước.")

    manifest = json.loads(
        (WORK_DIR / "final_train_manifest.json").read_text(encoding="utf-8")
    )
    steps = max(50, math.ceil(len(manifest) / CONFIG["samples_per_step"]) * CONFIG["epochs"])

    resume_from = None
    if resume:
        ck = _latest_checkpoint(LORA_OUT)
        if ck is None:
            print("[Resume] Không thấy checkpoint-* nào -> train từ đầu.")
        else:
            done = int(ck.name.split("-", 1)[1])
            if done >= steps:
                # Trên Windows, train tiếp từ đúng checkpoint cuối sẽ ghi đè chính nó
                # -> "Access is denied" (file đang bị mmap). Đã xong thì chỉ cần test.
                print(
                    f"[Resume] Checkpoint {ck.name} đã đủ {done}/{steps} steps -> không cần train thêm.\n"
                    f"         Chạy [4] để nghe thử, hoặc tăng CONFIG['epochs'] nếu muốn train tiếp."
                )
                return
            resume_from = str(ck)
            print(f"[Resume] Nối tiếp từ {ck.name} ({done}/{steps} steps)")

    cfg_p, data_p = _write_train_configs(steps, resume_from)
    check_disk_space(min_free_gb=12.0, context="Step 3 Train")

    print(
        f"\n[Step 3 - Monas] LoRA r={CONFIG['lora_r']}/{CONFIG['lora_alpha']} | "
        f"{steps} steps cho {len(manifest)} clip | "
        f"{CONFIG['attn_implementation']} | bf16 | base={_base_path()}"
    )
    # Windows: builder truyền lambda vào DataLoader -> worker spawn không pickle được.
    # Shim thay length_fn bằng operator.itemgetter (picklable, cùng ngữ nghĩa) rồi chạy trainer.
    shim = (
        "import operator, runpy\n"
        "from omnivoice.data.batching import StreamLengthGroupDataset as D\n"
        "_orig = D.__init__\n"
        "def _init(self, *a, **kw):\n"
        "    kw['length_fn'] = operator.itemgetter('length')\n"
        "    _orig(self, *a, **kw)\n"
        "D.__init__ = _init\n"
        "runpy.run_module('omnivoice.cli.train', run_name='__main__')\n"
    )
    run_with_thermal_guard(
        [
            sys.executable,
            "-c",
            shim,
            "--train_config",
            str(cfg_p),
            "--data_config",
            str(data_p),
            "--output_dir",
            str(LORA_OUT),
        ],
        "Train LoRA (omnivoice.cli.train)",
    )
    ck = _latest_checkpoint(LORA_OUT)
    print(f"\n[HOÀN TẤT STEP 3] Checkpoint mới nhất: {ck.name if ck else 'KHÔNG CÓ!'}")


# ==============================================================================
# STEP 4: GỘP LORA + NGHE THỬ 4 CHIỀU (XUẤT MODEL MONAS HOÀN CHỈNH, BF16)
# ==============================================================================
def step4_eval_and_export(ckpt_name: str = "", do_export: bool = True):
    import numpy as np
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice

    if ckpt_name:
        adapter = Path(ckpt_name).expanduser()
        if not adapter.is_absolute():
            adapter = LORA_OUT / ckpt_name
    else:
        adapter = _latest_checkpoint(LORA_OUT)
    if adapter is None or not (adapter / "adapter_config.json").exists():
        avail = (
            [c.name for c in LORA_OUT.glob("checkpoint-*")] if LORA_OUT.exists() else []
        )
        raise FileNotFoundError(
            f"Không thấy LoRA adapter '{ckpt_name or 'checkpoint-*'}'. Hiện có: {avail}"
        )

    out_dir = WORK_DIR / (
        "exported_model/monas-bac-emotional-v1"
        if do_export
        else Path("eval_model") / adapter.name
    )
    # Chỉ gộp lại khi chưa có hoặc khi đổi adapter (tránh test nhầm bản merge cũ)
    stamp = out_dir / "adapter_source.txt"
    fresh = (out_dir / "config.json").exists() and stamp.exists() and (
        stamp.read_text(encoding="utf-8").strip() == str(adapter.resolve())
    )
    if not fresh:
        shutil.rmtree(out_dir, ignore_errors=True)
        run_cmd(
            [
                sys.executable,
                "-m",
                "omnivoice.cli.merge_lora",
                "--base_model",
                _base_path(),
                "--lora_adapter",
                str(adapter),
                "--output_dir",
                str(out_dir),
            ],
            "Gộp LoRA vào model nền",
        )
        stamp.write_text(str(adapter.resolve()), encoding="utf-8")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = OmniVoice.from_pretrained(
        str(out_dir), device_map="cuda", dtype=dtype
    ).eval()
    sr = int(getattr(model, "sampling_rate", CONFIG["sample_rate"]))

    anchor_wav = str(WORK_DIR / "raw_anchor" / "anchor_monas.wav")
    anchor_txt = (
        (WORK_DIR / "raw_anchor" / "anchor_monas.txt")
        .read_text(encoding="utf-8")
        .strip()
    )
    prompt = model.create_voice_clone_prompt(ref_audio=anchor_wav, ref_text=anchor_txt)

    out_wav_dir = WORK_DIR / "eval_outputs" / adapter.name
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    for name, text in TEST_CASES.items():
        # generate() trả về list[np.ndarray] (T,) ở sr Hz
        wavs = model.generate(text=text, voice_clone_prompt=prompt, num_step=8)
        sf.write(
            out_wav_dir / f"{name}.wav",
            np.asarray(wavs[0], dtype=np.float32).reshape(-1),
            sr,
            subtype="PCM_16",
        )
        print(f"  -> Đã xuất mẫu nghe thử: {name}.wav")

    open_folder_in_explorer(out_wav_dir)

    if do_export:
        for fn in ("anchor_monas.wav", "anchor_monas.txt"):
            src = WORK_DIR / "raw_anchor" / fn
            if src.exists():
                shutil.copy2(src, out_dir / fn)
        print(
            f"\n[HOÀN TẤT STEP 4] Model Monas hoàn chỉnh "
            f"({folder_size_gb(out_dir):.2f} GB) tại:\n  {out_dir}"
        )
        open_folder_in_explorer(out_dir)

    del model
    torch.cuda.empty_cache()


# ==============================================================================
# DỌN DẸP Ổ ĐĨA 100GB & ĐĂNG NHẬP HUGGING FACE
# ==============================================================================
def cleanup_disk_menu():
    print("\n" + "=" * 70)
    print(f"KIỂM TRA & DỌN DẸP Ổ ĐĨA (Hiện còn trống: {get_free_disk_gb():.2f} GB)")
    print("=" * 70)
    targets = [
        (
            "1",
            "Audio trung gian (raw_to_vc + vc_synced) - An toàn xóa SAU Step 2",
            [WORK_DIR / "raw_to_vc", WORK_DIR / "vc_synced", WORK_DIR / "code_switch"],
        ),
        (
            "2",
            "Nền trộn base_85_15 - An toàn xóa SAU Step 4 Export",
            [WORK_DIR / "base_85_15"],
        ),
        (
            "3",
            "Toàn bộ LoRA checkpoint - An toàn xóa SAU Step 4 Export",
            [WORK_DIR / "lora_out"],
        ),
        (
            "4",
            "Cache tải model (.cache/huggingface + torch) - Xóa SAU KHI xong hết",
            [CACHE_DIR],
        ),
    ]
    for code, desc, paths in targets:
        sz = sum(folder_size_gb(p) for p in paths)
        print(f"  [{code}] {sz:5.2f} GB | {desc}")
    print("  [0] Quay lại menu chính")

    sel = input("Chọn mục muốn dọn [0-4]: ").strip()
    for code, desc, paths in targets:
        if sel == code:
            confirm = (
                input(f"Xác nhận xóa vĩnh viễn mục [{code}]? [y/N]: ").strip().lower()
            )
            if confirm == "y":
                for p in paths:
                    if p.exists():
                        shutil.rmtree(p, ignore_errors=True)
                ensure_work_dirs()
                print(
                    f"Đã dọn xong! Ổ đĩa hiện còn trống: {get_free_disk_gb():.2f} GB."
                )


def login_hf_token():
    from huggingface_hub import login

    token = input("Dán Hugging Face Access Token (Enter để hủy): ").strip()
    if token:
        login(token=token)
        print("Đã đăng nhập Hugging Face thành công!")


# ==============================================================================
# MENU ĐIỀU KHIỂN TRUNG TÂM — MONAS
# ==============================================================================
def interactive_menu():
    ensure_work_dirs()
    step0_configure_gpu_limit()

    while True:
        free_gb = get_free_disk_gb()
        print("\n" + "=" * 70)
        print(
            f"  MONAS OMNIVOICE TRAINER | 16GB VRAM / 48GB RAM | Ổ trống: {free_gb:.1f} GB"
        )
        print("=" * 70)
        print("  [0]  Đổi giới hạn công suất GPU (Power Limit)")
        print(
            "  [H]  Đăng nhập Hugging Face Token (nếu dataset bị giới hạn tốc độ/gated)"
        )
        print(
            "  [1A] Tải 10 mẫu giọng từ Dolly-Audio để nghe chọn giọng nữ Bắc cho Monas"
        )
        print(
            "  [1B] Tải đủ 4 nguồn dataset + Seed-VC đồng bộ giọng + lọc chất lượng"
        )
        print("  [I]  In chữ ký API OmniVoice đang cài (kiểm tra sau khi update package)")
        print("  [2]  Trộn nền 85/15 (BF16) & trích audio tokens chuẩn omnivoice (Higgs)")
        print("  [3]  Train LoRA Monas (omnivoice.cli.train + Thermal Guard 72°C)")
        print("  [3R] Resume từ checkpoint-<step> mới nhất trong lora_out")
        print("  [4]  Nghe thử 4 câu test Monas & xuất model hoàn chỉnh")
        print("  [A]  Chạy tự động một mạch (1B -> 2 -> 3 -> 4)")
        print("  [C]  Kiểm tra dung lượng & dọn dẹp file tạm (giữ gọn dưới 100GB)")
        print("  [Q]  Thoát (tự trả lại Power Limit GPU mặc định)")
        print("=" * 70)

        cmd = input("Chọn chức năng: ").strip().upper()
        try:
            if cmd == "0":
                step0_configure_gpu_limit()
            elif cmd == "H":
                login_hf_token()
            elif cmd == "1A":
                step1_preview_speakers(limit=10)
            elif cmd == "1B":
                spk = input("Nhập Speaker ID giọng nữ Bắc bạn chọn cho Monas: ").strip()
                if spk:
                    step1_build_dataset(spk)
            elif cmd == "I":
                step2_inspect_api()
            elif cmd == "2":
                step2_merge_and_extract()
            elif cmd == "3":
                step3_train_safe(resume=False)
            elif cmd == "3R":
                step3_train_safe(resume=True)
            elif cmd == "4":
                avail = (
                    [c.name for c in LORA_OUT.glob("checkpoint-*")]
                    if LORA_OUT.exists()
                    else []
                )
                latest = _latest_checkpoint(LORA_OUT)
                print("LoRA checkpoint hiện có:", avail)
                ck = input(
                    f"Nhập checkpoint để test (Enter = {latest.name if latest else 'mới nhất'}): "
                ).strip()
                exp = (
                    input(
                        "Xuất bản hoàn chỉnh monas-bac-emotional-v1 luôn không? [y/N]: "
                    )
                    .strip()
                    .lower()
                    == "y"
                )
                step4_eval_and_export(ckpt_name=ck, do_export=exp)
            elif cmd == "A":
                spk = input(
                    "Nhập Speaker ID giọng nữ Bắc (Enter để chạy [1A] nghe thử trước): "
                ).strip()
                if not spk:
                    step1_preview_speakers(limit=10)
                    spk = input(
                        "Sau khi nghe xong trong thư mục vừa mở, nhập Speaker ID: "
                    ).strip()
                if spk:
                    step1_build_dataset(spk)
                    step2_merge_and_extract()
                    step3_train_safe(resume=False)
                    step4_eval_and_export(ckpt_name="", do_export=True)
            elif cmd == "C":
                cleanup_disk_menu()
            elif cmd == "Q":
                break
            else:
                print("Lựa chọn không hợp lệ.")
        except Exception as e:
            print(f"\n[LỖI] {type(e).__name__}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Monas All-in-One Local OmniVoice Trainer"
    )
    parser.add_argument(
        "--reinstall",
        action="store_true",
        help="Ép cài lại toàn bộ thư viện trong .venv",
    )
    parser.add_argument(
        "--power-pct",
        type=int,
        default=None,
        help="Tự động khóa Power Limit theo % (vd: 70)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Vào thẳng bước Resume training"
    )
    args = parser.parse_args()

    if not is_running_in_target_venv():
        bootstrap_venv_and_relaunch(force_reinstall=args.reinstall)
        return

    try:
        if args.resume:
            ensure_work_dirs()
            step0_configure_gpu_limit(non_interactive_pct=args.power_pct or 70)
            step3_train_safe(resume=True)
        else:
            interactive_menu()
    finally:
        # Đảm bảo Power Limit GPU LUÔN được trả về mặc định dù thoát kiểu gì
        restore_gpu_power_limit()


if __name__ == "__main__":
    main()
