"""Video understanding: ffmpeg frames + ASR transcript -> one VLM prompt."""
from __future__ import annotations

import subprocess
from pathlib import Path

from omni.media import to_data_uri

MAX_FRAMES = 8


def plan_frames(duration_s: float, max_frames: int = MAX_FRAMES) -> float:
    """Giây giữa 2 frame; đảm bảo ≤ max_frames frame mỗi video."""
    return max(duration_s / max_frames, 1.0)


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", *args], check=True, capture_output=True)


def extract_frames(path: str, workdir: str, step_s: float) -> list[Path]:
    out = Path(workdir) / "frame_%03d.jpg"
    _run_ffmpeg(["-i", str(path), "-vf", f"fps=1/{step_s},scale=1024:-1", str(out)])
    return sorted(Path(workdir).glob("frame_*.jpg"))


def extract_audio(path: str, workdir: str) -> Path:
    out = Path(workdir) / "audio.wav"
    _run_ffmpeg(["-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(out)])
    return out


def video_duration_s(path: str) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(r.stdout.strip())


def understand(path: str, question: str, transcriber, chat_fn) -> dict:
    import tempfile

    with tempfile.TemporaryDirectory() as workdir:
        step = plan_frames(video_duration_s(path))
        frames = extract_frames(path, workdir, step)
        transcript = transcriber.transcribe(str(extract_audio(path, workdir)))
        # đọc bytes trước khi tempdir bị xóa
        parts = [{"type": "text", "text": f"Transcript audio:\n{transcript}\n\nCâu hỏi: {question}"}]
        parts += [{"type": "image_url", "image_url": {"url": to_data_uri(f)}} for f in frames]
    answer = chat_fn([{"role": "user", "content": parts}])
    return {"answer": answer, "transcript": transcript, "frames_used": len(frames)}
