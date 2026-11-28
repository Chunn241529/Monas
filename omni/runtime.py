"""llama-server lifecycle: spawn on demand, reuse across processes, kill by recorded PID only."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from omni import registry
from omni.config import Config, find_llama_server


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- Job Object: "tắt hoàn toàn" thật sự ----------
# app thoát (bất kỳ cách nào: os._exit, crash, taskkill) → OS tự giết mọi llama-server con trong job,
# không phụ thuộc unload() có chạy hay không. Fail-safe: setup lỗi thì bỏ qua (vẫn còn unload()).
_JOB = None
_JOB_TRIED = False


def _kill_job():
    global _JOB, _JOB_TRIED
    if _JOB_TRIED or os.name != "nt":
        return _JOB
    _JOB_TRIED = True
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                        ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_uint64), ("WriteOperationCount", ctypes.c_uint64),
                        ("OtherOperationCount", ctypes.c_uint64), ("ReadTransferCount", ctypes.c_uint64),
                        ("WriteTransferCount", ctypes.c_uint64), ("OtherTransferCount", ctypes.c_uint64)]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                        ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):  # 9 = ExtendedLimitInformation
            return None
        _JOB = job
        return job
    except Exception:
        return None


def _assign_to_job(proc) -> None:
    job = _kill_job()
    if not job:
        return
    try:
        ctypes.windll.kernel32.AssignProcessToJobObject(job, proc._handle)
    except Exception:
        pass


@dataclass
class LlamaRuntime:
    config: Config

    @property
    def _state_path(self) -> Path:
        return self.config.models_dir / "state.json"

    def _read_state(self) -> dict[str, dict]:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return {} if "pid" in raw else raw  # state cũ 1-instance → bỏ

    def _write_state(self, st: dict) -> None:
        self._state_path.write_text(json.dumps(st), encoding="utf-8")

    @staticmethod
    def _alive(pid: int) -> bool:
        # KHÔNG dùng os.kill(pid, 0) trên Windows — nó là TerminateProcess, giết process thật
        if os.name != "nt":
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False
        import ctypes

        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)

    def _healthy(self, base_url: str) -> bool:
        try:
            return httpx.get(f"{base_url}/health", timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def ensure(self, model_id: str, extra_args: tuple[str, ...] = ()) -> str:
        st = self._read_state()
        e = st.get(model_id)
        if e and self._alive(e["pid"]) and self._healthy(e["base_url"]):
            return e["base_url"]
        if e:
            self.unload(model_id)
            st = self._read_state()
        gguf, mmproj = registry.gguf_paths(self.config.models_dir, model_id)
        port = _free_port()
        base_url = f"http://127.0.0.1:{port}"
        cmd = [str(find_llama_server()), "-m", str(gguf), "--port", str(port), "-ngl", str(self.config.ngl)]
        cmd += list(extra_args)
        if self.config.ctx_size:
            cmd += ["--ctx-size", str(self.config.ctx_size)]
        if self.config.rope_scale:
            cmd += ["--rope-scaling", "yarn", "--rope-scale", str(self.config.rope_scale)]
        if self.config.kv_cache:
            cmd += ["--cache-type-k", self.config.kv_cache, "--cache-type-v", self.config.kv_cache]
        if mmproj:
            cmd += ["--mmproj", str(mmproj)]
        log = self.config.models_dir / "llama-server.log"
        with open(log, "ab") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        _assign_to_job(proc)  # đưa llama-server vào Job Object — app thoát là OS tự giết
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self._healthy(base_url):
                st[model_id] = {"pid": proc.pid, "port": port, "base_url": base_url}
                self._write_state(st)
                return base_url
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server thoát sớm (exit {proc.poll()}) — xem {log}")
            time.sleep(0.5)
        proc.kill()
        raise RuntimeError(f"llama-server không healthy sau 60s — xem {log}")

    def unload(self, model_id: str | None = None) -> None:
        st = self._read_state()
        for mid in ([model_id] if model_id else list(st)):
            e = st.pop(mid, None)
            if e and self._alive(e["pid"]):
                os.kill(e["pid"], signal.SIGTERM)  # Windows: TerminateProcess — đúng ý định kill
        self._write_state(st)

    def status(self) -> dict:
        models = {mid: {"pid": e["pid"], "base_url": e["base_url"]}
                  for mid, e in self._read_state().items() if self._alive(e["pid"])}
        return {"running": bool(models), "models": models}
