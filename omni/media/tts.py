"""TTS via Piper on locally pulled voice files — user pulls with `mn pull voice-vi`, no auto-download."""
from __future__ import annotations

from pathlib import Path

from omni import registry


class Synthesizer:
    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self._voices: dict[str, object] = {}

    def _voice(self, name: str):
        if name not in self._voices:
            from piper import PiperVoice

            paths = registry.tts_paths(self.models_dir, name)
            if paths is None:
                raise RuntimeError(f"thiếu voice {name!r} — chạy `mn pull voice-vi` (hoặc voice-en) trước")
            self._voices[name] = PiperVoice.load(str(paths[0]))
        return self._voices[name]

    def synthesize(self, text: str, voice: str = "vi_VN-vais1000-medium") -> bytes:
        import io
        import wave

        v = self._voice(voice)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            v.synthesize_wav(text, wf)
        return buf.getvalue()
