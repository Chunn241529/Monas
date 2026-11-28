"""STT via faster-whisper on a locally pulled model — never downloads at run time."""
from __future__ import annotations

from pathlib import Path

from omni import registry


class Transcriber:
    def __init__(self, models_dir: str | Path, prefer: str | None = None):
        self.models_dir = Path(models_dir)
        self.prefer = prefer
        self._model = None

    def _ensure(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            model_dir = registry.stt_dir(self.models_dir, prefer=self.prefer)
            # ponytail: device="cpu" vì ctranslate2 GPU cần cublas64_12.dll + cudnn DLL; nâng lên "auto" khi cài CUDA runtime
            self._model = WhisperModel(str(model_dir), device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, path: str, language: str | None = None) -> str:
        model = self._ensure()
        # vad_filter + condition_on_previous_text=False: chặn Whisper bịa chữ từ nhạc/âm thanh game
        segments, _info = model.transcribe(str(path), language=language,
                                           vad_filter=True, condition_on_previous_text=False)
        return " ".join(seg.text.strip() for seg in segments)
