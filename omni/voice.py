"""Turn-based push-to-talk voice chat: mic -> STT -> LLM -> TTS -> speaker."""
from __future__ import annotations

import tempfile
import wave
from pathlib import Path

from omni import chat
from omni.config import Config
from omni.media.stt import Transcriber
from omni.media.tts import Synthesizer

RATE = 16000


def _record_until_enter() -> Path:
    import sounddevice as sd

    frames: list = []
    print("● đang ghi... Enter để dừng")
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=lambda indata, *_: frames.append(indata.copy())):
        input()
    sd.stop()
    data = b"".join(f.tobytes() for f in frames)
    tmp = Path(tempfile.mkdtemp()) / "utt.wav"
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        import numpy as np

        wf.writeframes((np.frombuffer(data, dtype="float32") * 32767).astype("int16").tobytes())
    return tmp


def _play(wav_bytes: bytes) -> None:
    import io
    import sounddevice as sd

    with wave.open(io.BytesIO(wav_bytes)) as wf:
        rate = wf.getframerate()
        import numpy as np

        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype="int16")
    sd.play(audio, rate)
    sd.wait()


def voice_loop(cfg: Config, runtime) -> None:
    tr = Transcriber(cfg.models_dir, prefer=cfg.stt_model)
    synth = Synthesizer(cfg.models_dir)
    messages: list = []
    print("voice chat — Enter để nói, gõ 'exit' + Enter để thoát")
    while True:
        cmd = input("[Enter=nói | exit] > ").strip().lower()
        if cmd in ("exit", "quit", "q"):
            return
        utt = _record_until_enter()
        transcript = tr.transcribe(str(utt), language="vi")
        if not transcript.strip():
            print("(không nghe thấy gì)")
            continue
        print(f"bạn: {transcript}")
        messages.append({"role": "user", "content": transcript})
        reply = []
        for kind, tok in chat.complete(runtime, cfg.default_model, messages, stream=True):
            if kind != chat.CONTENT:  # thinking không đưa vào TTS
                continue
            print(tok, end="", flush=True)
            reply.append(tok)
        print()
        text = "".join(reply)
        messages.append({"role": "assistant", "content": text})
        _play(synth.synthesize(text, voice="vi_VN-vais1000-medium"))
