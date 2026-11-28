from omni.media import to_data_uri
from omni.media import video


def test_plan_frames_caps_at_max():
    assert video.plan_frames(120) == 15.0  # 8 frame
    assert video.plan_frames(4) == 1.0  # không bao giờ < 1s/frame
    assert video.plan_frames(120, max_frames=4) == 30.0


def test_extract_frames_ffmpeg_args(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(video, "_run_ffmpeg", lambda args: captured.setdefault("args", args))
    video.extract_frames("in.mp4", str(tmp_path), 15.0)
    assert captured["args"] == ["-i", "in.mp4", "-vf", "fps=1/15.0,scale=1024:-1", str(tmp_path / "frame_%03d.jpg")]


def test_extract_audio_ffmpeg_args(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(video, "_run_ffmpeg", lambda args: captured.setdefault("args", args))
    out = video.extract_audio("in.mp4", str(tmp_path))
    assert captured["args"] == ["-i", "in.mp4", "-vn", "-ac", "1", "-ar", "16000", str(out)]


def test_understand_builds_prompt(monkeypatch, tmp_path):
    frame = tmp_path / "frame_001.jpg"
    frame.write_bytes(b"jpg")
    monkeypatch.setattr(video, "video_duration_s", lambda p: 30.0)
    monkeypatch.setattr(video, "extract_frames", lambda p, w, s: [frame])
    monkeypatch.setattr(video, "extract_audio", lambda p, w: tmp_path / "audio.wav")

    class FakeTr:
        def transcribe(self, path, language=None):
            return "hello transcript"

    seen = {}

    def chat_fn(msgs):
        seen["msgs"] = msgs
        return "answer"

    res = video.understand("in.mp4", "what?", FakeTr(), chat_fn)
    assert res == {"answer": "answer", "transcript": "hello transcript", "frames_used": 1}
    parts = seen["msgs"][0]["content"]
    assert parts[0]["type"] == "text"
    assert "hello transcript" in parts[0]["text"] and "what?" in parts[0]["text"]
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_to_data_uri(png_file):
    uri = to_data_uri(png_file)
    assert uri.startswith("data:image/png;base64,")
