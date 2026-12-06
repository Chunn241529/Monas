import json
from types import SimpleNamespace

import httpx
import pytest

from omni import chat, modelfile, registry

BASE = {"repo": "o/r", "kind": "llm", "files": ["a.gguf", "mmproj-x.gguf"], "dest": "m", "pulled_at": "t"}


def _base(cfg) -> None:
    (cfg.models_dir / "m").mkdir(parents=True)
    (cfg.models_dir / "m" / "a.gguf").write_bytes(b"12345")
    (cfg.models_dir / "manifest.json").write_text(json.dumps({"base-model": BASE}))


def test_parse_full():
    text = '''# comment
FROM base-model
PARAMETER temperature 0.7
PARAMETER num_predict 512
PARAMETER stop "<end>"
PARAMETER stop "User:"
SYSTEM """
Bạn là trợ lý tiếng Việt.
Trả lời ngắn.
"""
'''
    spec = modelfile.parse(text)
    assert spec["from"] == "base-model"
    assert spec["params"] == {"temperature": 0.7, "n_predict": 512, "stop": ["<end>", "User:"]}
    assert spec["system"] == "Bạn là trợ lý tiếng Việt.\nTrả lời ngắn."


def test_parse_single_line_system_quoted():
    assert modelfile.parse('FROM x\nSYSTEM "là trợ lý"')["system"] == "là trợ lý"


@pytest.mark.parametrize("text,msg", [
    ("PARAMETER temperature 1", "thiếu FROM"),
    ("FROM x\nPARAMETER num_ctx 4096", "không hỗ trợ"),
    ("FROM x\nTEMPLATE {{ .Prompt }}", "chỉ hỗ trợ"),
    ("FROM x\nPARAMETER temperature", "cần tên và giá trị"),
])
def test_parse_errors(text, msg):
    with pytest.raises(ValueError, match=msg):
        modelfile.parse(text)


def test_create_shares_dest_and_keeps_params(cfg):
    _base(cfg)
    e = modelfile.create("vi-helper", cfg.models_dir, "FROM base-model\nPARAMETER temperature 0.3\nSYSTEM \"x\"")
    assert e["dest"] == "m" and e["base"] == "base-model" and e["files"] == BASE["files"]
    assert e["params"] == {"temperature": 0.3} and e["system"] == "x"
    mf = registry.manifest(cfg.models_dir)
    assert mf["vi-helper"]["modelfile"].startswith("FROM base-model")
    gguf, mmproj = registry.gguf_paths(cfg.models_dir, "vi-helper")  # dùng chung file của base
    assert gguf.name == "a.gguf" and mmproj is not None and mmproj.name == "mmproj-x.gguf"
    # re-create cùng tên (model dẫn xuất) được phép
    assert modelfile.create("vi-helper", cfg.models_dir, "FROM base-model")["params"] == {}


def test_create_errors(cfg):
    _base(cfg)
    with pytest.raises(RuntimeError, match="chưa pull"):
        modelfile.create("x", cfg.models_dir, "FROM nope")
    with pytest.raises(RuntimeError, match="model đã pull"):
        modelfile.create("base-model", cfg.models_dir, "FROM base-model")
    with pytest.raises(ValueError, match="không hợp lệ"):
        modelfile.create("a b", cfg.models_dir, "FROM base-model")


def test_create_from_non_llm_rejected(cfg):
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    (cfg.models_dir / "manifest.json").write_text(json.dumps(
        {"whisper": {"repo": "S/w", "kind": "stt", "files": [], "dest": "w", "pulled_at": "t"}}))
    with pytest.raises(RuntimeError, match="chỉ tạo từ llm/embed"):
        modelfile.create("x", cfg.models_dir, "FROM whisper")


def test_copy_then_rm_guards(cfg):
    _base(cfg)
    modelfile.copy("base-model", "base-copy", cfg.models_dir)
    mf = registry.manifest(cfg.models_dir)
    assert mf["base-copy"]["dest"] == "m" and mf["base-copy"]["base"] == "base-model"
    with pytest.raises(RuntimeError, match="đã tồn tại|không được"):
        modelfile.copy("base-model", "base-copy", cfg.models_dir)
    with pytest.raises(RuntimeError, match="base của"):
        registry.remove("base-model", cfg.models_dir)  # còn model dẫn xuất → không xóa
    registry.remove("base-copy", cfg.models_dir)
    assert (cfg.models_dir / "m" / "a.gguf").exists()  # base vẫn còn → file còn
    registry.remove("base-model", cfg.models_dir)
    assert not (cfg.models_dir / "m").exists()  # entry cuối → xóa file


class _Rt:
    def __init__(self, models_dir):
        self.config = SimpleNamespace(models_dir=models_dir)

    def is_local(self, model_id):
        return True

    def ensure(self, model_id, extra_args=()):
        return "http://fake-llama"


def test_complete_applies_modelfile(cfg):
    _base(cfg)
    modelfile.create("vi-helper", cfg.models_dir,
                     'FROM base-model\nPARAMETER temperature 0.3\nSYSTEM "là trợ lý"')
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    text = chat.complete(_Rt(cfg.models_dir), "vi-helper", [{"role": "user", "content": "hi"}], client=client)

    assert text == "ok"
    assert seen[0]["temperature"] == 0.3
    assert seen[0]["messages"][0] == {"role": "system", "content": "là trợ lý"}
    # client truyền temperature → thắng default của Modelfile
    chat.complete(_Rt(cfg.models_dir), "vi-helper", [{"role": "user", "content": "hi"}],
                  opts={"temperature": 0.9}, client=client)
    assert seen[1]["temperature"] == 0.9
    # model không có Modelfile → payload y nguyên
    chat.complete(_Rt(cfg.models_dir), "base-model", [{"role": "user", "content": "hi"}], client=client)
    assert "temperature" not in seen[2] and seen[2]["messages"][0]["role"] == "user"
