"""Nạp .env của server: env thật thắng file, file chỉ điền chỗ trống."""
import os

from omni.config import load_env


def test_env_file_fills_only_missing(monkeypatch, tmp_path):
    f = tmp_path / "server.env"
    f.write_text("DEEPSEEK_API_KEY=sk-fromfile\nMIMO_API_KEY='mk-quoted'\n# comment\n\nbroken-line\n",
                 encoding="utf-8")
    monkeypatch.setenv("MONAS_ENV_FILE", str(f))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-realenv")
    monkeypatch.delenv("MIMO_API_KEY", raising=False)
    load_env()
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-realenv"  # env thật không bị ghi đè
    assert os.environ["MIMO_API_KEY"] == "mk-quoted"  # bỏ nháy
    assert "broken-line" not in os.environ


def test_missing_env_file_is_noop(monkeypatch, tmp_path):
    monkeypatch.setenv("MONAS_ENV_FILE", str(tmp_path / "nope.env"))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    load_env()
    assert "DEEPSEEK_API_KEY" not in os.environ


def test_cli_cloud_key_comes_from_env_file(cfg, monkeypatch, tmp_path, capsys):
    """Key provider là của admin/server: đặt trong .env, user cuối không nhập."""
    import httpx

    from omni import chat
    from omni.cli import main

    f = tmp_path / "server.env"
    f.write_text("DEEPSEEK_API_KEY=sk-file\n", encoding="utf-8")
    monkeypatch.setenv("MONAS_ENV_FILE", str(f))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr("omni.cli.Config", lambda: cfg)
    seen = {}

    def boom(*a, **k):
        raise httpx.HTTPStatusError("401", request=httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions"),
                                    response=httpx.Response(401, text='{"error":"auth"}'))

    monkeypatch.setattr("omni.cloud.client", lambda **kw: type("C", (), {"post": boom, "stream": boom})())
    assert main(["ask", "hi", "--model", "deepseek-chat"]) == 1
    err = capsys.readouterr().err
    # thấy key trong .env nên request đi thật tới provider: body provider trả về + status;
    # host upstream không còn in ra (end user không được biết hạ tầng phía sau)
    assert "401" in err and "auth" in err and "model cloud" in err
