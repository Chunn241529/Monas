"""usage.py: ghi log token + báo cáo theo ngày/user/model."""
import json
import time

from omni import usage


def test_record_skips_empty_usage(tmp_path):
    p = tmp_path / "u.jsonl"
    usage.record(p, "a", "m", None)
    usage.record(p, "a", "m", {})
    assert not p.exists()


def test_record_appends_jsonl(tmp_path):
    p = tmp_path / "u.jsonl"
    usage.record(p, "alice", "deepseek-chat", {"prompt_tokens": 10, "completion_tokens": 5})
    usage.record(p, "alice", "deepseek-chat", {"prompt_tokens": 1, "completion_tokens": 1})
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert [(r["user"], r["model"], r["prompt"], r["completion"], r["kind"]) for r in rows] == [
        ("alice", "deepseek-chat", 10, 5, "chat"),
        ("alice", "deepseek-chat", 1, 1, "chat"),
    ]


def test_report_aggregates_and_filters(tmp_path):
    p = tmp_path / "u.jsonl"
    usage.record(p, "alice", "m1", {"prompt_tokens": 10, "completion_tokens": 5})
    usage.record(p, "alice", "m1", {"prompt_tokens": 2, "completion_tokens": 1})
    usage.record(p, "bob", "m2", {"prompt_tokens": 7, "completion_tokens": 3})
    rows = {r["user"]: r for r in usage.report(p)}
    assert (rows["alice"]["requests"], rows["alice"]["prompt"], rows["alice"]["completion"]) == (2, 12, 6)
    assert rows["bob"]["prompt"] == 7
    assert len(usage.report(p, user="bob")) == 1
    assert usage.report(p, days=1)  # trong cửa sổ 1 ngày
    old = {"ts": int(time.time()) - 10 * 86400, "user": "a", "model": "m",
           "kind": "chat", "prompt": 5, "completion": 5}
    p.write_text(p.read_text(encoding="utf-8") + json.dumps(old) + "\n", encoding="utf-8")
    assert all(r["prompt"] != 5 for r in usage.report(p, days=2))


def test_report_ignores_corrupt_line(tmp_path):
    p = tmp_path / "u.jsonl"
    usage.record(p, "a", "m", {"prompt_tokens": 1, "completion_tokens": 1})
    p.write_text(p.read_text(encoding="utf-8") + "{broken\n", encoding="utf-8")
    assert len(usage.report(p)) == 1
