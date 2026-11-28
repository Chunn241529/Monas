"""Lỗ hổng gây hư hại máy: Job Object (chống sót llama-server khi 'tắt hoàn toàn')."""
import os

from omni import runtime as rt


def test_kill_job_idempotent_no_crash():
    a = rt._kill_job()
    assert rt._kill_job() is a  # singleton, không tạo lại


def test_assign_to_job_fail_safe():
    class P:
        _handle = None

    rt._assign_to_job(P())  # handle rác → fail-safe, không crash


def test_assign_real_process_to_job():
    import subprocess
    import sys

    job = rt._kill_job()
    if os.name != "nt" or not job:
        return  # job không tạo được (fail-safe) → bỏ qua
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    rt._assign_to_job(p)
    p.wait(timeout=10)
