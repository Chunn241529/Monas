@echo off
rem SERVER TONG (monas.io.vn) - start rieng, khong nam trong installer end user.
rem Auth local (accounts.json): webd khong proxy ve ai het. Web + /v1 public qua tunnel.
cd /d "%~dp0.."
set MONAS_MASTER_URL=self
if "%MONAS_WEB_ADDR%"=="" set MONAS_WEB_ADDR=0.0.0.0:8095
uv run mn serve --port 8090
