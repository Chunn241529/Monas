@echo off
REM Cài tunnel monas.io.vn thành Windows service RIÊNG tên CloudflaredMonas.
REM KHÔNG dùng `cloudflared service install` — sẽ ghi đè service Cloudflared của mose.io.vn.
REM Chạy file này bằng "Run as administrator".
setlocal
set SRC=%USERPROFILE%\.omni\monas-tunnel.token
set DST=C:\ProgramData\cloudflared
if not exist "%SRC%" ( echo Thieu %SRC% & exit /b 1 )
if not exist "%DST%" mkdir "%DST%"
copy /Y "%SRC%" "%DST%\monas.token" >nul

sc query CloudflaredMonas >nul 2>&1
if %errorlevel%==0 (
  sc stop CloudflaredMonas >nul 2>&1
  sc delete CloudflaredMonas >nul 2>&1
  timeout /t 2 /nobreak >nul
)

sc create CloudflaredMonas binPath= "\"C:\Program Files (x86)\cloudflared\cloudflared.exe\" tunnel run --token-file C:\ProgramData\cloudflared\monas.token --logfile C:\ProgramData\cloudflared\monas.log" start= auto DisplayName= "Cloudflare Tunnel (monas.io.vn)"
sc description CloudflaredMonas "cloudflared tunnel cho monas.io.vn -> http://localhost:8095"
sc start CloudflaredMonas
echo.
echo Xong. Kiem tra: sc query CloudflaredMonas  ^|  curl https://monas.io.vn/healthz
endlocal
