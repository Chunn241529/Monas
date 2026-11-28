@echo off
cd /d "%~dp0"
start "" /b cmd /c "ping -n 2 127.0.0.1 >nul & start http://localhost:5173"
node server.js
