@echo off
setlocal enabledelayedexpansion
rem Build bo cai monas standalone Windows. Chay: packaging\build.bat (tu repo root hoac dau duong dan).
cd /d "%~dp0.."
set VER=0.2.0
set NAME=monas-%VER%-win-x64

where uv >nul 2>nul || (echo [loi] khong thay uv & exit /b 1)

echo [1/5] PyInstaller onedir...
uv run pyinstaller --noconfirm packaging\monas.spec --distpath build\pyi-dist --workpath build\pyi-work
if errorlevel 1 exit /b 1

echo [2/5] assemble release\%NAME%...
set OUT=release\%NAME%
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%"
xcopy /e /i /q /y build\pyi-dist\mn\* "%OUT%\" >nul
if errorlevel 1 exit /b 1
mkdir "%OUT%\bin"

rem llama-server.exe + moi .dll cung thu muc (winget ggml.llamacpp hoac build llama.cpp)
set LLAMA=
for %%I in (llama-server.exe) do set "LLAMA=%%~$PATH:I"
if not defined LLAMA if exist "llama.cpp\build\bin\Release\llama-server.exe" set "LLAMA=%CD%\llama.cpp\build\bin\Release\llama-server.exe"
if not defined LLAMA (echo [loi] khong thay llama-server.exe & exit /b 1)
for %%I in ("%LLAMA%") do set "LLAMADIR=%%~dpI"
copy /y "%LLAMA%" "%OUT%\bin\" >nul
for %%D in ("%LLAMADIR%*.dll") do copy /y "%%D" "%OUT%\bin\" >nul

rem webd.exe (web tai khoan, Rust) - build neu co cargo
where cargo >nul 2>nul && (
  pushd webd
  cargo build --release
  popd
  if exist "webd\target\release\webd.exe" copy /y "webd\target\release\webd.exe" "%OUT%\bin\" >nul
) || echo [canh bao] khong thay cargo — bo qua webd.exe

rem ffmpeg.exe
set FF=
for %%I in (ffmpeg.exe) do set "FF=%%~$PATH:I"
if not defined FF (echo [loi] khong thay ffmpeg.exe & exit /b 1)
copy /y "%FF%" "%OUT%\bin\" >nul

copy /y packaging\README.txt "%OUT%\README.txt" >nul

echo [3/5] zip...
if exist "release\%NAME%.zip" del "release\%NAME%.zip"
tar -a -cf "release\%NAME%.zip" -C release "%NAME%"
if errorlevel 1 exit /b 1

echo [4/5] Inno Setup installer...
set ISCC=
for %%I in (ISCC.exe) do set "ISCC=%%~$PATH:I"
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC (
  echo [canh bao] khong thay ISCC.exe — bo qua setup.exe
) else (
  "%ISCC%" packaging\monas.iss
  if errorlevel 1 exit /b 1
)

echo [5/5] xong — artifact trong release\
dir release
