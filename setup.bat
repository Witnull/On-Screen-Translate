@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
title ScreenHelper - Setup

echo ==================================================
echo   ScreenHelper - Easy Setup
echo ==================================================
echo.

REM 1. Locate a real Python 3.10+ installation (ignores Windows Store stub)
set "PY_CMD="
for %%C in ("py -3" "python" "python3") do (
    if "!PY_CMD!"=="" (
        %%~C -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if !errorlevel!==0 (
            set "PY_CMD=%%~C"
        )
    )
)

if "%PY_CMD%"=="" (
    echo [!] Python 3.10 or newer is required, but was not found on this PC.
    echo.
    where winget >nul 2>&1
    if !errorlevel!==0 (
        set /p "INST_PY=Install Python 3.12 automatically now? (Y/N): "
        if /i "!INST_PY!"=="Y" (
            echo Installing Python 3.12 via Windows Package Manager...
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            echo.
            echo [OK] Python installation finished!
            echo      Please close this window and double-click setup.bat again.
            pause
            exit /b 0
        )
    )
    echo Please download and install Python 3.10+ from:
    echo   https://www.python.org/downloads/
    echo IMPORTANT: Check "Add python.exe to PATH" at the bottom of the installer!
    echo.
    set /p "OPEN_DL=Open Python download page in your browser? (Y/N): "
    if /i "!OPEN_DL!"=="Y" start "" "https://www.python.org/downloads/"
    pause
    exit /b 1
)

for /f "tokens=*" %%v in ('%PY_CMD% --version 2^>^&1') do set "PY_VER=%%v"
echo [1/5] Found %PY_VER%

REM 2. Create virtual environment if missing
if not exist "venv\Scripts\python.exe" (
    echo [2/5] Creating isolated Python environment in venv\ ...
    %PY_CMD% -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/5] Virtual environment ready (venv\)
)

REM 3. Upgrade pip and install requirements
echo [3/5] Installing required packages (first run may take 1-2 minutes)...
call "venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
call "venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)
echo       Packages installed!

REM 4. Check GPU / DirectML OCR support & pre-cache PP-OCRv5 models
echo [4/5] Checking hardware and preparing PP-OCRv5 OCR models...
call "venv\Scripts\python.exe" -c "import onnxruntime as ort; print('      OCR Acceleration:', ', '.join(ort.get_available_providers()))" 2>nul
call "venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, 'src'); from ocr_engine import OCREngine; o = OCREngine(); print('      OCR Engine:', o.ocr_version); o.close()" 2>nul
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    for /f "usebackq tokens=*" %%g in (`nvidia-smi "--query-gpu=name,memory.total" "--format=csv,noheader" 2^>nul`) do (
        echo       NVIDIA GPU: %%g
    )
) else (
    echo       GPU: No NVIDIA GPU detected (API mode is recommended for fastest speed).
)

REM 5. Interactive configuration wizard (API key / Local GPU + llama.cpp / Language / Shortcut)
echo [5/5] Starting quick configuration...
call "venv\Scripts\python.exe" scripts\setup_wizard.py

echo.
echo ==================================================
echo   Setup Complete!
echo.
echo   Controls:
echo     Alt + Q       : Snip region to translate
echo     Alt + W       : Live watch region (subtitles/manga)
echo     Ctrl + Alt + M: Switch Overlay / Point mode
echo     Ctrl + Alt + L: Cycle target language
echo     Ctrl + Alt + C: Clear translations
echo     HUD Settings  : Configure API keys, models, speed ^& overlay
echo ==================================================
echo.
set "LAUNCH=Y"
set /p "LAUNCH=Start ScreenHelper now? (Y/N, default Y): "
if /i "%LAUNCH%"=="Y" (
    start "" wscript.exe "%~dp0run_background.vbs"
)
endlocal
