@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo   ScreenHelper - Auto Setup
echo ==================================================
echo.

REM 1. Locate Python 3
set "PY_CMD="
where python >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 not found in PATH!
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

for /f "tokens=*" %%v in ('%PY_CMD% --version 2^>^&1') do set "PY_VER=%%v"
echo [1/5] Found %PY_VER%

REM 2. Create virtual environment if missing
if not exist "venv\Scripts\python.exe" (
    echo [2/5] Creating virtual environment in venv\ ...
    %PY_CMD% -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [2/5] Virtual environment already exists, reusing venv\
)

REM 3. Upgrade pip and install requirements
echo [3/5] Installing Python dependencies...
call "venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
call "venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

REM 4. Verify DirectML OCR & GPU VRAM
echo [4/5] Checking GPU and DirectML OCR support...
call "venv\Scripts\python.exe" -c "import onnxruntime as ort; print('  ONNX Providers:', ort.get_available_providers())"
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    for /f "usebackq tokens=*" %%g in (`nvidia-smi "--query-gpu=name,memory.total" "--format=csv,noheader" 2^>nul`) do (
        echo   NVIDIA GPU: %%g
    )
) else (
    echo   [INFO] No NVIDIA GPU detected - llama-server will fall back to CPU / 1 slot.
)

REM 5. Check llama-server.exe and GGUF models
echo [5/5] Checking llama-server and model files...
if not exist "exe\llama-windows-x64-cuda12.4\llama-server.exe" (
    echo   [WARN] llama-server.exe not found at exe\llama-windows-x64-cuda12.4\llama-server.exe
    echo          Download llama.cpp Windows CUDA/CPU release or update "exe_path" in config.json.
) else (
    echo   [OK] llama-server.exe found.
)

set "HAS_MODEL=0"
if exist "model\*.gguf" set "HAS_MODEL=1"
if "%HAS_MODEL%"=="0" (
    echo   [WARN] No .gguf model found in model\ directory!
    echo          Place a GGUF model in model\ and update "model_path" in config.json.
) else (
    echo   [OK] GGUF models found in model\:
    for %%f in (model\*.gguf) do echo        - %%~nxf
)

echo.
echo ==================================================
echo   Setup Complete!
echo   Run "run.bat" (or "run_background.vbs") to start.
echo ==================================================
echo.
set /p "LAUNCH=Launch ScreenHelper now? (Y/N): "
if /i "%LAUNCH%"=="Y" (
    call run.bat
)
endlocal
