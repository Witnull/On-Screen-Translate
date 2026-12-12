@echo off
cd /d "%~dp0"
title ScreenHelper

if not exist "venv\Scripts\python.exe" (
    echo First-time setup required. Launching setup.bat...
    call setup.bat
    exit /b %errorlevel%
)

if not exist "venv\Lib\site-packages\rapidocr" (
    echo Updating OCR dependencies...
    "venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
)

echo Starting ScreenHelper...
"venv\Scripts\python.exe" src\main.py
if errorlevel 1 (
    echo.
    echo ScreenHelper exited with an error. Check logs\screenhelper.log for details.
    pause
)
