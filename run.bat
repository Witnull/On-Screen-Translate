@echo off
cd /d "%~dp0"
echo Starting Screen Auto-Translator...
call venv\Scripts\activate.bat
python src\main.py
pause
