@echo off
cd /d "%~dp0"
if not exist creditcard.csv if exist "%USERPROFILE%\Downloads\archive.zip" tar -xf "%USERPROFILE%\Downloads\archive.zip" creditcard.csv
if not exist creditcard.csv (
  echo creditcard.csv is missing. Download it from Kaggle into this folder first.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\Scripts\python.exe (
  echo Python was not found. Install it from https://www.python.org/downloads/ first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements.txt || (pause & exit /b 1)
.venv\Scripts\python.exe train.py || (pause & exit /b 1)
echo.
echo Training finished. Open http://127.0.0.1:8000/docs in your browser.
.venv\Scripts\python.exe -m uvicorn app:app
pause
