@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "models\best.pt" (
  echo Model missing. Run python train.py first.
  pause
  exit /b 1
)
python -c "import fastapi, uvicorn, ultralytics, multipart" >nul 2>&1
if errorlevel 1 (
  echo Run python -m pip install -r requirements.txt first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8000 after the server starts.
python -m uvicorn app:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
