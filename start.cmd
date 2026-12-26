@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "DIGIT_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "DIGIT_PYTHON=.venv\Scripts\python.exe"
if not exist "models\best.onnx" (
  echo Model missing. Run python train.py first.
  pause
  exit /b 1
)
"%DIGIT_PYTHON%" -c "import fastapi, uvicorn, onnxruntime, multipart" >nul 2>&1
if errorlevel 1 (
  echo Run python -m pip install -r requirements.txt first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8000 after the server starts.
"%DIGIT_PYTHON%" -m uvicorn app:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
