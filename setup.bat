@echo off
REM One-time setup: creates a virtual environment and installs dependencies.
cd /d "%~dp0"
where py >nul 2>nul && (py -3.12 -m venv .venv || py -3 -m venv .venv) || python -m venv .venv
if not exist .venv\Scripts\python.exe (
  echo Could not create the virtual environment. Install Python 3.10-3.12 from python.org and retry.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if not exist models\quality_sisa.json (
  echo Training the quality model and running the Responsible AI evaluation - this takes a few minutes...
  .venv\Scripts\python.exe -W ignore -m evaluation.run_evaluation
)
echo.
echo Setup complete. Start the app with run_app.bat
pause
