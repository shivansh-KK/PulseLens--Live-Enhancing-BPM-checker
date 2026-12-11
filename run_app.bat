@echo off
REM Starts PulseLens and opens it in your browser (http://localhost:8501).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: setting up...
  call setup.bat
)
.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.port 8501
