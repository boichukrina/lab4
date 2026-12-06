@echo off
rem One-click launcher for Windows: creates .venv, installs requirements, starts Streamlit.
cd /d "%~dp0"
set PY=python
where py >nul 2>nul
if %errorlevel%==0 set PY=py

if not exist .venv (
    echo Creating virtual environment...
    %PY% -m venv .venv
    if errorlevel 1 goto nopython
)
call .venv\Scripts\activate.bat
echo Installing requirements (first run takes a few minutes)...
python -m pip install -q -r requirements.txt
if errorlevel 1 goto fail
if not exist .env copy .env.example .env >nul
echo Starting app at http://localhost:8501
streamlit run app.py
pause
exit /b 0

:nopython
echo Python not found. Install Python 3.10+ from https://www.python.org/downloads/
pause
exit /b 1

:fail
echo Failed to install requirements.
pause
exit /b 1
