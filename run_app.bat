@echo off
REM First run: creates venv, installs deps, trains model if missing, starts the app.
cd /d "%~dp0"
if not exist .venv (
    python -m venv .venv
    call .venv\Scripts\activate
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate
)
if not exist models\hybrid.joblib python train.py
streamlit run app.py
