@echo off
setlocal

where conda >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Conda is not installed or not in PATH. 
    echo Install Miniconda/Anaconda and add to your PATH.
    pause
    exit /b 1
)

echo Activating nlp environment...
call conda activate psych_nlp

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to activate environment 'psych_nlp'.
    echo Run setup.bat first to create the environment.
    pause
    exit /b 1
)

echo Starting application 
streamlit run src/app.py