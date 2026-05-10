@echo off 
setlocal 

echo Checking for Conda...

where conda >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo Conda is not installed or not in PATH. 
    echo Install Miniconda/Anaconda and add to your PATH.
    pause
    exit /b 1
)

echo Conda found 
echo Creating Conda environment

call conda env create -f environment.yml 

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to create environment
    pause 
    exit /b 1  
)

echo Activating NLP environment... 
call conda activate psych_nlp

REM fixing a srsly package issue
pip uninstall srsly -y >nul 2>nul
pip install srsly --no-cache-dir

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to activate environment 'psych_nlp'.
    echo Run setup.bat first to create the environment.
    pause
    exit /b 1
)

echo Downloading ScispaCy model...
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_md-0.5.4.tar.gz

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to downloda the ScispaCy model, check the error code. 
    pause
    exit /b 1
)

echo Setup complete, use run.bat to start the application 
pause 