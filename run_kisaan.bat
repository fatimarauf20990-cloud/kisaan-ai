@echo off
setlocal
cd /d "%~dp0"
title Kisaan AI
echo ==========================================
echo   Kisaan AI - crop leaf disease classifier
echo ==========================================
echo.

rem ---- 1. Existing virtual environment? -------------------------------
set "VPY=%CD%\.venv\Scripts\python.exe"
if exist "%VPY%" (
  "%VPY%" -c "import sys" >nul 2>&1
  if errorlevel 1 (
    echo The existing .venv does not work on this PC. Recreating it...
    rmdir /s /q ".venv"
    del /q ".venv\kisaan_req_stamp" >nul 2>&1
  )
)
if exist "%VPY%" goto have_venv

rem ---- 2. Find a supported Python (TensorFlow 2.22.0 needs 3.10 - 3.14) ---
set "PYCMD="
where py >nul 2>&1
if errorlevel 1 goto try_path
for %%V in (3.14 3.13 3.12 3.11 3.10) do (
  if not defined PYCMD (
    py -%%V -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PYCMD=py -%%V"
  )
)
if defined PYCMD goto have_python

:try_path
where python >nul 2>&1
if errorlevel 1 goto no_python
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1
if errorlevel 1 goto no_python
set "PYCMD=python"

:have_python
echo Using Python: %PYCMD%
echo Creating virtual environment in .venv ...
%PYCMD% -m venv ".venv"
if errorlevel 1 goto fail
goto have_venv

:no_python
echo.
echo No suitable Python was found.
echo Kisaan AI needs Python 3.10, 3.11, 3.12, 3.13 or 3.14 (64-bit).
echo.
where winget >nul 2>&1
if errorlevel 1 goto no_winget
set "ANS="
set /p "ANS=Install Python 3.13 now using winget? [Y/N]: "
if /i not "%ANS%"=="Y" goto manual_python
winget install -e --id Python.Python.3.13
if errorlevel 1 goto fail
echo.
echo Python was installed. Please close this window and double-click
echo run_kisaan.bat again so the new Python is picked up.
echo.
pause
exit /b 0

:no_winget
:manual_python
echo Download Python from https://www.python.org/downloads/windows/
echo During setup, tick "Add python.exe to PATH". Then run this file again.
echo.
pause
exit /b 1

rem ---- 3. Install requirements when needed -----------------------------
:have_venv
set "STAMP=.venv\kisaan_req_stamp"
set "NEED=1"
if exist "%STAMP%" (
  fc /b "requirements.txt" "%STAMP%" >nul 2>&1
  if not errorlevel 1 set "NEED=0"
)
if "%NEED%"=="0" (
  echo Requirements already installed - skipping installation.
  goto check_models
)
echo.
echo First run: installing the required packages. This can take 5-10 minutes
echo and needs an internet connection. Please wait...
echo.
"%VPY%" -m pip install --upgrade pip --quiet --disable-pip-version-check
"%VPY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto fail
copy /y "requirements.txt" "%STAMP%" >nul
echo.
echo Installation finished.

rem ---- 4. Trained models? ----------------------------------------------
:check_models
set "HAVE_MODEL="
for /d %%D in ("outputs\models\*") do if exist "%%D\model.keras" set "HAVE_MODEL=1"
if not defined HAVE_MODEL (
  echo.
  echo WARNING: no trained model found in outputs\models\*\model.keras
  echo The app will start but will show "No trained model".
  echo See README.md for how to train or obtain the models.
)

rem ---- 5. Pick a free port ---------------------------------------------
set "PORT="
for /f %%P in ('powershell -NoProfile -Command "foreach($p in 8501..8510){try{$l=New-Object Net.Sockets.TcpListener([Net.IPAddress]::Any,$p);$l.Start();$l.Stop();$p;break}catch{}}"') do set "PORT=%%P"
if not defined PORT (
  echo No free port found between 8501 and 8510.
  goto fail
)
set "URL=http://127.0.0.1:%PORT%"

rem ---- 6. Open the browser once the server is up -----------------------
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{$r=Invoke-WebRequest -UseBasicParsing -Uri '%URL%/_stcore/health' -TimeoutSec 2;if($r.StatusCode -eq 200){try{Start-Process -FilePath 'chrome.exe' -ArgumentList '%URL%' -ErrorAction Stop}catch{Start-Process '%URL%'};break}}catch{};Start-Sleep -Seconds 1}"

echo.
echo ==========================================
echo   Starting Kisaan AI at %URL%
echo   Opening Google Chrome, or your default browser if Chrome is unavailable.
echo   Close this window to stop the app.
echo ==========================================
echo.
set "PYTHONPATH=%CD%\src"
"%VPY%" -m streamlit run "app\streamlit_app.py" --server.address 127.0.0.1 --server.port %PORT% --server.headless true --browser.gatherUsageStats false
if errorlevel 1 goto fail
pause
exit /b 0

:fail
echo.
echo Something went wrong (see the messages above).
echo.
pause
exit /b 1
