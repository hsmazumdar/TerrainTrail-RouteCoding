@echo off
rem Shared helper: go to the repository folder, find Python, make/use .venv, install requirements once.
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" goto have_venv
set "SYSPY="
where py >nul 2>nul && set "SYSPY=py -3"
if not defined SYSPY ( where python >nul 2>nul && set "SYSPY=python" )
if not defined SYSPY (
  echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^) and run this launcher again.
  pause
  exit /b 1
)
echo Creating a private Python environment in .venv ^(first run only^) ...
%SYSPY% -m venv .venv || ( echo Could not create .venv & pause & exit /b 1 )
:have_venv
set "PY=%CD%\.venv\Scripts\python.exe"
set /a JOBS=%NUMBER_OF_PROCESSORS%-1
if %JOBS% GTR 8 set JOBS=8
if %JOBS% LSS 1 set JOBS=1
if exist ".venv\.installed" exit /b 0
echo Installing numpy, scipy, matplotlib, pandas ^(first run only, needs internet^) ...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt || ( echo Package installation failed & pause & exit /b 1 )
echo ok> ".venv\.installed"
exit /b 0
