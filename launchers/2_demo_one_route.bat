@echo off
title One route, three checkpoint schemes, robot under noise
rem Plans one route on a mesa canvas, codes it, and lets the noisy robot walk it under three checkpoint schemes.
rem Time: under 1 minute.  Output: demo/demo_mesa.png and demo/demo_mesa.txt
powershell -NoProfile -Command "try{$u=$Host.UI.RawUI;$b=$u.BufferSize;$b.Width=150;$b.Height=3000;$u.BufferSize=$b;$w=$u.WindowSize;$w.Width=150;$w.Height=40;$u.WindowSize=$w}catch{}" >nul 2>nul
call "%~dp0_env.bat" || exit /b 1
echo.
echo === One route, three checkpoint schemes, robot under noise (under 1 minute) ===
echo.
"%PY%" run.py demo --family mesa --seed 3 --out demo
if errorlevel 1 ( echo. & echo FAILED - see the messages above. ) else ( echo. & echo Finished. Output: demo\demo_mesa.png and demo\demo_mesa.txt )
if exist demo\demo_mesa.png start "" demo\demo_mesa.png
pause
