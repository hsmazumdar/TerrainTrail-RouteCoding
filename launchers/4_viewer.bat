@echo off
title Interactive viewer (canvases, trails, routes, checkpoints)
rem Opens a window to browse terrains, plan routes and watch the robot decode them. Needs tkinter (bundled with python.org installers).
rem Time: interactive.  Output: a window
powershell -NoProfile -Command "try{$u=$Host.UI.RawUI;$b=$u.BufferSize;$b.Width=150;$b.Height=3000;$u.BufferSize=$b;$w=$u.WindowSize;$w.Width=150;$w.Height=40;$u.WindowSize=$w}catch{}" >nul 2>nul
call "%~dp0_env.bat" || exit /b 1
echo.
echo === Interactive viewer (canvases, trails, routes, checkpoints) (interactive) ===
echo.
"%PY%" gui.py --prior data/results_v3/prior_128.json
if errorlevel 1 ( echo. & echo FAILED - see the messages above. ) else ( echo. & echo Finished. Output: a window )
pause
