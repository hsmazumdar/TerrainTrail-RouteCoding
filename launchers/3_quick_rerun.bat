@echo off
title Small end-to-end rerun of all experiments (pilot)
rem Regenerates canvases, trains the ranker, and runs experiments E1-E9 on a reduced set (3 canvases per family, 128 x 128 only). Numbers are close to, not identical with, the paper.
rem Time: about 1-3 minutes.  Output: results_pilot/summary.md
powershell -NoProfile -Command "try{$u=$Host.UI.RawUI;$b=$u.BufferSize;$b.Width=150;$b.Height=3000;$u.BufferSize=$b;$w=$u.WindowSize;$w.Width=150;$w.Height=40;$u.WindowSize=$w}catch{}" >nul 2>nul
call "%~dp0_env.bat" || exit /b 1
echo.
echo === Small end-to-end rerun of all experiments (pilot) (about 1-3 minutes) ===
echo.
"%PY%" run.py pilot --out results_pilot --jobs %JOBS%
if errorlevel 1 ( echo. & echo FAILED - see the messages above. ) else ( echo. & echo Finished. Output: results_pilot\summary.md )
if exist results_pilot\summary.md start "" notepad results_pilot\summary.md
pause
