@echo off
title Full study exactly as in the paper (both sizes, all experiments)
rem Regenerates everything from fixed seeds; the result CSVs and tables should match data/results_v4 (local-feature ranker, E1-E15). Resumable: rerun the launcher to continue after an interruption.
rem Time: about 3 hours with 8 cores (longer on fewer).  Output: results_rerun/summary.md and results_rerun/tables/
powershell -NoProfile -Command "try{$u=$Host.UI.RawUI;$b=$u.BufferSize;$b.Width=150;$b.Height=3000;$u.BufferSize=$b;$w=$u.WindowSize;$w.Width=150;$w.Height=40;$u.WindowSize=$w}catch{}" >nul 2>nul
call "%~dp0_env.bat" || exit /b 1
echo.
echo === Full study exactly as in the paper (both sizes, all experiments) (about 3 hours with 8 cores (longer on fewer)) ===
echo.
"%PY%" run.py all --out results_rerun --feats local --jobs %JOBS% && "%PY%" diag_false_accept.py --out results_rerun --size 128 --jobs %JOBS% && "%PY%" make_tables.py results_rerun results_rerun
if errorlevel 1 ( echo. & echo FAILED - see the messages above. ) else ( echo. & echo Finished. Output: results_rerun\summary.md and results_rerun\tables\ )
if exist results_rerun\summary.md start "" notepad results_rerun\summary.md
pause
