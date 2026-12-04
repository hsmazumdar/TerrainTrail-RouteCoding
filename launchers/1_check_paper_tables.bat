@echo off
title Rebuild the paper's tables from the published results
rem Recomputes every table in the paper (medians, ratios, Wilcoxon tests) from the per-route CSVs in data/results_v3 and data/results_v4.
rem Time: under 1 minute.  Output: data/results_v3/tables/ and data/results_v4/tables/
powershell -NoProfile -Command "try{$u=$Host.UI.RawUI;$b=$u.BufferSize;$b.Width=150;$b.Height=3000;$u.BufferSize=$b;$w=$u.WindowSize;$w.Width=150;$w.Height=40;$u.WindowSize=$w}catch{}" >nul 2>nul
call "%~dp0_env.bat" || exit /b 1
echo.
echo === Rebuild the paper's tables from the published results (under 1 minute) ===
echo.
"%PY%" make_tables.py data/results_v3 data/results_v4
if errorlevel 1 ( echo. & echo FAILED - see the messages above. ) else ( echo. & echo Finished. Output: data\results_v3\tables\ and data\results_v4\tables\ )
if exist data\results_v3\paper_assets\FIGURES_AND_TABLES.md echo Compare with data\results_v3\paper_assets\FIGURES_AND_TABLES.md and the tables in the paper.
pause
