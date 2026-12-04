@echo off
setlocal
title Paper 1 v3 - FULL study (do not close this window)
rem Paper 1 v3 full study (drainage/ridge trails, trace checksum, segment-level hierarchy).
rem 1) copies the code from the SSD to %USERPROFILE%\TrailPhrases_v3_run (internal disk, safe from SSD dropouts)
rem 2) runs "run.py all --out results_v3" there (resumable: finished parts are skipped on restart)
rem 3) copies results_v3 back to the SSD: ..\Results\results_v3
set "SRC=%~dp0"
set "SRC=%SRC:~0,-1%"
set "DST=%SRC%\..\Results\results_v3"
set "RUN=%USERPROFILE%\TrailPhrases_v3_run"
set "JOBS=8"
rem Keep an earlier run instead of resuming it (the first v3 run used coarse stretch lengths)
if exist "%DST%\_DONE.txt" if not exist "%DST%_bins3" move "%DST%" "%DST%_bins3"
if exist "%RUN%\results_v3\summary.md" if not exist "%RUN%\results_v3_bins3" move "%RUN%\results_v3" "%RUN%\results_v3_bins3"
echo Copying code to %RUN% ...
robocopy "%SRC%\trailphrase" "%RUN%\trailphrase" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP
if %ERRORLEVEL% GEQ 8 ( echo COPY TO INTERNAL DISK FAILED & pause & exit /b 1 )
copy /y "%SRC%\run.py" "%RUN%\" >nul
copy /y "%SRC%\diag_false_accept.py" "%RUN%\" >nul
cd /d "%RUN%"
set "PYEXE="
set "PYARG="
where py >nul 2>nul && (set "PYEXE=py" & set "PYARG=-3")
if not defined PYEXE ( where python >nul 2>nul && set "PYEXE=python" )
if not defined PYEXE ( echo Python not found & pause & exit /b 1 )
set "LOG=%RUN%\results_v3_log.txt"
echo.>> "%LOG%"
echo ================================================================>> "%LOG%"
echo Started %DATE% %TIME% on %COMPUTERNAME% in %RUN% with %JOBS% parallel jobs>> "%LOG%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "cmd /c '%PYEXE% %PYARG% -u run.py all --out results_v3 --jobs %JOBS% 2>&1' | ForEach-Object { $_; Add-Content -Path '%LOG%' -Value $_ -Encoding UTF8 }"
echo Main study finished %DATE% %TIME% >> "%LOG%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "cmd /c '%PYEXE% %PYARG% -u diag_false_accept.py --out results_v3 --size 128 --jobs %JOBS% 2>&1' | ForEach-Object { $_; Add-Content -Path '%LOG%' -Value $_ -Encoding UTF8 }"
echo Finished %DATE% %TIME% >> "%LOG%"
copy /y "%LOG%" "results_v3\" >nul
echo Copying results_v3 back to the SSD ...
robocopy "%RUN%\results_v3" "%DST%" /E /XF *.pkl /NFL /NDL /NJH /NP >> "%LOG%"
if %ERRORLEVEL% GEQ 8 ( echo COPY BACK TO SSD FAILED - results are in %RUN%\results_v3 ) else ( echo Copied back to %DST% )
copy /y "%LOG%" "%DST%\" >nul
echo DONE> "%DST%\_DONE.txt"
echo Finished. Summary: %DST%\summary.md
