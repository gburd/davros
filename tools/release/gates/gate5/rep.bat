@echo off
setlocal
rem rep.bat <dir> <test> <n>: one ctest test of <dir> repeated until it fails, at most <n>
rem times (row 1-96: test_tokenizer_types' "fails at once" check). PASS needs ctest's exit 0 and
rem no failed line; the line carries how many "Passed" lines ctest printed.
set PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%
cd /d %GATE5_DIR%\%1
ctest -R "^%2$" --repeat until-fail:%3 --timeout 900 > ..\rep-%1-%2.log 2>&1
set RC=%errorlevel%
for /f %%n in ('findstr /c:"   Passed " ..\rep-%1-%2.log ^| find /c /v ""') do set NP=%%n
for /f %%n in ('findstr /c:"***Failed" /c:"***Timeout" /c:"***Exception" /c:"***Not Run" ..\rep-%1-%2.log ^| find /c /v ""') do set NF=%%n
if "%RC%"=="0" if "%NF%"=="0" (echo PASS %1 %2 repeated until-fail:%3 [row 1-96]: ctest rc 0, %NP% Passed lines, 0 failed& exit /b 0)
echo FAIL %1 %2 repeated until-fail:%3 [row 1-96]: ctest rc %RC%, %NP% Passed lines, %NF% failed, log drc\rep-%1-%2.log
endlocal
