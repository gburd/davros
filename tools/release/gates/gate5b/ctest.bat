@echo off
rem ctest.bat <dir> <run>: ctest in C:\w\<dir> (--timeout 900 -j 4), log
rem C:\w\ctest-<dir>-<run>.log. run5b.bat runs it twice in each build directory: the second run takes the
rem tests in ctest's cost order, which the first run wrote (CTestCostData.txt; row 1-100).
set PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%
cd /d C:\w\%1
ctest --timeout 900 -j 4 --output-on-failure > ..\ctest-%1-%2.log 2>&1
echo ctest %1 %2 rc=%errorlevel%
powershell -NoProfile -Command "Get-Content ..\ctest-%1-%2.log | Select-String -Pattern 'tests passed|\*\*\*Failed|\*\*\*Timeout|Not Run|FAIL:' | Select-Object -Last 20 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(150, $_.Line.Length)) }"
