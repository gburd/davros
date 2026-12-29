@echo off
setlocal
rem ctest.bat <dir> <label>: ctest in <dir> (the Vulkan tests apart: dev.bat runs them on the
rem Arc). gate5.bat runs it twice in one build directory: the second run takes the tests in
rem ctest's cost order, which the first run wrote (row 1-100).
set PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%PATH%
cd /d %GATE5_DIR%\%1
ctest --timeout 900 -j 4 -E "test_vk_" --output-on-failure > ..\ctest-%1-%2.log 2>&1
set RC=%errorlevel%
set R=no result line
for /f "delims=" %%l in ('findstr /c:"tests passed" ..\ctest-%1-%2.log') do set R=%%l
if "%RC%"=="0" (echo PASS %1 ctest %2: %R%) else (echo FAIL %1 ctest %2: rc %RC%, %R%, log drc\ctest-%1-%2.log)
if not "%RC%"=="0" powershell -NoProfile -Command "Get-Content ..\ctest-%1-%2.log | Select-String -Pattern '\*\*\*Failed|\*\*\*Timeout|Not Run' | Select-Object -First 3 | ForEach-Object { '  ' + $_.Line.Substring(0, [Math]::Min(150, $_.Line.Length)) }"
endlocal
