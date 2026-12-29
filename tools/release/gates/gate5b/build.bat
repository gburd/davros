@echo off
setlocal
rem build.bat <dir> <cl|clang-cl> <tests ON|OFF> [target] [extra cmake args]: build C:\w\src in C:\w\<dir>
rem (gate 5b's builder: Visual Studio 2022 Build Tools). Prints the build's status and the count of
rem warning or error lines, kept in C:\w\warn-<dir>.log.
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\x64\bin;%PATH%
cd /d C:\w
set T=%4
if "%T%"=="" set T=all
cmake -S src -B %1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=%2 -DCMAKE_CXX_COMPILER=%2 -DENABLE_TESTS=%3 %5 %6 > cfg-%1.log 2>&1
if errorlevel 1 (echo CONFIGURE FAILED & powershell -NoProfile -Command "Get-Content cfg-%1.log -Tail 8" & exit /b 1)
cmake --build %1 --target %T% -j 16 -- -k 0 > build-%1.log 2>&1
echo build %1 rc=%errorlevel%
findstr /r /c:"error C" /c:"error LNK" /c:"error:" /c:"fatal error" /c:"warning C" /c:"warning LNK" /c:"warning:" build-%1.log > warn-%1.log
echo warning-or-error-lines:
type warn-%1.log | find /c /v ""
powershell -NoProfile -Command "Get-Content warn-%1.log | Select-Object -First 12 | ForEach-Object { $_.Substring(0, [Math]::Min(200, $_.Length)) }"
endlocal
