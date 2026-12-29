@echo off
setlocal
rem build.bat <dir> <cl|clang-cl> <plain|modules>: drc\src built in <dir> with tests; modules
rem adds the Vulkan module (vk from vksdk.bat) and the OpenVINO module. Counts the build
rem log's warning and error lines; the OpenVINO SDK's own header (openvino.h) is counted apart.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\Llvm\x64\bin;%PATH%
cd /d %GATE5_DIR%
set OVR=%GATE5_OPENVINO_FWD%
set VK=%GATE5_DIR_FWD%/vk
set X=
if "%3"=="modules" set X=-DDAVROS_OPENVINO_DIR=%OVR% -DDAVROS_VULKAN=ON -DDAVROS_VK_SHADERS_DIR=%VK%/shaders -DVulkan_INCLUDE_DIR=%VK%/include -DVulkan_LIBRARY=%VK%/lib/vulkan-1.lib
cmake -S src -B %1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=%2 -DCMAKE_CXX_COMPILER=%2 -DENABLE_TESTS=ON %X% > cfg-%1.log 2>&1
if errorlevel 1 (echo FAIL %1 configure [%2, %3]: log drc\cfg-%1.log & exit /b 1)
cmake --build %1 --target all -j 8 -- -k 0 > build-%1.log 2>&1
set RC=%errorlevel%
findstr /r /c:"error C" /c:"error LNK" /c:"error:" /c:"fatal error" /c:"warning C" /c:"warning LNK" /c:"warning:" build-%1.log > warnall-%1.log
findstr /v /c:"openvino.h" warnall-%1.log > warn-%1.log
for /f %%n in ('type warn-%1.log ^| find /c /v ""') do set N=%%n
for /f %%n in ('findstr /c:"openvino.h" warnall-%1.log ^| find /c /v ""') do set NOV=%%n
if "%RC%"=="0" if "%N%"=="0" (echo PASS %1 build [%2, %3]: 0 warning or error lines, %NOV% more in the OpenVINO SDK header & exit /b 0)
echo FAIL %1 build [%2, %3]: rc %RC%, %N% warning or error lines, log drc\build-%1.log
powershell -NoProfile -Command "Get-Content warn-%1.log | Select-Object -First 3 | ForEach-Object { '  ' + $_.Substring(0, [Math]::Min(180, $_.Length)) }"
exit /b 1
