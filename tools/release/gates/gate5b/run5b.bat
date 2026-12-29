@echo off
rem run5b.bat (gate 5b, in C:\w on the builder): the tool versions, fresh MSVC and clang-cl builds with
rem tests, ctest twice in each build directory, the golden prompt with each. The logs the driver reads
rem go into C:\w\gate5b-logs.tar.
cd /d C:\w
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\Llvm\x64\bin;%PATH%
cl 2>&1 | findstr /c:"Version"
clang-cl --version 2>&1 | findstr /c:"version"
cmake --version 2>&1 | findstr /c:"version"
call C:\w\untar.bat
if errorlevel 1 exit /b 1
rem ctest runs each test in C:\w\src: without the models there test_server_procs passes with its
rem model checks skipped (133 of 142). Copy them in, and show what is there.
if not exist C:\w\src\models mkdir C:\w\src\models
for %%m in (smollm2.gguf smollm2-q8_0.gguf) do if exist C:\w\models\%%m copy /y C:\w\models\%%m C:\w\src\models\ >nul
for %%m in (smollm2.gguf smollm2-q8_0.gguf) do if exist C:\w\src\models\%%m echo model in src\models: %%m
cd /d C:\w
if exist bmsvc rmdir /s /q bmsvc
if exist bclang rmdir /s /q bclang
call C:\w\build.bat bmsvc cl ON
call C:\w\build.bat bclang clang-cl ON
call C:\w\ctest.bat bmsvc run1
call C:\w\ctest.bat bclang run1
call C:\w\ctest.bat bmsvc run2
call C:\w\ctest.bat bclang run2
call C:\w\golden.bat bmsvc
call C:\w\golden.bat bclang
cd /d C:\w
tar -cf gate5b-logs.tar warn-bmsvc.log warn-bclang.log ctest-bmsvc-run1.log ctest-bclang-run1.log ctest-bmsvc-run2.log ctest-bclang-run2.log
exit /b 0
