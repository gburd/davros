@echo off
rem vksdk.bat: a minimal Vulkan "SDK" in vk:
rem Khronos headers from a Linux host's vulkan-headers (vkh.tar), an import library for System32's
rem vulkan-1.dll (dumpbin + lib), and the commit's embedded shaders vk_shaders.c and
rem gpu\vk_shaders.h as a Linux host's glslc compiled them. Installs nothing.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set V=%GATE5_DIR%\vk
if exist %V% rmdir /s /q %V%
mkdir %V%\lib
mkdir %V%\shaders\gpu
cd /d %V%
tar -xf ..\vkh.tar
copy /y ..\vk_shaders.c shaders\vk_shaders.c >nul
copy /y ..\vk_shaders.h shaders\gpu\vk_shaders.h >nul
dumpbin /nologo /exports C:\Windows\System32\vulkan-1.dll > exports.txt
echo LIBRARY vulkan-1> vulkan-1.def
echo EXPORTS>> vulkan-1.def
powershell -NoProfile -Command "Get-Content exports.txt | Where-Object { $_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(vk\w+)' } | ForEach-Object { $matches[1] }" >> vulkan-1.def
lib /nologo /def:vulkan-1.def /machine:x64 /out:lib\vulkan-1.lib > lib.log 2>&1
if exist lib\vulkan-1.lib if exist include\vulkan\vulkan.h if exist shaders\gpu\vk_shaders.h (echo PASS Vulkan SDK stand-in: headers, vulkan-1.lib, the commit's shaders & exit /b 0)
echo FAIL Vulkan SDK stand-in: see vk
exit /b 1
