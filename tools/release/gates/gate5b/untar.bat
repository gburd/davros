@echo off
rem untar.bat: replace C:\w\src with C:\w\src.tar
cd /d C:\w
if exist src rmdir /s /q src
mkdir src
tar -m -xf src.tar -C src > untar.log 2>&1
if errorlevel 1 (echo UNTAR FAILED & exit /b 1)
echo UNTAR-OK
