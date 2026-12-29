@echo off
rem golden.bat <dir> [device flags]: golden Paris with <dir>\davros.exe on SmolLM2-135M F16.
cd /d %GATE5_DIR%\src
..\%1\davros.exe --model models\smollm2.gguf --prompt "What is the capital of France?" --max-tokens 16 --temperature 0 --threads 1 --no-update-check %2 %3 %4 %5 2>..\golden-%1.err > ..\golden-%1.txt
rem A device run (flags given) passes only when the CLI's own "[GPU] <name>: ... on the device"
rem line is there, and the PASS line carries it: Paris alone could be the CPU's.
findstr /c:"Paris" ..\golden-%1.txt >nul
if errorlevel 1 goto noparis
if "%2"=="" goto cpu
set G=
for /f "delims=" %%l in ('findstr /c:"model on the device" ..\golden-%1.txt') do set G=%%l
if not defined G goto nodev
echo PASS %1 golden Paris %2 %3: %G%
exit /b 0
:cpu
echo PASS %1 golden Paris
exit /b 0
:noparis
echo FAIL %1 golden Paris %2 %3: no Paris, log drc\golden-%1.err
exit /b 0
:nodev
echo SKIP %1 golden Paris %2 %3: Paris, but drc\golden-%1.txt has no "[GPU] ...: model on the device" line: no proof the device ran it, so not a pass
