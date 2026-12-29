@echo off
setlocal
rem gate5.bat (the Windows host, in %GATE5_DIR%, started detached by gate5.sh): release-candidate gate 5.
rem   plain builds (MSVC, clang-cl; tests on): 0 warning or error lines, ctest twice in the one
rem     build directory (each run its own line), golden Paris
rem   module builds (MSVC, clang-cl; -DDAVROS_VULKAN=ON and the OpenVINO module): 0 warning or
rem     error lines, ctest; on the Intel Arc GPU test_vk_ops and test_vk_model (SmolLM2-135M Q8_0); the NPU's
rem     test_prefill_dev and test_ov_graph; golden Paris through the Vulkan module
rem   Git Bash e2e (tests\windows\e2e_env.sh) on the MSVC module build: the CPU scripts that run
rem     on Windows, then the Arc and NPU ones (e2e.sh)
rem   each build directory's last ctest run: the test binaries' own result lines (count.ps1);
rem   row 1-96: test_tokenizer_types repeated until-fail:60 in each plain build (rep.bat)
rem One PASS / FAIL / SKIP / XFAIL / INFO line a step; the driver copies them. Logs stay in the gate's directory.
rem gate5-env.bat (written by gate5.sh): GATE5_DIR, GATE5_DIR_FWD, GATE5_OPENVINO,
rem GATE5_OPENVINO_FWD, GATE5_PYTHON, GATE5_BASH, GATE5_DIR_SH.
call "%~dp0gate5-env.bat"
set D=%GATE5_DIR%
cd /d %D%
if not exist models mkdir models
if exist mla-tiny.gguf move /y mla-tiny.gguf models\ >nul
for %%m in (smollm2.gguf smollm2-q8_0.gguf mla-tiny.gguf) do if not exist models\%%m echo FAIL setup: no models\%%m
for %%p in ("%GATE5_OPENVINO%\bin" "%GATE5_BASH%" "%GATE5_PYTHON%") do if not exist %%p echo FAIL setup: no %%p
powershell -NoProfile -Command "'INFO host ' + (Get-CimInstance Win32_Processor).Name + ', ' + ((Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' ' + $_.DriverVersion }) -join '; ')"
rem Read only: whether the host slept in the last 12 hours (Modern Standby: System events 506 entering,
rem 507 leaving) and which sleep states it has. Nothing on the host is changed.
powershell -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; Id=506,507; StartTime=(Get-Date).AddHours(-12)} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | ForEach-Object { 'INFO host standby event ' + $_.Id + ' at ' + $_.TimeCreated.ToUniversalTime().ToString('s') + 'Z' }"
for /f "delims=" %%l in ('powercfg /a') do echo INFO host powercfg /a: %%l
rem Read only: how the host stopped in the last 12 hours (41 Kernel-Power: no clean shutdown; 6008: the
rem previous shutdown was unexpected; 1001: a bugcheck; 1074, 6006: a shutdown that was asked for).
powershell -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,1001,1074,6006,6008; StartTime=(Get-Date).AddHours(-12)} -ErrorAction SilentlyContinue | Sort-Object TimeCreated | Select-Object -Last 12 | ForEach-Object { 'INFO host power event ' + $_.Id + ' (' + $_.ProviderName + ') at ' + $_.TimeCreated.ToUniversalTime().ToString('s') + 'Z' }"
if exist src rmdir /s /q src
mkdir src
tar -m -xf src.tar -C src > untar.log 2>&1
if errorlevel 1 (echo FAIL untar of src.tar & exit /b 1)
mklink /J src\models %D%\models >nul
call %D%\vksdk.bat
for %%c in (cl clang-cl) do (
  if exist b-%%c rmdir /s /q b-%%c
  call %D%\build.bat b-%%c %%c plain
  call %D%\ctest.bat b-%%c run1
  call %D%\ctest.bat b-%%c run2
  powershell -NoProfile -ExecutionPolicy Bypass -File %D%\count.ps1 b-%%c
  call %D%\rep.bat b-%%c test_tokenizer_types 60
  call %D%\golden.bat b-%%c
)
for %%c in (cl clang-cl) do (
  if exist bv-%%c rmdir /s /q bv-%%c
  call %D%\build.bat bv-%%c %%c modules
  call %D%\ctest.bat bv-%%c run1
  powershell -NoProfile -ExecutionPolicy Bypass -File %D%\count.ps1 bv-%%c
  call %D%\dev.bat bv-%%c
)
"%GATE5_BASH%" -lc "bash %GATE5_DIR_SH%/e2e.sh bv-cl"
powershell -NoProfile -Command "$l = @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -like '%GATE5_DIR%\*' -and $_.Name -ne 'cmd.exe' }); if ($l.Count) { 'FAIL leftover processes from the gate: ' + (($l | ForEach-Object { $_.Name + ' ' + $_.ProcessId }) -join ', ') } else { 'PASS no process of drc left running' }"
endlocal
