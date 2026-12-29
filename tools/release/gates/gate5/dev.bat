@echo off
setlocal
rem dev.bat <dir>: the module build <dir> on the host's devices. The Intel Arc GPU (Vulkan):
rem test_vk_ops and the limits it reports (row 5-283); test_vk_model (vkm.ps1: its result line,
rem a device line naming the Arc, part 23b's "KV in 4/16 buffers" and part 23c's "sliding
rem blocks" lines all "same bits") on SmolLM2-135M Q8_0 and F16 and on the MLA tiny (as
rem DAVROS_TEST_MODEL: Windows has no fork; its near-tie lines are row 1-103, XFAIL), then part
rem 23c alone (DAVROS_VK_TEST_PART=swa); golden Paris on --device vulkan. The OpenVINO module's
rem own tests (test_ov_graph, test_prefill_dev: its graphs and the prefill plumbing, no NPU
rem needed); the NPU itself serves in e2e.sh.
set OVB=%GATE5_OPENVINO%
set PATH=%OVB%\bin\intel64\Release;%OVB%\3rdparty\tbb\bin;%PATH%
set DAVROS_BACKEND_PATH=%GATE5_DIR%\%1
set DAVROS_CACHE_DIR=%GATE5_DIR%\cache
set DAVROS_TEST_MODEL=%GATE5_DIR%\models\smollm2-q8_0.gguf
call %GATE5_DIR%\one.bat %1 test_vk_ops 1800 "Arc test_vk_ops"
findstr /c:"device:" %GATE5_DIR%\one-%1-test_vk_ops.log | findstr /c:"Arc" >nul || echo FAIL %1 Arc test_vk_ops: its device line does not name the Arc
powershell -NoProfile -ExecutionPolicy Bypass -File %GATE5_DIR%\limits.ps1 %1
powershell -NoProfile -ExecutionPolicy Bypass -File %GATE5_DIR%\vkm.ps1 %1 smollm2-q8_0 smollm2-q8_0.gguf 3600
powershell -NoProfile -ExecutionPolicy Bypass -File %GATE5_DIR%\vkm.ps1 %1 smollm2-f16 smollm2.gguf 3600
powershell -NoProfile -ExecutionPolicy Bypass -File %GATE5_DIR%\vkm.ps1 %1 mla-tiny mla-tiny.gguf 3600 mla
powershell -NoProfile -ExecutionPolicy Bypass -File %GATE5_DIR%\vkm.ps1 %1 swa-part-q8_0 smollm2-q8_0.gguf 1800 swa
call %GATE5_DIR%\golden.bat %1 --device vulkan --placement single
call %GATE5_DIR%\one.bat %1 test_ov_graph 900 "OpenVINO test_ov_graph"
call %GATE5_DIR%\one.bat %1 test_prefill_dev 2400 "OpenVINO test_prefill_dev"
endlocal
