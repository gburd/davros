# setup.ps1 (gate 5b's builder): Visual Studio 2022 Build Tools with the C++ workload, its CMake and
# Ninja, and clang-cl.
# Runs detached; progress in C:\w\setup.log, "SETUP_DONE" at the end.
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force C:\w | Out-Null
Start-Transcript -Path C:\w\setup.log -Append
$ProgressPreference = "SilentlyContinue"
for ($i = 0; $i -lt 3; $i++) {
    try { Invoke-WebRequest -UseBasicParsing -Uri "https://aka.ms/vs/17/release/vs_BuildTools.exe" -OutFile C:\w\vs_bt.exe; break } catch { Start-Sleep 10 }
}
"vs installer: $((Get-Item C:\w\vs_bt.exe).Length) bytes"
$p = Start-Process -Wait -PassThru -FilePath C:\w\vs_bt.exe -ArgumentList "--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --add Microsoft.VisualStudio.Component.VC.CMake.Project --add Microsoft.VisualStudio.Component.VC.Llvm.Clang --add Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset"
"vs installer exit code: $($p.ExitCode)"
$bt = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
"vcvars64: $(Test-Path "$bt\VC\Auxiliary\Build\vcvars64.bat")"
"cmake: $(Test-Path "$bt\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe")"
"ninja: $(Test-Path "$bt\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe")"
"clang-cl: $(Test-Path "$bt\VC\Tools\Llvm\x64\bin\clang-cl.exe")"
"tar: $(Test-Path C:\Windows\System32\tar.exe)"
"SETUP_DONE"
Stop-Transcript
