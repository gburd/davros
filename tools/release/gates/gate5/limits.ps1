# limits.ps1 <dir>: the Arc's buffer limits (row 5-283), as test_vk_ops of drc\<dir> printed them
# (vk_max_buffer: the advisory maxMemoryAllocationSize and the hard maxBufferSize) and as
# vulkaninfo reports them. INFO lines: facts for the lead, no verdict. Read-only.
param([string]$Dir)
$D = $env:GATE5_DIR
$l = @(Get-Content "$D\one-$Dir-test_vk_ops.log" -ErrorAction SilentlyContinue |
       Select-String -Pattern 'largest buffer:' | Select-Object -First 1 | ForEach-Object { $_.Line.Trim() })
if ($l.Count) { "INFO $Dir Arc limits (test_vk_ops): $($l[0])" }
else { "FAIL $Dir Arc limits: test_vk_ops printed no 'largest buffer' line" }
$vi = 'C:\Windows\System32\vulkaninfo.exe'
if (Test-Path $vi) {
    $o = @(& $vi 2>$null |
           Select-String -Pattern 'deviceName|maxMemoryAllocationSize|maxBufferSize|maxStorageBufferRange' |
           ForEach-Object { ($_.Line.Trim() -replace '\s+', ' ') } | Select-Object -First 4)
    "INFO $Dir Arc limits (vulkaninfo): $($o -join '; ')"
} else { "INFO $Dir Arc limits (vulkaninfo): not installed" }
