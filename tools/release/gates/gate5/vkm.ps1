# vkm.ps1 <dir> <tag> <model under drc\models> <secs> [swa|mla]: test_vk_model of the module build
# <dir> on the Intel Arc GPU with that file as DAVROS_TEST_MODEL (Windows has no fork, so the MLA
# tiny runs as the main model, never as a child). One PASS / XFAIL / FAIL / SKIP line.
#   (no mode) the whole test: its "N/N tests passed" line with N = N, exit 0, a device line that
#             names the Arc, part 23b's "KV in 4 buffers" and "KV in 16 buffers" lines all
#             "same bits", part 23c's "sliding blocks" lines all "same bits".
#   mla       the same without the sliding blocks (MLA keeps one kind of block). Its only allowed
#             FAILs are row 1-103's near-tie lines ("at most N near ties"): then XFAIL.
#   swa       DAVROS_VK_TEST_PART=swa, part 23c alone: the "sliding blocks" lines.
# A missing result line is a crash or a timeout: FAIL. Called from dev.bat, which sets
# DAVROS_BACKEND_PATH and DAVROS_CACHE_DIR.
# -Parse <log>: judge that log without running anything (the scripts' self-check, gates/win/selfcheck.sh).
param([string]$Dir, [string]$Tag, [string]$Model, [int]$Secs, [string]$Mode = '', [string]$Parse = '')
$D = $env:GATE5_DIR
$label = "$Dir Arc test_vk_model $Tag"
$log = "$D\one-$Dir-test_vk_model-$Tag.log"
$env:DAVROS_TEST_MODEL = "$D\models\$Model"
if ($Mode -eq 'swa') { $env:DAVROS_VK_TEST_PART = 'swa' }
else { Remove-Item Env:DAVROS_VK_TEST_PART -ErrorAction SilentlyContinue }
if ($Parse) { $log = $Parse; $rc = $Secs }   # self-check: <secs> stands for the exit status
else {
    if (-not (Test-Path $env:DAVROS_TEST_MODEL)) { "SKIP ${label}: no models\$Model on this host"; exit 0 }
    Set-Location "$D\src"
    $p = Start-Process -FilePath "$D\$Dir\test_vk_model.exe" -NoNewWindow -PassThru `
           -RedirectStandardOutput $log -RedirectStandardError "$D\one-$Dir-test_vk_model-$Tag.err"
    $null = $p.Handle
    if (-not $p.WaitForExit($Secs * 1000)) { $p.Kill(); $rc = 'timeout' } else { $rc = $p.ExitCode }
}
$l = @(Get-Content $log -ErrorAction SilentlyContinue)
$r = @($l | Select-String -Pattern '=== (\d+)/(\d+) tests passed' | Select-Object -Last 1)
$dev = @($l | Select-String -Pattern '^\s+device: ' | Select-Object -First 1 |
         ForEach-Object { $_.Line.Trim() })
if (-not $r.Count) {
    "FAIL ${label}: exit $rc, no result line (a crash or a timeout), log drc\one-$Dir-test_vk_model-$Tag.log"
    exit 0
}
$n = [int]$r[0].Matches[0].Groups[1].Value
$m = [int]$r[0].Matches[0].Groups[2].Value
$res = $r[0].Line.Trim()
$why = @()
if (-not $dev.Count -or $dev[0] -notmatch 'Arc') { $why += "its device line does not name the Arc ('$($dev -join '')')" }
# Part 23b and part 23c: the test's own lines (two leading spaces), not the module's [GPU] lines.
$kv = @($l | Select-String -Pattern '^\s+KV in \d+ buffers, ' | ForEach-Object { $_.Line })
$kv4 = @($kv | Where-Object { $_ -match 'KV in 4 buffers, .*: same bits\s*$' }).Count
$kv16 = @($kv | Where-Object { $_ -match 'KV in 16 buffers, .*: same bits\s*$' }).Count
$kvbad = @($kv | Where-Object { $_ -notmatch ': same bits\s*$' }).Count
$kvskip = @($l | Select-String -Pattern '^\s+\(KV split').Count
$sw = @($l | Select-String -Pattern '^\s+sliding blocks, ' | ForEach-Object { $_.Line })
$swbad = @($sw | Where-Object { $_ -notmatch 'same bits\s*$' }).Count
$swskip = @($l | Select-String -Pattern '^\s+\(sliding blocks').Count
$facts = ''
if ($Mode -ne 'swa') {
    if ($kv4 -lt 1 -or $kv16 -lt 1 -or $kvbad -gt 0 -or $kvskip -gt 0) {
        $why += "part 23b: $kv4 'KV in 4 buffers' and $kv16 'KV in 16 buffers' lines say same bits, $kvbad say otherwise, $kvskip skipped"
    }
    $facts = "KV in 4 buffers: $kv4 lines same bits, in 16: $kv16"
}
if ($Mode -ne 'mla') {
    if ($sw.Count -lt 1 -or $swbad -gt 0 -or $swskip -gt 0) {
        $why += "part 23c: $($sw.Count) 'sliding blocks' lines, $swbad not same bits, $swskip skipped"
    }
    if ($facts) { $facts += '; ' }
    $facts += "sliding blocks: $($sw.Count - $swbad) lines same bits"
}
$fl = @($l | Select-String -Pattern '^\s+FAIL: ' | ForEach-Object { $_.Line.Trim() })
$tie = @($fl | Where-Object { $_ -match 'kl_8bit_check .*at most \d+ near ties' }).Count
$tail = "$res [$facts] $($dev -join '')"
if ($why.Count -eq 0 -and $rc -eq 0 -and $n -eq $m) { "PASS ${label}: $tail" }
elseif ($why.Count -eq 0 -and $Mode -eq 'mla' -and $rc -eq 1 -and $fl.Count -eq ($m - $n) -and $tie -eq $fl.Count) {
    "XFAIL ${label} (row 1-103: its $tie FAILs are the near-tie count lines): $tail"
} else {
    if ($why.Count -eq 0) { $why += "exit status or count not clean ($($fl.Count) FAIL lines)" }
    "FAIL ${label}: exit $rc, $res; $($why -join '; '); log drc\one-$Dir-test_vk_model-$Tag.log"
    $fl | Select-Object -First 3 | ForEach-Object { '  ' + $_.Substring(0, [Math]::Min(180, $_.Length)) }
}
