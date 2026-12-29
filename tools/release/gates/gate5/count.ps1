# count.ps1 <dir>: the result lines of the last ctest run in drc\<dir> (Testing\Temporary\
# LastTest.log). A test binary's own "=== N/N tests passed" line is its count; a line with
# N < N or FAILED fails. A binary with no such line and no "=== All ... passed ===" line is
# named: ctest's own verdict (the exit status) is all the gate has for it, so the line is SKIP,
# not PASS, while any is left. The Vulkan binaries run outside ctest (dev.bat), where a missing
# result line is a FAIL.
param([string]$Dir, [string]$File = '')   # -File: another log (a self-check elsewhere)
$f = if ($File) { $File } else { "$env:GATE5_DIR\$Dir\Testing\Temporary\LastTest.log" }
if (-not (Test-Path $f)) { "FAIL $Dir result lines: no $Dir\Testing\Temporary\LastTest.log"; exit 0 }
$name = ''; $has = 0; $t = 0; $k = 0; $alt = 0; $bad = @(); $no = @()
function Close-Test {
    if (-not $script:name) { return }
    if ($script:has -eq 1) { $script:k++ } elseif ($script:has -eq 2) { $script:alt++ }
    else { $script:no += $script:name }
}
foreach ($x in Get-Content $f) {
    if ($x -match '^\d+/\d+ Testing: (.+)$') { Close-Test; $name = $matches[1]; $has = 0; $t++ }
    elseif ($x -match '=== (\d+)/(\d+) tests passed') {
        $has = 1
        if ($matches[1] -ne $matches[2] -or $x -match 'FAILED') { $bad += "$name ($($matches[0]))" }
    }
    elseif ($has -eq 0 -and $x -match '=== All .+ passed ===') { $has = 2 }
}
Close-Test
$head = "$Dir result lines: $k of $t test binaries print N/N tests passed, $alt more 'All ... passed'"
if ($bad.Count) { "FAIL ${head}; a count that is not N/N: $($bad -join ', ')" }
elseif ($no.Count) {
    $names = $no -join ' '
    "SKIP ${head}; $($no.Count) print neither (not judged beyond ctest's status): " +
        $names.Substring(0, [Math]::Min(600, $names.Length))
} else { "PASS ${head}" }
