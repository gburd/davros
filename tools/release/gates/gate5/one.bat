@echo off
setlocal
rem one.bat <dir> <test> <secs> "<label>": one test binary from the source root with a time limit.
rem PASS needs exit 0 and a count line with no FAILED; the line and the skip count are printed.
cd /d %GATE5_DIR%\src
powershell -NoProfile -Command "$p = Start-Process -FilePath ..\%1\%2.exe -NoNewWindow -PassThru -RedirectStandardOutput ..\one-%1-%2.log -RedirectStandardError ..\one-%1-%2.err; $null = $p.Handle; if (-not $p.WaitForExit(%3 * 1000)) { $p.Kill(); $rc = 'timeout' } else { $rc = $p.ExitCode }; $l = @(Get-Content ..\one-%1-%2.log); $r = @($l | Select-String -Pattern 'tests passed' | Select-Object -Last 1 | ForEach-Object { $_.Line.Trim() }); $s = @($l | Select-String -Pattern 'skipped').Count; $d = @($l | Select-String -Pattern 'device:' | Select-Object -First 1 | ForEach-Object { $_.Line.Trim() }); if ($rc -eq 0 -and $r.Count -and $r[0] -notmatch 'FAILED') { 'PASS %1 %~4: ' + $r[0] + ' [' + $s + ' skip lines] ' + $d } else { 'FAIL %1 %~4: exit ' + $rc + ', ' + $(if ($r.Count) { $r[0] } else { 'no result line' }) + ', log drc\one-%1-%2.log ' + $d }"
endlocal
