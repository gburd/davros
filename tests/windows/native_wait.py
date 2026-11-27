"""native_wait.py <winpid> <outfile>: waits for a native Windows process and
writes its exit code to <outfile> (tests/windows/e2e_env.sh).

Git Bash's `wait` reports 130 for a native process that received a console
Ctrl-C, whatever that process returned, so the e2e scripts' "exits 0 after
SIGTERM" checks need the code Windows recorded. <outfile>.ready appears once
the process handle is open, so the caller can signal the process after that.
"""
import ctypes
import sys

k = ctypes.windll.kernel32
SYNCHRONIZE, QUERY_LIMITED_INFORMATION = 0x00100000, 0x1000
h = k.OpenProcess(SYNCHRONIZE | QUERY_LIMITED_INFORMATION, False, int(sys.argv[1]))
open(sys.argv[2] + ".ready", "w").close()
if not h:
    sys.exit(1)
k.WaitForSingleObject(h, 0xFFFFFFFF)
code = ctypes.c_ulong(0)
k.GetExitCodeProcess(h, ctypes.byref(code))
with open(sys.argv[2], "w") as f:
    f.write("%d\n" % code.value)
