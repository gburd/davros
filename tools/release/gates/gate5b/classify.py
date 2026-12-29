#!/usr/bin/env python3
"""classify.py <run.out> <log dir>: gate 5b's verdict lines from run5b.bat's output and its logs.

Against the builder's known baseline (master 25ca304a0, 2026-12-25): a build whose only
warning lines are C5287 about 'KvDiskKvType' and 'DvKvType' in src/engine/batch_core.c is XFAIL
(row 4-62; told by its text, since its line numbers move); a second ctest
in a build directory whose only failed test is test_server_procs is XFAIL (row 1-100). Anything
else that is not clean is FAIL. The first run's result stands: nothing here is rerun.
"""
import os
import re
import sys


def floor(name):
    """name's least count in ../floors.txt, or None."""
    here = os.path.dirname(os.path.abspath(__file__))
    for ln in lines(os.path.join(here, "..", "floors.txt")) or []:
        f = ln.split()
        if len(f) == 2 and f[0] == name:
            return int(f[1])
    return None


def lines(path):
    if not os.path.exists(path):
        return None
    return open(path, errors="replace").read().replace("\r", "").split("\n")


def build(raw, logs, d, cc):
    rc = next((m.group(1) for ln in raw if (m := re.match(rf"build {d} rc=(\d+)", ln))), None)
    w = lines(os.path.join(logs, f"warn-{d}.log"))
    if rc is None or w is None:
        return f"FAIL 5b {d} build ({cc}): no result (rc line or warn-{d}.log missing)"
    w = [x for x in w if x.strip()]
    known = [x for x in w if re.search(
        r"batch_core\.c\(\d+\): warning C5287: .*'KvDiskKvType' and 'DvKvType'", x)]
    if rc == "0" and not w:
        return f"PASS 5b {d} build ({cc}): rc 0, 0 warning or error lines"
    if rc == "0" and len(known) == len(w):
        return (f"XFAIL 5b {d} build ({cc}): rc 0, {len(w)} warning lines, all C5287 "
                f"(KvDiskKvType against DvKvType) in src/engine/batch_core.c (row 4-62)")
    other = [x for x in w if x not in known]
    return (f"FAIL 5b {d} build ({cc}): rc {rc}, {len(w)} warning or error lines, {len(other)} "
            f"outside row 4-62; first: {(other or w)[0][:150]}")


def ctest(raw, logs, d, run):
    rc = next((m.group(1) for ln in raw if (m := re.match(rf"ctest {d} {run} rc=(\d+)", ln))), None)
    log = lines(os.path.join(logs, f"ctest-{d}-{run}.log"))
    if rc is None or log is None:
        return [f"FAIL 5b {d} ctest {run}: no result (rc line or ctest-{d}-{run}.log missing)"]
    summ = next((x.strip() for x in log if "tests failed out of" in x), "no summary line")
    failed = [m.group(1) + " (" + m.group(2) + ")" for x in log
              if (m := re.match(r"\s*\d+ - (\S+) \((.+)\)\s*$", x))]
    why = [x.strip()[:150] for x in log if x.strip().startswith("FAIL:")]
    m, fl = re.search(r"out of (\d+)", summ), floor("windows-ctest")
    if m and (fl is None or int(m.group(1)) < fl):
        return [f"FAIL 5b {d} ctest {run}: {summ}: under the floor of {fl} (floors.txt)"]
    if rc == "0" and not failed and summ.startswith("100% tests passed"):
        return [f"PASS 5b {d} ctest {run}: {summ} (floor {fl})"]
    names = [f.split(" ")[0] for f in failed]
    if run == "run2" and names == ["test_server_procs"]:
        out = [f"XFAIL 5b {d} ctest {run} (row 1-100): {summ}; failed: {', '.join(failed)}"]
    else:
        out = [f"FAIL 5b {d} ctest {run}: rc {rc}, {summ}; failed: {', '.join(failed) or 'none listed'}"]
    return out + [f"INFO 5b {d} ctest {run}: {x}" for x in why[:4]]


def main(out, logs):
    raw = lines(out) or []
    res = [f"INFO 5b tools: {x.strip()[:110]}" for x in raw
           if re.search(r"Compiler Version|clang version|cmake version", x)]
    for d, cc in (("bmsvc", "MSVC"), ("bclang", "clang-cl")):
        res.append(build(raw, logs, d, cc))
    for run in ("run1", "run2"):
        for d in ("bmsvc", "bclang"):
            res += ctest(raw, logs, d, run)
    for d in ("bmsvc", "bclang"):
        ok = f"golden {d}: Paris" in raw
        res.append(f"{'PASS' if ok else 'FAIL'} 5b {d} golden Paris")
    n = sum(1 for x in raw if x.startswith("model in src\\models:"))
    res.append(f"{'PASS' if n == 2 else 'FAIL'} 5b models in the tests' directory before ctest: {n} of 2")
    if not any(x.startswith("DONE rc=0") for x in raw):
        res.append("FAIL 5b run5b.bat did not end with DONE rc=0")
    print("\n".join(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
