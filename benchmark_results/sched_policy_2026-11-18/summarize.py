#!/usr/bin/env python3
"""Summarise benchmark_results/sched_policy_2026-11-18: off/on per round and the paired
differences, for the libxtc micro cells and the CPU and GPU bench_serve runs.

usage: summarize.py RESULTS_DIR   (the run.sh output directory, $R)
"""
import glob
import json
import os
import statistics as st
import sys


def micro(d):
    """{cell: {variant: {round: ns_per_op or hops_per_s}}} from micro-*.csv and hop-*.txt."""
    out = {}
    for f in glob.glob(os.path.join(d, "micro-*-r*.csv")):
        v, r = os.path.basename(f)[:-4].split("-")[1:]
        for line in open(f):
            if line[0] in "#n":
                continue
            name, ns, _ = line.strip().split(",")
            out.setdefault(name, {}).setdefault(v, {})[r] = float(ns)
    for f in glob.glob(os.path.join(d, "hop-*-r*.txt")):
        v, r = os.path.basename(f)[:-4].split("-")[1:]
        for line in open(f):
            kv = dict(x.split("=") for x in line.split())
            name = "hop_%sx64_%s/s" % (kv["loops"], "same" if kv["same"] == "1" else "cross")
            out.setdefault(name, {}).setdefault(v, {})[r] = float(kv["hops_per_s"])
    return out


def serve(d, pattern):
    """{(variant, round, conc): result} from the bench_serve results.json files; each result
    gains "foreign" (see foreign())."""
    out = {}
    for f in glob.glob(os.path.join(d, pattern, "results.json")):
        run = os.path.dirname(f)
        name = os.path.basename(run).split("-")
        v, r = name[1], name[2]
        for x in json.load(open(f))["results"]:
            x["foreign"] = foreign(run, x)
            out[(v, r, x["concurrency"])] = x
    return out


def busy_cores(stat0, stat1, cpus):
    """CPU cores busy on the CPUs in `cpus` between two /proc/stat snapshots (USER_HZ 100),
    and the seconds between them; None when a snapshot is missing."""
    try:
        a, b = open(stat0).read().split("\n"), open(stat1).read().split("\n")
    except OSError:
        return None
    busy = total = 0
    for x, y in zip(a, b):
        if not x:
            continue
        fx, fy = x.split(), y.split()
        if int(fx[0][3:]) not in cpus:
            continue
        dx = [int(v1) - int(v0) for v0, v1 in zip(fx[1:], fy[1:])]
        total += sum(dx)
        busy += sum(dx) - dx[3] - dx[4]
    return busy / 100.0


def foreign(prefix, res):
    """Cores other processes kept busy on the server's CPUs (0-11) during the run: all busy
    time there minus the server's own (bench_serve's cpu_cores_used), over the run's wall
    time. NaN without snapshots (rounds before they were added)."""
    b = busy_cores(prefix + ".stat0", prefix + ".stat1", range(12))
    if b is None:
        return float("nan")
    return b / res["wall_s"] - res.get("util", {}).get("cpu_cores_used", 0)


def paired(off, on):
    """Rounds present in both, on/off - 1 per round (%), and the on > off count."""
    rs = sorted(set(off) & set(on), key=lambda s: int(s[1:]))
    diffs = [100 * (on[r] / off[r] - 1) for r in rs]
    return rs, diffs


def show_micro(d):
    m = micro(d)
    print("## libxtc micro (ns/op; hop rows hops/s), median of rounds, paired on/off per round")
    print("| cell | off median | on median | on/off per round (%) | rounds on slower |")
    print("|---|---|---|---|---|")
    for name in sorted(m):
        off, on = m[name].get("off", {}), m[name].get("on", {})
        rs, diffs = paired(off, on)
        if not rs:
            continue
        hops = name.startswith("hop")
        slower = sum(1 for x in diffs if (x < 0 if hops else x > 0))
        print("| %s | %.4g | %.4g | %s | %d/%d |" % (
            name, st.median(off.values()), st.median(on.values()),
            " ".join("%+.1f" % x for x in diffs), slower, len(rs)))


def show_serve(d, pattern, title):
    s = serve(d, pattern)
    concs = sorted({k[2] for k in s})
    print("\n## %s" % title)
    for c in concs:
        rows = {(v, r): x for (v, r, cc), x in s.items() if cc == c}
        rounds = sorted({r for (_, r) in rows}, key=lambda t: int(t[1:]))
        print("\nconcurrency %d" % c)
        print("| round | off tok/s | on tok/s | on/off | off TPOT p50 | on TPOT p50 "
              "| off TTFT p50 / p99 | on TTFT p50 / p99 | off idle-w/work | on idle-w/work "
              "| foreign cores off / on |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rounds:
            a, b = rows.get(("off", r)), rows.get(("on", r))
            if not a or not b:
                continue
            iw = [x.get("util", {}).get("davros_idle_with_work_frac", float("nan")) for x in (a, b)]
            print("| %s | %.1f | %.1f | %+.1f%% | %.1f | %.1f | %.0f / %.0f | %.0f / %.0f | %.4f | %.4f "
                  "| %.2f / %.2f |" % (
                r, a["output_tok_s"], b["output_tok_s"], 100 * (b["output_tok_s"] / a["output_tok_s"] - 1),
                a["tpot_ms"]["median"], b["tpot_ms"]["median"], a["ttft_ms"]["median"], a["ttft_ms"]["p99"],
                b["ttft_ms"]["median"], b["ttft_ms"]["p99"], iw[0], iw[1], a["foreign"], b["foreign"]))
        for v in ("off", "on"):
            t = [x["output_tok_s"] for (vv, _), x in rows.items() if vv == v]
            p = [x["tpot_ms"]["median"] for (vv, _), x in rows.items() if vv == v]
            if len(t) > 1:
                print("%s: tok/s mean %.1f sd %.1f (n %d); TPOT p50 mean %.1f sd %.1f" % (
                    v, st.mean(t), st.stdev(t), len(t), st.mean(p), st.stdev(p)))


if __name__ == "__main__":
    d = sys.argv[1]
    show_micro(d)
    show_serve(d, "cpu-*-r*-c*", "CPU server, SmolLM2-1.7B Q8_0")
    show_serve(d, "gpu-*-r*", "GPU server (RTX 3070 Ti, vulkan:1), SmolLM2-1.7B Q8_0")
