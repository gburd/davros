#!/bin/bash
# The cost of libxtc's --enable-sched-policy for davros (report 18, libxtc reply 18.4).
# Run on floki from a davros checkout, under the host's benchmark lock, one part per lock hold:
#
#   run.sh build              davros twice (make release VULKAN=1, XTC_SCHED_POLICY=0/1) and
#                             libxtc's bench_micro/bench_hop twice, into $R/{off,on,xtc-off,xtc-on}
#   run.sh micro ROUND        libxtc bench_micro (pinned to CPU 2) and bench_hop (CPUs 0-11), off/on
#   run.sh cpu ROUND          CPU server, SmolLM2-1.7B Q8_0, 6 threads on CPUs 0-11, bench_serve
#                             c1 (8 requests) and c16 (16 requests), 256 in / 64 out, off/on
#   run.sh gpu ROUND          GPU server on the RTX (--device vulkan:1), same model, 4 threads,
#                             c16, 64 requests, 512 in / 128 out, off/on
#
# Each part runs off then on in odd rounds and on then off in even ones. Before every run it
# waits for load < 4 and records the load and how busy CPUs 0-11 (the server's) and 12-19
# (the client's) were over 2 s, and it keeps /proc/stat from before and after the run
# (*.stat0, *.stat1; from CPU round 4 on). The GPU part first waits for the RTX to be idle.
# Results go to $R (outside the checkout: ec2run.sh's rsync --delete would remove them there).
set -u
R=${R:-/scratch/davros/x22-batch/res}
PY=/scratch/davros/venv/bin/python
VLLM=/scratch/davros/refs/vllm-lib
MODEL=models/smollm2-1.7b-q8_0.gguf
mkdir -p "$R"

# busy% of CPU lists 0-11 and 12-19 over 2 s, from /proc/stat
cpubusy() {
    local a b
    a=$(grep -E '^cpu[0-9]+ ' /proc/stat); sleep 2; b=$(grep -E '^cpu[0-9]+ ' /proc/stat)
    paste <(echo "$a") <(echo "$b") | awk '{
        n = substr($1, 4); t0 = 0; t1 = 0
        for (i = 2; i <= 11; i++) t0 += $i
        for (i = 13; i <= 22; i++) t1 += $i
        idle = ($16 + $17) - ($5 + $6); tot = t1 - t0
        g = (n < 12) ? 0 : 1; T[g] += tot; I[g] += idle }
        END { printf "busy0-11=%.0f%% busy12-19=%.0f%%",
                     100 * (1 - I[0] / T[0]), 100 * (1 - I[1] / T[1]) }'
}
# Waits up to 5 min for the 1-minute load to drop below 4, then prints the host's state.
state() {
    local _
    for _ in $(seq 150); do
        awk '{exit !($1 < 4)}' /proc/loadavg && break
        sleep 2
    done
    echo "load $(cut -d' ' -f1-3 /proc/loadavg) $(cpubusy)"
}
# /proc/stat's per-CPU lines, before and after a run: how busy each CPU was meanwhile.
snap() { grep -E '^cpu[0-9]+ ' /proc/stat > "$1"; }
# Waits up to 3 min for the RTX to be idle (< 70 C, 0% busy, no compute process).
gpuidle() {
    local _ t u n
    for _ in $(seq 180); do
        IFS=', ' read -r t u < <(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu \
            --format=csv,noheader,nounits)
        n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
        [ "$t" -lt 70 ] && [ "$u" -eq 0 ] && [ "$n" -eq 0 ] && return
        sleep 1
    done
}
order() { if [ $(($1 % 2)) -eq 1 ]; then echo off on; else echo on off; fi; }

case ${1:?usage: run.sh build|micro|cpu|gpu [ROUND]} in
build)
    for v in off on; do
        p=0; [ $v = on ] && p=1
        make release VULKAN=1 CC=gcc -j8 XTC_SCHED_POLICY=$p > "$R/build-$v.log" 2>&1 || exit 1
        mkdir -p "$R/$v" && cp davros build/davros-vulkan.so "$R/$v/"
        d=$R/xtc-$v; mkdir -p "$d"
        f=; [ $v = on ] && f=--enable-sched-policy
        (cd "$d" && CC=gcc CFLAGS="-O3 -march=native" "$OLDPWD/third_party/libxtc/dist/configure" \
            --with-tls=none --with-accel=auto --with-io-backend=epoll $f > configure.log 2>&1 &&
            make -j8 libxtc.a bench_micro bench_hop > make.log 2>&1) || exit 1
    done ;;
micro)
    n=${2:?round}
    for v in $(order "$n"); do
        echo "micro r$n $v | $(state)"
        taskset -c 2 "$R/xtc-$v/bench_micro" 1 > "$R/micro-$v-r$n.csv"
        for cfg in "2 64 20000 1" "2 64 20000 0" "16 64 5000 0"; do
            # shellcheck disable=SC2086 # cfg is the argument list
            taskset -c 0-11 "$R/xtc-$v/bench_hop" $cfg
        done > "$R/hop-$v-r$n.txt"
    done ;;
cpu)
    n=${2:?round}
    for v in $(order "$n"); do
        echo "cpu r$n $v | $(state)"
        o=$R/cpu-$v-r$n
        for lv in "1 8" "16 16"; do
            # shellcheck disable=SC2086 # lv is "concurrency requests"
            set -- $lv
            snap "$o-c$1.stat0"
            timeout 900 taskset -c 12-19 $PY tools/bench_serve.py --vllm $VLLM --model $MODEL \
                --out "$o-c$1" --cpus 0-11 --threads 6 --parallel 16 --ctx 2048 --concurrency "$1" \
                --requests "$2" --input-len 256 --output-len 64 --rounds 1 --seed $((n * 7)) \
                --server "davros:$R/$v/davros" > "$o-c$1.out" 2>&1
            snap "$o-c$1.stat1"
            grep -E '^\| davros' "$o-c$1/summary.md" || tail -3 "$o-c$1.out"
        done
    done ;;
gpu)
    n=${2:?round}
    for v in $(order "$n"); do
        gpuidle
        g=$(nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,clocks.sm --format=csv,noheader)
        echo "gpu r$n $v | $(state) | gpu $g"
        o=$R/gpu-$v-r$n
        snap "$o.stat0"
        timeout 900 taskset -c 12-19 $PY tools/bench_serve.py --vllm $VLLM --model $MODEL \
            --out "$o" --gpu --cpus 0-11 --threads 4 --parallel 16 --ctx 2048 --concurrency 16 \
            --requests 64 --input-len 512 --output-len 128 --rounds 1 --seed $((n * 7)) \
            --server "davros:$R/$v/davros" --davros-args "--device vulkan:1" > "$o.out" 2>&1
        snap "$o.stat1"
        grep -E '^\| davros' "$o/summary.md" || tail -3 "$o.out"
    done ;;
*) echo "unknown part $1" >&2; exit 2 ;;
esac
