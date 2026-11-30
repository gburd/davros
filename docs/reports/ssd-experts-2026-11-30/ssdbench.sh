#!/bin/bash
# ssdbench.sh <model> <out> <label> <davros args...>: one measured davros run on floki.
#
# Empties the model file from the page cache first (posix_fadvise DONTNEED;
# cold start), then runs davros under a memory cgroup when MEMMAX is set (a
# systemd user scope with MemoryMax, no swap), pinned to the P-cores, and
# records the run's own block reads. Appends one line to <out>:
# label, decode tok/s, wall seconds, MiB read from the disk, peak RSS.
set -euo pipefail
MODEL=$1 OUT=$2 LABEL=$3
shift 3
D=/scratch/davros/w7-ssd
BIN=${BIN:-/scratch/davros/wt/w7-ssd/davros}
CPUS=${CPUS:-0-11}
THREADS=${THREADS:-12}
PROMPT=${PROMPT:-"Write a short story about a lighthouse keeper who finds a message in a bottle."}
NTOK=${NTOK:-64}
LOG=$D/runs/$LABEL.log
mkdir -p "$D/runs"
[ -n "${NODROP:-}" ] || python3 "$D/dropcache.py" "$MODEL"
# Before each run: 20 s for the previous run's write-back and decrypt work
# to drain, then a 3 s sample of the CPU everything else takes (before
# the run starts: a quiet floki idles at 20-40%, its desktop
# and tailscale), and the CPU pressure.
sleep "${QUIET_S:-20}"
others() {   # busy CPUs (user + nice + system, not I/O wait) over 3 s, in % of one CPU
    local a b
    a=$(awk '/^cpu / { print $2 + $3 + $4 }' /proc/stat)
    sleep 3
    b=$(awk '/^cpu / { print $2 + $3 + $4 }' /proc/stat)
    echo "$a $b" | awk -v hz="$(getconf CLK_TCK)" '{ printf "%.0f", ($2 - $1) / hz / 3 * 100 }'
}
other=$(others)
psi=$(awk '/^some/ { sub("avg10=", "", $2); print $2 }' /proc/pressure/cpu)
load=$(cut -d' ' -f1 /proc/loadavg)
t0=$(date +%s.%N)
SCOPE=()
if [ -n "${MEMMAX:-}" ]; then
    SCOPE=(systemd-run --user --scope -q -p "MemoryMax=$MEMMAX" -p MemorySwapMax=0)
fi
set +e
HOME=$D/home "${SCOPE[@]}" /run/current-system/sw/bin/time -f "maxrss_kb %M inblock %I" \
    timeout "${RUN_TIMEOUT:-300}" taskset -c "$CPUS" "$BIN" --model "$MODEL" --prompt "$PROMPT" --max-tokens "$NTOK" \
    --temperature 0 --threads "$THREADS" --no-update-check "$@" > "$LOG" 2>&1 < /dev/null
rc=$?
set -e
t1=$(date +%s.%N)
tps=$(grep -o '\[gen\] [0-9.]*' "$LOG" | awk '{ print $2 }' | tail -1)
rss=$(grep -o 'maxrss_kb [0-9]*' "$LOG" | awk '{ printf "%.0f", $2 / 1024 }')
# The process's own block reads (getrusage ru_inblock, 512-byte units;
# direct reads count too), not the host's: other processes read the disk.
mib=$(grep -o 'inblock [0-9]*' "$LOG" | awk '{ printf "%.0f", $2 * 512 / 1048576 }')
wall=$(echo "$t0 $t1" | awk '{ printf "%.1f", $2 - $1 }')
calib=$(grep -c "Calibration\] First run" "$LOG" || true)
hit=$(grep -o '[0-9.]*% hits' "$LOG" | tail -1 || true)
printf '%s\tothers%%=%s\tpsi10=%s\tload=%s\trc=%s\ttok/s=%s\twall=%s\tdisk_MiB=%s\trss_MiB=%s\thits=%s\tcalib=%s\n' \
    "$LABEL" "$other" "$psi" "$load" "$rc" "${tps:-NA}" "$wall" "$mib" "${rss:-NA}" "${hit:-NA}" "$calib" |
    tee -a "$OUT"
