#!/bin/bash
# serve_ab.sh BASE_BIN NEW_BIN LOAD2_PY [ROUNDS=3] [CONC=16] [REQS=64] [OUT=64] [WORDS=32]
# c16 serving tok/s, base and new servers interleaved (models/smollm2-q8_0.gguf,
# --parallel 16 --threads 8; server on cores 0-7, load generator on 24-27).
set -u
BASE=$1 NEW=$2 LOAD=$3 R=${4:-3} C=${5:-16} N=${6:-64} O=${7:-64} W=${8:-32}
M=models/smollm2-q8_0.gguf
run() {
    local bin=$1 port=$2
    taskset -c 0-7 $bin --model $M --server --port $port --parallel 16 --threads 8 --metrics \
        --no-update-check > /tmp/serve-$port.log 2>&1 &
    local pid=$!
    for _ in $(seq 150); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; sleep 0.2; done
    taskset -c 24-27 python3 $LOAD $port $C $N $O $W
    kill $pid; wait $pid 2>/dev/null
}
for r in $(seq $R); do
    echo -n "base r$r "; run $BASE 18951
    echo -n "new  r$r "; run $NEW 18952
done
