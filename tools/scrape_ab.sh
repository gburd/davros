#!/bin/bash
# scrape_ab.sh BASE_BIN NEW_BIN [ROUNDS=3] [N=200]: /metrics scrape cost on an
# idle server (models/smollm2-q8_0.gguf, --parallel 16 --threads 8),
# alternating base and new servers, pinned with taskset.
set -u
BASE=$1 NEW=$2 R=${3:-3} N=${4:-200}
M=models/smollm2-q8_0.gguf
run() {
    local bin=$1 port=$2
    taskset -c 16-23 $bin --model $M --server --port $port --parallel 16 --threads 8 --metrics \
        --no-update-check > /tmp/scrape-$port.log 2>&1 &
    local pid=$!
    for _ in $(seq 100); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; sleep 0.2; done
    taskset -c 24-25 python3 tools/scrape_time.py $port $N
    kill $pid; wait $pid 2>/dev/null
}
for r in $(seq $R); do
    echo -n "base r$r "; run $BASE 18931
    echo -n "new  r$r "; run $NEW 18932
done
