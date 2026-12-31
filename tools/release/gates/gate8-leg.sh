#!/bin/bash
# gate8-leg.sh [run] (started by gate.sh on gate 7's GPU host; RD is this script's directory,
# gate-env.sh in it names the host's toolchain: gate-env.example.sh): release-candidate gate 8,
# the agent benchmark (row 1-22) once, davros against llama.cpp v1.1.1 on the GPU
# with identical config: tools/bench_serve.py --prompt-set agent (tools/agent_sessions.py's
# sessions: a shared system prompt and four tools, a 10k-14k token history, returning turns
# that each want one tool call). It proves the harness end to end and gives first numbers; one
# round a level is not a measurement (no A/A, no repeats).
# The config table is written before the run. PASS: both servers answer every turn and the
# summary has a row for each server and level.
# Environment: GATE_COMMIT, the commit under test (gate.sh sets it). gate-env.sh's LLAMA_BUILD names
# llama.cpp's build: a binary built from a tarball answers "commit unknown".
# Result lines in gate8.out, the run in logs/agent/ (results.json, summary.md, meta.json, the
# servers' logs); ends GATE8-LEG-END.
set -u
RD=$(cd "$(dirname "$0")" && pwd)
O=$RD/gate8.out; L=$RD/logs; mkdir -p "$L"
. "$RD/rlib.sh"
. "$RD/gate-env.sh"
M=$GATE8_MODEL; LL=$LLAMA_SERVER
THR=16 PAR=4 CTX=16384 LEVELS=1,4 SESS=4 TURNS=3 PREFIX=10000:14000 OUTLEN=256 MBT=512
if [ "${1:-all}" = all ]; then
  : > "$O"
  cd "$RD" && find V -depth -delete 2> /dev/null
  tar xf V.tar && tar xf Vx.tar || { say "FAIL untar"; say GATE8-LEG-END; exit 1; }
  [ -f "$M" ] || { say "FAIL no model $M"; say GATE8-LEG-END; exit 1; }
  [ -x "$LL" ] || { say "FAIL no llama-server at $LL"; say GATE8-LEG-END; exit 1; }
  [ -d "$GATE8_VLLM" ] || { say "FAIL no vLLM benchmark library at $GATE8_VLLM"; say GATE8-LEG-END; exit 1; }
  ( cd V && pin "$J" timeout 1500 make release "${CU[@]}" -j"$J" \
      > "$L/build.log" 2>&1 )
  w=$(grep -cE '^[^ :]+:[0-9]+:[0-9]+: warning:' "$L/build.log")
  if [ -x V/davros ] && [ -f V/build/davros-cuda.so ] && [ "$w" = 0 ]; then
    say "PASS release CUDA=1 (gcc): 0 warnings"
  else
    say "FAIL release CUDA=1: $w warnings or no binary (log $L/build.log)"; say GATE8-LEG-END; exit 1
  fi
  say "INFO config, the same for both servers (written before the run):"
  say "INFO | setting | davros | llama-server |"
  lv=$($LL --version 2>&1 | grep -m1 version | cut -c1-60)
  say "INFO | build | commit ${GATE_COMMIT:-not given (GATE_COMMIT)}, make release CUDA=1 $ARCH" \
      "| ${LLAMA_BUILD:-not named (LLAMA_BUILD in gate-env.sh)}; $lv |"
  say "INFO | weights | $(basename "$M") ($(( $(stat -Lc %s "$M") / 1000000 )) MB), one file for both | same file |"
  say "INFO | device | --device cuda --placement single (every layer on the card) | -ngl 99 -dev CUDA0 |"
  say "INFO | threads, pinning | --threads $THR, 16 CPUs (gate-env.sh's pin) | -t $THR, the same CPUs |"
  say "INFO | slots, context | --parallel $PAR --ctx-size $CTX | -np $PAR -c $((CTX * PAR)) ($CTX a slot) |"
  say "INFO | batch | --max-batched-tokens $MBT | -b $MBT -ub $MBT |"
  say "INFO | prefix caching | on (default) | on (default slot reuse, --cache-ram default) |"
  say "INFO | speculation, graphs | --spec off | none |"
  say "INFO | client | agent_turn(): streamed, temperature 0, seed 7, max_tokens $OUTLEN, enable_thinking false, levels $LEVELS | same |"
  say "INFO | sessions | $SESS sessions x $TURNS returning turns, first requests $PREFIX tokens, 1 round | same |"
  timing "the agent benchmark"
  t0=$(date +%s)
  pin 20 timeout 3600 bash "$RD/gate8-leg.sh" run > "$L/part-run.log" 2>&1 ||
    say "FAIL the bench run ended $? (log $L/part-run.log)"
  S=$L/agent/summary.md
  if [ -f "$S" ]; then
    grep -E '^\| (server|davros|llama)' "$S" | sed 's/^/INFO /' | cut -c1-330 >> "$O"
    $PY - "$L/agent/results.json" "$LEVELS" >> "$O" <<'PY'
import json, sys
res = json.load(open(sys.argv[1]))["results"]
want = [int(x) for x in sys.argv[2].split(",")]
for srv in ("davros-cuda", "llama"):
    rs = [r for r in res if r["server"] == srv]
    got = sorted({r["concurrency"] for r in rs})
    ok, sent = sum(r["completed"] for r in rs), sum(r["requests"] for r in rs)
    calls = sum(r["verdicts"].get("ok", 0) for r in rs)
    good = got == want and sent > 0 and ok == sent
    print("%s agent bench %s: %d/%d turns answered at levels %s, %d tool calls as expected" %
          ("PASS" if good else "FAIL", srv, ok, sent, got, calls))
PY
  else
    say "FAIL agent bench: no summary.md (log $L/part-run.log, $L/agent/)"
  fi
  say "INFO agent bench $(( $(date +%s) - t0 )) s"
  say GATE8-LEG-END
else
  # Under pin: the servers on its first 16 CPUs, the client on the other 4.
  cd "$RD/V" || exit 1
  mine=$(taskset -pc $$ | sed 's/.*: //')
  srv=$($PY -c "import sys
c = []
for p in sys.argv[1].split(','):
    a, _, b = p.partition('-'); c += range(int(a), int(b or a) + 1)
print(','.join(map(str, c[:16])))" "$mine")
  echo "cpus $mine, servers on $srv, load $(cut -d' ' -f1-3 /proc/loadavg)"
  DAVROS_BACKEND_PATH=$PWD/build $PY tools/bench_serve.py --vllm "$GATE8_VLLM" --model "$M" \
    --out "$L/agent" --server "davros-cuda:$PWD/davros" --server "llama:$LL" --cpus "$srv" \
    --threads $THR --parallel $PAR --ctx $CTX --concurrency $LEVELS --rounds 1 --seed 7 --gpu \
    --output-len $OUTLEN --prompt-set agent --agent-sessions $SESS --agent-turns $TURNS \
    --agent-prefix $PREFIX \
    --davros-args "--placement single --max-batched-tokens $MBT --spec off" \
    --llama-args "-dev CUDA0 -b $MBT -ub $MBT" \
    --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
  echo "bench_serve rc=$?"
fi
