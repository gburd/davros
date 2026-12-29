#!/bin/bash
# greedy.sh <davros tree> <model list> <out dir>: the greedy-text check of release-candidate
# gate 7. For each model of the list, six servers in turn answer greedy.py's three chat prompts
# greedily (48 tokens, thinking off): davros on the CPU, on CUDA and on Vulkan, and llama.cpp's
# llama-server the same three ways. A line an engine and device goes to <out dir>/greedy.out:
# EQUAL, or PARTS with the facts a ruling needs (the first token that differs from the same
# engine's CPU reply, both sides' two best tokens there and the gap), FAIL or SKIP. There is no
# verdict here: llama.cpp's lines say how often a rival's device parts from its own CPU on the
# same prompts, files and card. It ends with a count line and GREEDY-END.
#
# What keeps two runs comparable:
#   - every request has the prompt cache off (and the davros servers run --prompt-cache off):
#     with it on, the second and third prompts reuse the first's template prefix, and a reply
#     then depends on what was asked before it. greedy.py fails a reply that reused any token.
#   - every server's clock starts at noon UTC of GREEDY_DATE (libfaketime, preloaded): a chat
#     template that writes the date (GPT-OSS's does) renders another prompt on another day.
#     greedy.py fails a reply whose "created" is not on that day.
#
# The model list: a line a model, "<name> <file under GREEDY_MODELS> [davros device flags]
# [| llama-server device flags]"; '#' starts a comment. A file that is not there gives SKIP.
# Environment:
#   GREEDY_MODELS   the directory of the GGUF files (default <davros tree>/models)
#   GREEDY_DATE     the day the servers see (default 2026-12-25)
#   LLAMA_SERVER    llama.cpp's llama-server built for the same devices; unset: its lines SKIP
#   FAKETIME_LIB    libfaketime.so.1 (default: the first under /usr/lib or /usr/local/lib)
#   GREEDY_PORT     default 8982; GREEDY_THREADS default nproc; PYTHON default python3
#   GREEDY_KL       optional: "<name><tab><device><tab><text>" lines, the text added to a
#                   davros PARTS line (the KL on record for that family and device)
#   VK_ICD_FILENAMES and CUDA_VISIBLE_DEVICES, as the caller set them, choose the devices.
set -u
T=$(cd "${1:?davros tree}" && pwd) || exit 2
LIST=${2:?model list}; L=${3:?out dir}
mkdir -p "$L" || exit 2
O=$L/greedy.out; : > "$O"
D=$(cd "$(dirname "$0")" && pwd)
MD=${GREEDY_MODELS:-$T/models}; DATE=${GREEDY_DATE:-2026-12-25}
PORT=${GREEDY_PORT:-8982}; TH=${GREEDY_THREADS:-$(nproc)}; PY=${PYTHON:-python3}
FTL=${FAKETIME_LIB:-$(find /usr/lib /usr/local/lib -name 'libfaketime.so.1' 2> /dev/null | head -1)}
URL=http://127.0.0.1:$PORT
say() { echo "$*" >> "$O"; }
end() { say GREEDY-END; exit "$1"; }
[ -x "$T/davros" ] || { say "FAIL greedy: no $T/davros"; end 2; }
[ -f "$FTL" ] || { say "FAIL greedy: no libfaketime.so.1 (FAKETIME_LIB)"; end 2; }
export DAVROS_BACKEND_PATH=$T/build
sp=
# serve <log> <command...>: the server with its clock set; 0 once /health answers 200.
serve() {
  local lg=$1; shift
  if curl -s -o /dev/null --max-time 5 "$URL/health"; then
    say "FAIL greedy: port $PORT already answers"; end 2
  fi
  env TZ=UTC LD_PRELOAD="$FTL" FAKETIME="@$DATE 12:00:00" DONT_FAKE_MONOTONIC=1 "$@" \
      > "$lg" 2>&1 < /dev/null &
  sp=$!
  for _ in $(seq 1 1200); do
    [ "$(curl -s -o /dev/null --max-time 5 -w '%{http_code}' "$URL/health")" = 200 ] && return 0
    kill -0 "$sp" 2> /dev/null || return 1
    sleep 1
  done
  return 1
}
# stop: end the server and wait until its port and (a GPU host) its device memory are free.
stop() {
  local u
  [ -n "$sp" ] && { kill "$sp" 2> /dev/null; wait "$sp" 2> /dev/null; }
  sp=
  for _ in $(seq 1 30); do
    curl -s -o /dev/null --max-time 2 "$URL/health" || break
    sleep 1
  done
  command -v nvidia-smi > /dev/null 2>&1 || return 0
  for _ in $(seq 1 18); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "${u:-99999}" -lt 600 ] && return 0
    sleep 5
  done
  say "FAIL greedy: the GPU still holds memory after a server stopped"
}
trap 'stop; exit 1' INT TERM
# arm <name> <engine> <dev> <command...>: one server, the three prompts, the json. 0 when asked.
arm() {
  local name=$1 a=$2-$3; shift 3
  if ! serve "$L/$name-$a.log" "$@"; then
    stop; say "FAIL greedy $name $a: the server did not start (log $L/$name-$a.log)"; return 1
  fi
  $PY "$D/greedy.py" ask "$URL" "$L/$name-$a.json" "$DATE" > "$L/$name-$a.txt" 2>&1; local rc=$?
  stop
  [ $rc = 0 ] && return 0
  say "FAIL greedy $name $a: $(tail -n 1 "$L/$name-$a.txt" | cut -c1-160) (log $L/$name-$a.txt)"
  return 1
}
declare -A parts total
# judge <name> <engine> <dev>: the line for a device arm against the same engine's CPU arm.
judge() {
  local name=$1 e=$2 dev=$3 r rc kl=
  r=$($PY "$D/greedy.py" cmp "$L/$name-$e-cpu.json" "$L/$name-$e-$dev.json" 2>&1); rc=$?
  r=$(printf '%s\n' "$r" | tail -n 1)
  [ $rc -gt 1 ] && { say "FAIL greedy $name $e $dev: $r"; return; }
  local same=${r#equal }; same=${same%%/*}
  parts[$e-$dev]=$(( ${parts[$e-$dev]:-0} + 3 - same ))
  total[$e-$dev]=$(( ${total[$e-$dev]:-0} + 3 ))
  [ $rc = 0 ] && { say "EQUAL greedy $name $e $dev: $r"; return; }
  [ "$e" = davros ] && [ -n "${GREEDY_KL:-}" ] &&
    kl="; KL on record: $(awk -F'\t' -v n="$name" -v d="$dev" '$1 == n && $2 == d { print $3 }' \
        "$GREEDY_KL")"
  say "PARTS greedy $name $e $dev: $r$kl"
}
say "INFO greedy: servers at $DATE 12:00 UTC, prompt cache off, $TH threads," \
    "$("$T/davros" --version 2>&1 | head -1 | cut -c1-60)"
while read -r name file flags; do
  case $name in '' | '#'*) continue ;; esac
  m=$MD/$file
  [ -f "$m" ] || { say "SKIP greedy $name: no $m"; continue; }
  dfl=${flags%%|*}; lfl=; case $flags in *'|'*) lfl=${flags#*|} ;; esac
  dv=(./davros --model "$m" --port "$PORT" --server --web-ui off --no-update-check --ctx-size 2048
      --threads "$TH" --prompt-cache off)
  cd "$T" || end 2
  if arm "$name" davros cpu "${dv[@]}" --device cpu; then
    for dev in cuda vulkan; do
      # shellcheck disable=SC2086  # dfl is a flag list
      arm "$name" davros $dev "${dv[@]}" --device $dev $dfl && judge "$name" davros $dev
    done
  fi
  if [ -z "${LLAMA_SERVER:-}" ]; then
    say "SKIP greedy $name llama.cpp: LLAMA_SERVER is not set"; continue
  fi
  ll=("$LLAMA_SERVER" -m "$m" --port "$PORT" --jinja -c 2048 -t "$TH")
  if CUDA_VISIBLE_DEVICES='' arm "$name" llama.cpp cpu "${ll[@]}" -ngl 0 -dev none; then
    [ -s "$L/$name-davros-cpu.json" ] &&
      say "INFO greedy $name: prompt tokens, davros and llama.cpp: $($PY "$D/greedy.py" tokens \
          "$L/$name-davros-cpu.json" "$L/$name-llama.cpp-cpu.json")"
    for dev in cuda vulkan; do
      ld=CUDA0; [ $dev = vulkan ] && ld=Vulkan0
      # shellcheck disable=SC2086  # lfl is a flag list
      arm "$name" llama.cpp $dev "${ll[@]}" -ngl 99 -dev $ld $lfl && judge "$name" llama.cpp $dev
    done
  fi
done < "$LIST"
c=
for k in davros-cuda davros-vulkan llama.cpp-cuda llama.cpp-vulkan; do
  c="$c ${k/-/ } ${parts[$k]:-0} of ${total[$k]:-0};"
done
say "INFO greedy: replies that part from the same engine's CPU reply:${c%;}"
end 0
