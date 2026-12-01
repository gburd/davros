#!/usr/bin/env bash
# tools/convert_laya.sh: a laya decision checkpoint (convaiinnovations/laya typed-decisions, or a
# fine-tune saved by laya.train) to the GGUF files davros serves on /v1/systemone.
#
#   tools/convert_laya.sh <checkpoint dir> <out prefix>
#
# <checkpoint dir> holds laya's layout: model.safetensors, rl_agent_config.json, encoder/config.json
# and tokenizer/. Writes <out prefix>-f32.gguf, -f16.gguf, -q8_0.gguf and <out prefix>.SHA256SUMS,
# all mode 0600, since a fine-tune's weights may be private. Each file is written under a
# temporary name and renamed into place once its step succeeds, so a failed or interrupted run
# leaves no partial file under a final name, and a rerun over earlier outputs leaves them 0600
# too. Needs llama.cpp's
# convert_hf_to_gguf.py (LLAMA_CPP, default ../llama.cpp) with its Python requirements
# (requirements/requirements-convert_hf_to_gguf.txt) in PYTHON (default python3); the Q8_0 file
# is written by davros --quantize (DAVROS, default ./davros) from the F32 one, with the same bytes
# as llama-quantize. llama.cpp 7d7f028 (2026-11) converts laya checkpoints unchanged: its
# ModernBertDecisionModel writes the encoder, the decision head, the systemone template and the
# fitted temperatures.
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 <checkpoint dir> <out prefix>" >&2; exit 2; }
CKPT=$1
OUT=$2
LLAMA_CPP=${LLAMA_CPP:-../llama.cpp}
PYTHON=${PYTHON:-python3}
DAVROS=${DAVROS:-./davros}

# Refuse anything that is not laya's layout before running a converter on it.
for f in model.safetensors rl_agent_config.json encoder/config.json tokenizer/tokenizer.json \
         tokenizer/tokenizer_config.json; do
    [ -f "$CKPT/$f" ] || { echo "$0: $CKPT/$f is missing: not a laya checkpoint" >&2; exit 1; }
done
[ -f "$LLAMA_CPP/convert_hf_to_gguf.py" ] || {
    echo "$0: no convert_hf_to_gguf.py in $LLAMA_CPP (set LLAMA_CPP to a llama.cpp checkout)" >&2
    exit 1
}

umask 077
# The temporary names of this run, removed on any exit; a finished file has left the list.
TMPS=()
trap 'rm -f "${TMPS[@]+"${TMPS[@]}"}"' EXIT

# publish <tmp> <final>: mode 0600, then into place (a rename within one directory).
publish() {
    chmod 600 "$1"
    mv -f "$1" "$2"
}

for t in f32 f16; do
    TMPS+=("$OUT-$t.gguf.tmp")
    "$PYTHON" "$LLAMA_CPP/convert_hf_to_gguf.py" "$CKPT" --outtype "$t" --outfile "$OUT-$t.gguf.tmp"
    publish "$OUT-$t.gguf.tmp" "$OUT-$t.gguf"
done
TMPS+=("$OUT-q8_0.gguf.tmp")
"$DAVROS" --quantize "$OUT-f32.gguf" "$OUT-q8_0.gguf.tmp" --type Q8_0
publish "$OUT-q8_0.gguf.tmp" "$OUT-q8_0.gguf"
dir=$(dirname "$OUT")
base=$(basename "$OUT")
TMPS+=("$OUT.SHA256SUMS.tmp")
(cd "$dir" && sha256sum "$base-f32.gguf" "$base-f16.gguf" "$base-q8_0.gguf") > "$OUT.SHA256SUMS.tmp"
publish "$OUT.SHA256SUMS.tmp" "$OUT.SHA256SUMS"
cat "$OUT.SHA256SUMS"
