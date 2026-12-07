#!/usr/bin/env bash
# tests/e2e_warm.sh: sourced by the e2e scripts after they set BIN (row 1-14).
#
# The first davros run on a host, or with a fresh HOME, calibrates before it
# loads the model: 50-70 s on a c7i.4xlarge, more on a loaded host. The
# scripts' readiness waits (60-240 s) and first-token waits would count it.
# e2e_warm runs one untimed one-token generation (the script's MODEL, or the
# scripts' default small model), so the calibration and its cache are done
# before any timed wait; with the cache in place it costs about a second.
# The calibration runs before the model loads, so any model the script uses
# serves. A model that is missing, or a run that fails, is not an error
# here: the script's own checks report what is wrong.
e2e_warm() {
    local m="${E2E_WARM_MODEL:-models/smollm2-q8_0.gguf}"
    [ -f "$m" ] || m="${MODEL:-}"
    [ -x "${BIN:-./davros}" ] && [ -n "$m" ] && [ -f "$m" ] || return 0
    "${BIN:-./davros}" --model "$m" --prompt hi --max-tokens 1 --threads 2 --no-update-check \
        > /dev/null 2>&1 < /dev/null || true
}
e2e_warm
