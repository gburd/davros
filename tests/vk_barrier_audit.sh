#!/usr/bin/env bash
# tests/vk_barrier_audit.sh: does every Vulkan barrier have a test that fails without it?
# (2026-12-02, ROADMAP 5.2.) The Khronos synchronization validation layer cannot see the
# shaders' accesses (they go through buffer device addresses), so it does not check the
# ordering between dispatches, or between a dispatch and a copy. This script does it the other
# way: it builds the Vulkan tests with the barrier switch (no NDEBUG), lists every vk_barrier()
# call site in src/gpu/ plus the barrier each submit ends with ("host_read"), and runs the
# tests once per site with DAVROS_VK_BARRIER_SKIP=<site>. A site is caught when its runs differ
# from the baseline (every barrier in place): an exit status, or a failed check, that the
# baseline does not have. A site whose runs match it is reported UNCAUGHT: either the barrier is
# not needed or no test covers what it orders. A
# missing barrier is a race, so a run can pass by luck; ROUNDS (default 1) repeats the
# uncaught ones. A GPU that runs a command buffer's dispatches one after another (Intel's
# Gen9 under ANV, as measured on a UHD 630) passes without any barrier, so run it where
# dispatches overlap (NVIDIA). A site no test records is reported NOT REACHED.
#
# What it cannot see: ordering that comes from the host rather than a barrier. The host
# waits for a step's fence before it records the next (record_step()'s first copy into x has
# no barrier after the previous step's reads of x for that reason), and an audit that skips
# barriers leaves those waits in place. Synchronization validation sees such a wait only when
# it is vkWaitForFences (DAVROS_VK_NO_FENCE_FD=1), not a poll on an exported SYNC_FD fence.
#
# Usage: tests/vk_barrier_audit.sh [site ...]   (default: every site)
#   DAVROS_VK_DEVICE  device index for the tests (default 0)
#   AUDIT_MODELS      models for test_vk_model, space-separated (default models/smollm2-q8_0.gguf)
#   AUDIT_TESTS       which tests (default "test_vk_ops test_vk_model test_backend_split";
#                     test_backend_split runs the MoE split's streamed steps, on AUDIT_MOE_MODEL)
#   AUDIT_MOE_MODEL   a MoE model for test_backend_split (default models/tinymixtral.gguf;
#                     skipped when absent)
#   ROUNDS            runs of a site before it counts as uncaught (default 1)
# Needs a Vulkan device and the VULKAN=1 toolchain (GLSLC, VK_HEADERS, VK_LOADER as for
# `make VULKAN=1`). Builds in its own tree, build-audit/, so ./build is untouched.
# Exit: 0 when every site is caught, 1 when some are not, 2 on a build or setup failure
# (including two baseline runs that differ: a flaky check would make every site look caught).
set -u
cd "$(dirname "$0")/.." || exit 2
B=build-audit
DEV=${DAVROS_VK_DEVICE:-0}
MODELS=${AUDIT_MODELS:-models/smollm2-q8_0.gguf}
TESTS=${AUDIT_TESTS:-test_vk_ops test_vk_model test_backend_split}
MOE=${AUDIT_MOE_MODEL:-models/tinymixtral.gguf}
[ -f "$MOE" ] || TESTS=${TESTS//test_backend_split/}
ROUNDS=${ROUNDS:-1}

# The sites: "file:line" exactly as vk_barrier() passes __FILE__ ":" __LINE__.
sites() {
    grep -n 'vk_barrier(' src/gpu/*.c |
        grep -v 'vk_barrier_at\|^\S*:[0-9]*: *\*\|/\*.*vk_barrier(' |
        awk -F: '{ print $1 ":" $2 }'
    echo host_read
}

# Release optimization without NDEBUG (the switch is compiled out with it), without sanitizers
# (the NVIDIA ICD does not load under ASan), in a copy of the tree so ./build keeps its variant.
build() {
    local targets=() t
    for t in $TESTS; do targets+=("build/tests/$t"); done
    # test_backend_split loads the Vulkan module at run time (DAVROS_BACKEND_PATH).
    targets+=(build/davros-vulkan.so)
    mkdir -p "$B" || return 1
    rsync -a --delete --exclude /build --exclude /build-audit --exclude /.git ./ "$B/" || return 1
    # shellcheck disable=SC2016 # make expands the $(...) in these variables, not the shell.
    (cd "$B" && make clean > /dev/null 2>&1 &&
     make -j"$(nproc)" VULKAN=1 \
          'CFLAGS=$(CFLAGS_COMMON) -O2 $(MARCH_NATIVE) $(DAVROS_VERSION_DEF)' \
          'CFLAGS_DEBUG=$(CFLAGS_COMMON) -O2 $(MARCH_NATIVE) $(DAVROS_VERSION_DEF)' \
          'CXXFLAGS=$(CXXFLAGS_COMMON) -O2 $(MARCH_NATIVE)' \
          "${targets[@]}" > audit-build.log 2>&1) ||
        { tail -20 "$B/audit-build.log"; return 1; }
    if grep -q -- '-DNDEBUG' "$B/audit-build.log"; then echo "build has NDEBUG"; return 1; fi
}

# One site's runs: every test (each model for test_vk_model), their output in $B/site.log. Prints
# their signature: each run's exit status and its FAIL lines with the measured values taken out,
# so a check that fails on this device with every barrier in place (on a T4, test_vk_ops'
# f16 matmul_cm bounds) does not count against a site, while a new failure, or a crash, does.
run_site() {
    local site=$1 t m rc
    : > "$B/site.log"
    for t in $TESTS; do
        local ms=(-)
        [ "$t" = test_vk_model ] && read -ra ms <<< "$MODELS"
        [ "$t" = test_backend_split ] && ms=("$MOE")
        for m in "${ms[@]}"; do
            DAVROS_VK_BARRIER_SKIP=$site DAVROS_TEST_MODEL=$PWD/$m DAVROS_VK_DEVICE=$DEV \
                DAVROS_BACKEND_PATH=$PWD/$B/build \
                timeout 900 "$B/build/tests/$t" > "$B/run.log" 2> "$B/run.err" < /dev/null
            rc=$?
            # Apart: stdout is block-buffered into the file, so stderr's lines would land
            # inside its lines at the buffer's boundaries.
            cat "$B/run.log" "$B/run.err" >> "$B/site.log"
            echo "$t $m exit $rc"
            grep '^  FAIL: ' "$B/run.log" | sed -E 's/[-+]?[0-9]+\.[0-9]+(e[-+]?[0-9]+)?//g'
        done
    done
}

# How many barriers the runs in $B/site.log left out (vk_close() reports it per context).
left_out() {
    local n
    n=$(sed -n 's/.*barrier audit: \([0-9]*\) barrier.*/\1/p' "$B/site.log" | paste -sd+ | bc)
    echo "${n:-0}"
}

build || { echo "vk_barrier_audit: build failed"; exit 2; }
# The baseline, every barrier in place, twice: a site counts as caught when its runs differ from
# it, so the baseline itself must not vary between runs.
run_site none > "$B/base.sig"
if grep -q "no Vulkan device" "$B/site.log"; then
    echo "vk_barrier_audit: no Vulkan device $DEV"; exit 2
fi
run_site none > "$B/base2.sig"
if ! cmp -s "$B/base.sig" "$B/base2.sig"; then
    echo "vk_barrier_audit: two runs with every barrier in place differ:"
    diff "$B/base.sig" "$B/base2.sig" | head -5; exit 2
fi
known=$(grep -c 'FAIL:' "$B/base.sig")
[ "$known" -gt 0 ] && echo "($known check(s) fail with every barrier in place: not counted)"
list=${*:-$(sites)}
caught=0 uncaught=0 unused=0
for s in $list; do
    r=uncaught
    for _ in $(seq 1 "$ROUNDS"); do
        run_site "$s" > "$B/site.sig"
        if [ "$(left_out)" = 0 ]; then r=unused; break; fi
        if ! cmp -s "$B/base.sig" "$B/site.sig"; then r=caught; break; fi
    done
    case $r in
    caught) caught=$((caught + 1))
       why=$(diff "$B/base.sig" "$B/site.sig" | grep '^>' | grep -m1 'FAIL:')
       [ -n "$why" ] || why=$(diff "$B/base.sig" "$B/site.sig" | grep -m1 '^>')
       echo "caught    $s: $(echo "$why" | cut -c3-112)" ;;
    unused) unused=$((unused + 1)); echo "NOT REACHED $s (no test records it)" ;;
    *) uncaught=$((uncaught + 1)); echo "UNCAUGHT  $s" ;;
    esac
done
echo "=== $caught caught, $uncaught uncaught, $unused not reached ==="
[ $uncaught = 0 ] && [ $unused = 0 ]
