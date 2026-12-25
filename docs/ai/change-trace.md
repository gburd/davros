# Change Trace — davros

> Notable changes: what, why, affected areas, related commit/PR. Newest first.
> Update after each meaningful sub-step. Last updated: 2026-12-25. Entries before 2026-11-08 use
> the Project Zero names.

### 2026-12-25: a CPU DFlash draft keeps drafting after a prefix-cache hit (wip/w9-small7, row 3-142)

- What: batch_core.c's df_take_context(), at the start of each job with a CPU DFlash draft: when
  the slot's draft context (Slot.dpc) does not hold the positions the job does not compute, the
  draft state of the slot whose context does moves over (an idle slot's: its state is swapped with
  this one's) or its rows are copied (a running slot's: dflash_context_copy()). Without it
  df_process saw a job whose first row was past its context and drafted nothing for the job.
- Why: the server's CPU core is paged, so its prompt cache is the block cache, and a hit's blocks
  may be another slot's: two conversations served in turns land on each other's slots (a finished
  job's slot keeps no prefix record, so the next job takes the first idle slot), and a request
  sharing a running one's prefix hits that job's blocks. A returning turn on its own slot already
  drafted (the slot keeps its draft context until its next job).
- Not covered: a prefix whose draft context no slot holds (computed by a request that did not
  draft, or a slot since reused), disk-store hits, and the device draft (row 3-134). The fix for
  all of them is the draft's KV in the target's KV blocks, as row 3-141 does for the device
  draft. MTP drafts (mtp_process) have no context check at all.
- Check: test_gguf_loader_checks dfc_cache_hits (a 2-slot paged CPU core, the DFlash fixture):
  turn 2 on its own slot, on the other conversation's slot, and beside its running turn 1 each
  starts past the hit, drafts, and writes the text it writes without drafts. With
  df_take_context() off the last two draft nothing; with the swap or the copy skipped, its case.
  test_dflash_draft_matches_reference: copied rows give their source's logits.
- Affected: src/engine/batch_core.c, src/transformer/dflash.c, include/transformer/dflash.h,
  tests/test_gguf_loader_checks.c, CHANGELOG.md.

### 2026-12-25: the release check compares the released binary with a native build (wip/w9-small7, row 4-59)

- What: tools/release/check-pkg.sh's new `dist` format (ubuntu:22.04, the image the glibc tarball
  is built in): builds the source tarball with `make release`, then for each model under /models
  runs it and the glibc tarball's binary greedy (128 tokens by default, end-of-sequence ignored),
  alternating which goes first over DIST_ROUNDS rounds after a calibration run, and fails when the
  text differs or the released binary's best decode rate is under DIST_MIN_RATIO (0.9) of the
  native build's. check-all.sh takes several models (the first stays the golden prompt's) and
  runs the leg when it has any; release.yml fetches SmolLM2-135M in F16, Q8_0 and Q4_K_M.
- Why: row 4-56 (GPT-OSS's MXFP4 experts scalar in every released binary, 0.26x) passed every
  release check: they ran only the golden prompt on SmolLM2 F16.
- Check (arnold, i7-8850H, AVX2): the branch's tarball passes on SmolLM2-135M F16 and Q8_0,
  SmolLM2-1.7B Q4_K_M and GPT-OSS-20B; with 4-56 reverted it fails on GPT-OSS alone (0.92
  against 3.54 tok/s), the other three pass. CLI decode is one row a step, so it cannot see a
  batch-only gap like row 4-57's; `make check-dist-isa` covers those.
- Affected: tools/release/check-pkg.sh, tools/release/check-all.sh, .github/workflows/release.yml,
  docs/RELEASING.md.

### 2026-12-25: the portable build's F16 and ternary batch kernels have copies (wip/w9-small7, rows 4-57, 4-58)

- What: math/batched_matmul, math/batched_matmul_f16 and sampling/temperature join KERNEL_TUS
  (Makefile) and DAVROS_KERNEL_SRCS (CMake): kernel_copies.h renames their five external functions
  (tn_ternary_matmul_packed_batch, tn_matmul_f32_batch, tn_matmul_f16_batch, tn_matmul_bf16w_batch,
  apply_temperature) and kernel_dispatch.c's wrappers call the CPU's copy. New `make
  check-dist-isa`, run by `make test`: a dry run of make dist's rules for every TU with an AVX2,
  AVX-512, F16C or FMA `#if` fails when one gets no ISA flag (DIST_BASELINE_TUS excepted:
  isa_need, gemm_tiled_neon and the old vision path).
- Why: those TUs pick their F16C widening, AVX2 ternary unpack and AVX-512 multiply at compile
  time and were compiled once at x86-64-v2, so every dist binary ran them scalar: F16 and BF16
  batches under the tiled GEMM's 8 rows (short prompt chunks, batched decode of a few requests,
  speculative verification). arnold (i7-8850H, 6 threads pinned, 6 rounds rotated, shared host):
  SmolLM2-135M F16 pp64 at --chunk 4 dist 67 -> 176 tok/s (release 183), tg32 at --batch 4 63 ->
  182; BitNet I2_S pp64 1.12x; every logit equal across dist and release, old and new.
- Check: with the KERNEL_TUS line removed check-dist-isa names the three files; with 4-56's
  mxfp4_dot removed it names that one.
- Affected: Makefile, CMakeLists.txt, include/math/kernel_copies.h, src/math/kernel_dispatch.c,
  docs/RELEASING.md, CHANGELOG.md.

### 2026-12-25: the CUDA MoE split's staging fill with streaming stores (wip/w9-splitdec, row 5-280)

- What: include/backend/nt_copy.h, dv_nt_copy: plain stores up to the destination's first 64-byte
  line, 64-byte streaming stores (AVX-512F, else AVX2; chosen at run time by the CPU's flags and
  TN_CPU_DISABLE, with target attributes, so a make dist module carries both), plain tail;
  memcpy under 64 KiB, off x86-64 and under MSVC's ABI. dv_nt_fence. plain_host's copy into
  the caller's buffer (only st_fill_task passes one) uses it; st_fill_task fences at its end,
  before the pool's join, so the staging buffer is complete before its H2D is queued. A
  [moe-split] line names the form at st_setup.
- Why: a streamed layer was bound by its host fill (Qwen3.6-35B-A3B UD on thor: 491 MB a layer,
  14.2 ms on 16 threads, the GPU waiting ~4.7 ms a layer in nsys). The fill was already
  parallel and overlapped (double-buffered); it was write-bound (fillbench: memcpy stops at
  ~34 GB/s from 8 threads while reads reach 104), as memcpy of 0.56-0.69 MiB matrices reads
  each destination line first. Streaming stores: 10.2 ms alone, 12.6 with an H2D beside it.
- Caveats: same bytes (test_cu_model nt_copy_bytes over every alignment and form); the
  registration of the mapping (cudaHostRegister, read-only) and filling only the routed
  experts were measured and dropped (no read-only registration on thor or the A10G; 98% of
  experts picked at 128+ rows).
- Affected: include/backend/nt_copy.h, src/cuda/cu_model.c, tests/test_cu_model.c.

### 2026-12-25: the CUDA MoE split's stream count keyed by the GPU's host link (wip/w9-splitdec, row 5-278)

- What: cu_dev_link reads the device's PCIe link (cudaDeviceGetPCIBusId, then the sysfs device
  tree: max_link_speed and max_link_width of the function and each bridge above it, the minimum
  of each); cu_stream_rows_link gives 128 rows on PCIe 5.0 x16 or wider, else the fixed count
  (cu_stream_rows_fixed, at most 256). st_setup takes it for DV_STREAM_FIXED. The host's default
  tokens a pass no longer follows the part's count: placement_split_basis gives
  placement_split_rows the model's count by the shared rule (dv_stream_rows_fixed), or the
  user's (DAVROS_MOE_STREAM_ROWS, HostFfn.stream_asked), or 0 when the part does not stream.
  /v1/config's features.placement shows both: moe_stream_rows and moe_pass_basis.
- Why: the streamed side of a host layer is near its fixed cost from 64 rows (thor: the fill and
  copy, about 21-23 ms a layer), and the CPU's expert time per row is the same on every host
  measured, so the crossover follows the link: thor (RTX PRO 4000, gen 5 x16) 128 rows for
  Qwen3-30B-A3B and Qwen4-35B-A3B, floki's laptop RTX 3070 Ti and the A10G (gen 4) 256.
- Caveats: the count sets which prompt steps run their experts on the GPU (the all-device
  part's bits) and which on the CPU (the host's), so on a PCIe 5.0 x16 host steps of 128-255 rows
  change from the CPU's results to the GPU's; any host still gives one configuration the same
  results start after start (no timing decides it). Linux only: elsewhere, and for a virtual
  GPU whose sysfs link reads "Unknown", the count stays the fixed one (NVML on Windows is the
  shortcut's upgrade). The pass basis keeps every model's default pass where it was.
- Affected: src/cuda/cu_model.c, include/cuda/cu_model.h, cu_compat.h, src/engine/placement.c,
  include/engine/placement.h, host_ffn.h, host_ffn.c, src/cli/device_setup.c,
  include/api/api_server.h, src/api/api_info.c, tests (test_cu_model's no-device checks and
  part 20, test_placement, test_api_info, e2e_moe_split.sh).

### 2026-12-25: the --isolate-engine server reads encoder and reranker heads, not weights (wip/w9-iso4, row 2-44)

- What: the lite load (model_load_set_lite()) now covers encoders and rerankers: after the
  header, weights_heads_from_gguf() builds only what the server's request paths read, from the
  header (enc_shape(), enc_rank_meta(), enc_decision_meta(), decoder_rank_meta(), split out of
  the full loaders, which call them). A causal reranker's rows beside generation
  (api_rerank_rows) now pool with ENC_POOL_RANK; the engine process applies the rank head to
  the row (api_job_output(), which takes the ctx) and sends n_out scores, which
  api_rerank_rows_done() reads instead of running embed_rank_finish() in the server.
  rr_decoder() in the isolated server checks for the head, not its weight.
- Why: the server held a whole second copy of every encoder and reranker (166 MB of anonymous
  memory for gte-reranker-modernbert Q8_0, 216 MB for typed-decisions Q8_0 on a c7i.4xlarge);
  now 15 MB each. The engine process's memory is unchanged and the answers are the same.
- Left out: a native ternary .bin model is mapped unread but its RunState is still allocated in
  the server (calloc'd, so its KV pages stay untouched); no native model exists to test it.
- Tests: e2e_encoders gains lite() checks after each server start under --isolate-engine
  (anonymous memory below a quarter of the engine process's, and the header-only line); they
  fail with master's rule (encoders and rerankers whole). e2e_rows_beside_gen's isolated causal
  rerank keeps the in-process scores.
- Areas: src/cli/model_load.c, src/core/gguf_loader.c, include/core/gguf_loader.h,
  src/api/rerank.c, src/api/http_server.c, src/api/engine_child.c, include/api/api_server.h,
  include/transformer/gen_params.h, tests/e2e_encoders.sh.

### 2026-12-25: the --isolate-engine server takes its contexts from the engine process (wip/w9-iso4, row 2-43)

- What: EpHello gains seq_len[EP_MAX_ENGINES], each engine's context as the engine process
  sized it (the primary at 0, the --serve-model models from 16). The listener, after the first
  hello and before it accepts a request, writes it into the primary's Config and RunState
  (elink_take_ctx()) and each --serve-model shell's (served_models_take_ctx()); run-time loads
  already took the engine process's context from the load's answer.
- Why: the server sized its context against its own free RAM, before the engine process
  loaded anything; the two differ (less RAM free in the engine process, a placement only it
  sees), and the request caps (max_tokens, the id-prompt check), /v1/models' context_length,
  /v1/tokenize and the embeddings limit read the server's number.
- Tests: e2e_engine_process 'childctx' with the new DAVROS_TEST_ENGINE_CTX (the engine process
  alone appends --ctx-size N): context_length, the /v1/config max_tokens limit and a
  600-token id prompt (400) follow the engine process's 512, not the server's 2048.
- Areas: include/engine/engine_link.h, src/engine/engine_link.c, src/api/http_server.c,
  src/api/served_model.c, src/api/engine_child.c (test hook).

### 2026-12-25: an --isolate-engine served model's shell outlives the link's pointer to it (wip/w9-iso4, row 2-42)

- What: engine_link_set_engine() no longer sends a message: it stores the wanted engine in
  EngineLink.served[k] and wakes the link, and each link incarnation makes its table match
  (link_sync()) at its start, after register_names(), and before each message. After a leave
  the link calls the new engine_link_ops_t.left(), which marks the server's shell down;
  served_model_unload() parks the shell on models_retired and served_models_collect() frees
  it and gives its link index back only then. The unload post makes the engine process's
  unload call first and the leave after it, so the index is not reused before the engine
  process unloaded the model. model_registry's unload_unpublished() honours
  MODEL_UNLOAD_DEFERRED (a shell refused after its load has joined the link).
- Why: the unload sent LINK_SET_ENGINE with xtc_send, ignored the result and freed the shell;
  between a link's death and the next (every engine process death, 100 ms to 5 s) the send
  failed or landed in a dead mailbox, and the next link's register_names() wrote the freed
  EngineShared (ASan heap-use-after-free, reproduced on master with the new
  DAVROS_TEST_RESTART_MS); with a link running, the free still raced its read of the shell's
  name. A load's join lost in the gap left its requests unadmitted.
- Tests: e2e_engine_process 'modelgap' (fails on master under ASan: the use-after-free in
  register_names, the server dies); test_model_registry (a refused load whose unload defers).
- Areas: src/engine/engine_link.c, include/engine/engine_link.h, src/api/served_model.c,
  src/api/engine_child.c, src/engine/model_registry.c, src/api/http_server.c (test hook).

### 2026-12-25: tensor_parallel's decode argmax allows a near tie (wip/w9-gpuvk6, row 1-55)

- What: test_cu_model's tensor_parallel decode loop takes a TP argmax that differs from the one
  part's as a near tie (printed, both go on) when the one part's logits of the two ids lie within
  KV16_MAX_DIFF of the range (near_tie(), as greedy() does); any other difference fails.
- Why: SmolLM2-135M Q8_0 on an L4 (sm_89, driver 620.70.10) failed "decode within its bound,
  same ids" on master, 2 of 2 runs: at position 21 of the 8-bit cache the one part picks 2844
  over 13329 by 5.8e-4 of the range, TP picks 13329 by 3.2e-4, and the F16-cache part beside
  them picks 13329 too. Each rounds its own 8-bit cache (rows 1-52, 1-89), so a gap that small
  goes either way; the max-diff bound held (7.3e-3 against 1.78e-2).
- Affected: tests/test_cu_model.c only.

### 2026-12-24: MXFP4 experts on block-exact AMX units (wip/w9-cpumoe4, row 5-298)

- What: math/mxfp4_amx (new): tn_mxfp4_be_unit runs 16 MXFP4 rows (GGUF layout, in place)
  against n Q8_0 vectors with each block's int32 sum exact and one fma a block in block order;
  groups of 16 vectors on TDPBSSD tiles (the rows' codes decoded once a unit into the B tile),
  the rest on AVX-512 VNNI with the same sums and steps, so a result has the same bits at any
  vector count. Below 16 vectors a unit prefetches each of its rows 6 blocks ahead, and, when
  the pool has fewer than 32 threads (MOE_BE_NEXT_THREADS), the next unit's 16 rows linearly
  (the caller names them; with more threads the next unit is mostly another thread's and that
  prefetch cost 11% of decode at 48 threads). moe_experts: where
  tn_mxfp4_be_ok() (AMX + AVX-512 VNNI), an expert whose gate, up and down are all MXFP4 runs in
  x8_task's passes on these units at every use count (mxfp4_be, mxfp4_unit), x rows as Q8_0 in
  x0g, the hidden vectors read in place.
- Why: GPT-OSS-20B's prompt step spent 85-87% in the MXFP4 multi-use row dot (thor 48t, c7i
  16t); parity with llama.cpp's CPU needed a 1.11x kernel, the unit measured 5.1-5.3x at 16 uses
  and 7.6-9.6x at 64.
- Bits: not the row dot's (it keeps eight float lanes a row). The choice is the CPU's ISA tier,
  never a step's, so batch invariance holds; this is a 3-29 tier difference like the GPUs'.
  DAVROS_AMX=0 (or a CPU without AMX) gives master's bits. KL vs llama.cpp v1.1.1 CPU (-dev none),
  c7i, 40x512 chat-wrapped, paired bootstrap: no-repack base 0.03837 -> 0.03732 (-0.00104
  [-0.0078, +0.0052]), repack base 0.03806 -> 0.03520 (-0.00286 [-0.0088, +0.0027]): no
  difference resolved, the point estimate lower on both. Against a GPU base (davros CUDA on
  an RTX PRO 6000 Blackwell, GPT-OSS whole on the card; g7e.2xlarge, same tokens): 0.04562 ->
  0.04653 (+0.00091 [-0.0042, +0.0060]): no move toward or away from the GPU resolved.
  test_cu_model's parts 14/18 cannot show it (part 14's reference runs the same CPU experts,
  part 18's dequantizes them to F32).
- Speed: c7i.24xlarge, 48 cores, GPT-OSS tg128 c1 1.355x at 1 thread down to 1.005x at 48
  (each 6/6 outside A/A), pp512 at 48 threads 3.28x; c7i.4xlarge 16 threads pp512 4.38x.
- Tests: test_moe_experts' test_mxfp4_be_experts: the unit equals a scalar block-exact reference
  at 1, 15, 16 and 17 vectors; each row alone equals that row in 15-, 16-, 17- and 64-row steps;
  DAVROS_REQUIRE_AMX=1 requires the units. Plants: one block's int sum off by one fails the
  reference and rows checks; units only from 16 rows fails the rows check.
- Affected: src/math/mxfp4_amx.c, include/math/mxfp4_amx.h, src/transformer/moe_experts.c,
  tests/test_moe_experts.c, CMakeLists.txt, CHANGELOG.md.

### 2026-12-24: Q6_K expert downs on the AMX tile unit (wip/w9-cpumoe4, row 5-299)

- What: moe_experts' x8 down pass (x8_task) also takes a Q6_K down matrix whose expert has
  MOE_Q6K_TILE_USES (16) or more uses on an AMX CPU (q6k_tile_down): 16-row units over all of the
  expert's uses on tn_q6k_amx_unit (whole groups of 16 uses on the tiles, the rest on the multi
  dot; q6k_down_unit), reading the GGUF rows in place, hidden vectors as Q8K in ha, results in
  dd. x8_task switches between the Q8_0 tile configuration (the x8 units) and the Q6_K one where
  the kind of unit changes. moe_experts_q6k_tile_passes() counts the calls whose down pass ran it.
- Why: the Q6_K downs (Qwen3-Coder's Q4_K_M mix: 24 of 48 layers) took 14.6% of a 512-row prompt
  step on thor on the multi-vector row dot; the tile unit needs no copy, since it decodes a unit's
  B tiles from the GGUF rows per call.
- Bits: q6k_amx.h's unit gives tn_dot_q6k_row_q8k's bits (its float step is the row dot's), so
  the switch at 16 uses changes no bits and is no 3-29 switch: no KL, and no KV rule (no copy).
- Tests: test_moe_experts' x8_experts_case(1): expert 0's down Q6_K beside x8 experts, every row
  of 15-, 16-, 17- and 64-row steps equal to the row alone (both tile kernels in the 64-row step),
  and the tile unit runs exactly from 16 uses on an AMX CPU (counter). Plants: one tile decode's
  code + 1 fails the rows checks (and test_q6k_matmul), the tile from 17 uses fails the threshold
  check.
- Affected: src/transformer/moe_experts.c, include/transformer/moe_experts.h,
  tests/test_moe_experts.c, CHANGELOG.md.

### 2026-12-24: parts 7/7b judge a near-tie position on its own (wip/w9-gpuvk5, row 1-86)

- What: kl_8bit_check finds the positions whose f32 CPU reference has its top two logits
  within 0.05 (KL_NEAR_TIE) and holds each to max(5x the other positions' mean, 0.1), printed
  with its margin; the mean check and the worst-position check run on the rest. More than two
  near ties (KL_NEAR_TIE_MAX) fail the part.
- Why: Granite 3.3 2B Q8_0 failed part 7b on an A10G at position 18 (margin 0.040): 3.32e-2
  against the bound 2.94e-2, the other 23 positions within 1.12x of the CPU. The quantizer is
  exact there (the GPU's codes equal the CPU's on the GPU's rows), 5-201's precise norms do not
  help, and the residual entering layer 9 differs less there than elsewhere; fed the same input,
  layer 9's wo matvec on identical codes puts position 18's large attention output (30x the
  others') 3.4e-6 apart. Sum order or the 1-ulp activation scales: left as a row.
- Affected: tests/test_vk_model.c only.

### 2026-12-24: --placement auto's data mode must also win on prompt rows (wip/w9-npu5, P0 item 5)

- What: after the stable rule picks data on decode steps, plan_fit's probe times a prompt step of
  min(64, --max-batched-tokens) rows of one sequence on each device, alone and both at once
  (probe_prompts), and placement_pick_prompts takes data only if the two prompt rates added, each
  slowed by its measured prompt drag, beat the device alone by the same 13% bar; else that device
  alone. The decode drags first used here let 1 of 10 wini starts pass (CPU decode drag x1.37,
  GPU x1.01), so the prompt steps' own drags are measured. The comparison
  goes into PlacementChoice.prompt, the start log, /v1/config's comparisons (each now says
  "steps": decode or prompt) and the placement cache (tag 4, so older decisions are probed again).
- Why: on wini (Arc 140V, Lunar Lake CPU) auto picked data for SmolLM2-135M Q8_0 at --parallel 16
  (decode probe +36% over the Arc), and served data was c1 -32%, c4 -7%, c16 a tie against the
  Arc alone. Data serves each request on one device, prompt and decode, and the CPU reads that
  model's prompt rows at 0.69 ms against the Arc's 0.05; the decode probe never saw them. Data's
  gain over a device lies close to or between its decode-only and prompt-only gains whatever
  the mix (a random-device model passing both at 13% kept 11.9% or more), so it must win both.
- Not done: pick_route still wakes the idle route on decode rates alone (proposed row).
- Affected: include/engine/placement.h, src/engine/placement.c, src/engine/placement_cache.c,
  src/cli/device_setup.c, src/api/api_info.c, tests/test_placement.c, tests/test_api_info.c.

### 2026-12-24: test_vk_model skips a second part that does not fit the card (wip/w9-tests5, row 1-85)

- What: room_for_part() asks vk_device_free_bytes() for a further part's vk_model_fixed_bytes and
  KV before part 5c's lone long block, the f16 cooperative-matrix prompt step, part 7b's
  matmul_q8 and matmul_q8_cm parts and part 11's fence-wait pair; without room the section prints
  "skipped (room)" and the summary counts it ("N passed, K skipped (room)").
  DAVROS_VK_TEST_NO_ROOM=1 says there is none.
- Why: with GigaChat3.1-10B Q8_0 (an 11.66 GB part) on a 23 GB A10G those sections made a second
  part beside the first, failed the upload ("out of device memory uploading the experts") and
  counted five failures that say nothing about the kernels. A device without
  VK_EXT_memory_budget reports 0 free and runs them as before.
- Affected: tests/test_vk_model.c.

### 2026-12-24: the MoE executor honors tn_q8_0_f32_activations; test_vk_model keeps Q8_0 experts (wip/w9-tests5, row 1-85)

- What: with the test-only switch tn_q8_0_f32_activations on, forward_rows() in
  src/transformer/moe_experts.c runs the jobs' Q8_0 matrices as MOE_TYPE_Q8_0_F32 (a copy of
  the job table): each row dequantized as gguf_dequant makes an F32 copy, then tn_vec_dot with
  the F32 activations. test_vk_model's cpu_weights() keeps Q8_0 routed experts as the file's
  instead of making F32 copies of them. K-quant experts (the x8 form among them) keep their 8-bit
  activations under the switch, as dense K-quant projections do, and their F32 copies stay.
- Why: the copies of every routed expert took 37.7 GB for GigaChat3.1-10B Q8_0, and every
  reference token runs every layer, so freeing a layer's copies after its checks could not
  bound them; a 16 GB host OOM-killed the test. The executor's Q8_0-as-F32 path gives the
  copies' bits (test_moe_experts part 9), so the reference is the one it was.
- Affected: src/transformer/moe_experts.c, include/transformer/dense_matmul_dispatch.h,
  tests/test_moe_experts.c, tests/test_vk_model.c, docs/ai/mistakes.md.

### 2026-12-24: test_cu_model's 8-bit-KV part leaves room for its tensor-parallel group (wip/w9-tests5, row 1-89)

- What: kv8() makes its 8-bit-KV part without F16 copies (DAVROS_CU_F16_COPIES_MB=0 around
  cu_model_create), so the two-rank tensor_parallel() it runs on that cache has room.
- Why: on thor's RTX PRO 4000 with Qwen3-4B Q8_0, gm (8.18 GB of copies) and kv8's part (3.39
  GB) left 4.39 GB free for a 4.41 GB group: 32 MB stayed free after it, the drop in free memory
  fell 38 MB short of the group's allocations ("counted 4408016896, held 4399824896, free memory
  fell 4362076160"), and the second group could not upload ("out of device memory uploading the
  weights"). The counts are right: with the part's copies off the same group's drop is 12.4 MB
  under the count, within its granules, and both checks pass. Copies change no bits (part 19).
- Affected: tests/test_cu_model.c.

### 2026-12-24: test_cu_ops' reference checks fail on a non-finite error (wip/w9-tests5, row 1-92)

- What: rel_l2() and rel_l2f() return infinity when an output element or the error is not
  finite, and a new abs_err() does the same for the absolute-error checks (RoPE, the indexer's
  pooled keys, GPT-OSS's route weights, expert bias and swiglu_oai, the sigmoid router's
  weights).
- Why: every check kept its worst error with `e > worst` or fmax(), and both pass over a NaN, so
  a NaN error left worst at 0 and passed (w9-qwen36cu's Q5_K block-size plant was caught only
  by the add-into-output checks).
- Affected: tests/test_cu_ops.c.

### 2026-12-24: test_vk_model's part 23 plants no residual scale on a MoE model (wip/w9-tests5, row 1-93)

- What: part23_granite_nope_softcap() plants Granite's residual scale (0.5) only on a dense
  model, and first checks that vk_model_supported() takes the planted config.
- Why: on Qwen3-0.9B-A0.6B the part failed on llvmpipe (worst relative L2 2.75, master too),
  and identically on the UHD 630, so not an llvmpipe bug: the planted config is Granite-MoE's,
  which vk_model_supported() refuses (the GPU leaves routed experts unscaled, moe_ffn.c scales
  them), but the part called vk_model_create() without asking. Without the planted scale the
  same part sits at 1.70e-5 (llvmpipe) and 1.72e-5 (UHD); NoPE and the soft-cap alone do not
  change the failure. Dense Qwen3-0.6B passes with every piece (2.96e-6).
- Affected: tests/test_vk_model.c.

### 2026-12-24: e2e_prompt_cache_device skips a server with no layer on the device (wip/w9-tests5, row 1-94)

- What: tests/e2e_prompt_cache_device.sh reads /v1/config's features.device once the server is
  ready and skips (exit 0, "placement left no layer on <device>") unless its kind is E2E_DEVICE's
  and gpu_layers is above 0.
- Why: at the default --placement auto on arnold's llvmpipe, the probe picks the CPU alone
  (165 vs 5 tok/s), so the script measured a CPU server: 5 checks failed on master 478ef40f1
  ("reused 39 of 40 tokens", the CPU keeps one prompt row; the two-row rule is the device's).
  --placement single still runs every check (10/0).
- Affected: tests/e2e_prompt_cache_device.sh.

### 2026-12-24: the MoE split's shared experts on the GPU with the host's bits (wip/w9-splitdec, row 5-305)

- What: DV_ABI_SHARED_EXPERT_ROWS (33): DvHostRoute.x0/x0_row (the rows' Q8_0 activations) and
  DvHostFfn.shared_used. A CUDA split part keeps each host layer's Q8_0 shared expert on the
  device (sx_wanted: a host of this ABI, partial_ok, Q8_0 gate/up/down, width <= 4096) and runs it
  through run_cached as the executor's last job (expert n_experts, on_dev's extra entry):
  moe_experts_forward_rows_ext hands its picks out after the cached ones, with the Q8_0 rows
  (TnMoEExtActs), and cu_hx_shared reproduces tn_dot_q8_0_q8_0 (exact int32 block dots, the fma
  chain over blocks in order), the host's SiLU form and tn_quantize_q8_0_act. sx_check compares
  three rows against expert_ref(ne) at create (moe_ffn_expert_reference now takes the shared
  job); on any difference the shared experts stay on the host. A layer without cache slots goes
  through run_cached for its shared expert alone; sx_ev marks such launches.
- Why: the split's CPU read the router, the shared expert and the routed experts each decode
  step (Qwen3.6-35B-A3B: 20.3 MB a layer against llama.cpp's 14.9); dropping the shared expert
  from the CPU (timing only) took thor's c1 TPOT 22.2 -> 19.6 ms. The device is idle while the
  host runs the layer, so its kernels overlap the routed experts.
- Caveats: Q8_0 shared experts only (other types stay on the host). Tensor-parallel parts and
  hosts or modules of an older ABI run them on the host. The router stays on the host (its F32
  logits on the device would change routing on near ties).
- Affected: include/backend/backend.h, include/transformer/moe_experts.h, moe_ffn.h,
  src/transformer/moe_experts.c, moe_ffn.c, src/engine/host_ffn.c, src/cli/device_setup.c,
  src/cuda/cu_model.c, cu_hotexp.cu, include/cuda/, tests (test_moe_experts kind 3,
  test_cu_model part 26).

### 2026-12-24: the Q5_K row dot's block sums in vector registers (wip/w9-splitdec, row 5-305)

- What: matmul_kq.c's AVX2 Q5_K row dot (q5k_block_sums) unpacks the 12 scale bytes with ggml's
  Q4_K shuffle, broadcasts each sub-block's scale by a byte shuffle, takes the min term from the
  block sums with one madd, and sums the dot and the min term in one horizontal add. The NEON,
  RVV and scalar forms keep q5k_block_dot and kq_min_term8.
- Why: in the CUDA MoE split of Qwen3.6-35B-A3B UD-Q4_K_M the CPU runs Q5_K down experts 512 wide
  (two blocks a row), where the scalar scale decode, the min loop and a horizontal sum a block
  cost as much as the dots (perf: Q5_K 18.9% of a decode step, Q4_K 27.2% for 1.6x the bytes).
- Caveats: the same integer sums, so the same bits (test_kq_matmul's test_q5k_row_dot_bits
  holds the row dot to a scalar restatement bit for bit). A vpdpwssd form was slower.
- Affected: src/math/matmul_kq.c, tests/test_kq_matmul.c.

### 2026-12-24: clang-cl builds the bit-exact sources without FMA contraction (wip/w9-splitdec)

- What: CMakeLists.txt gives DAVROS_NO_FMA_CONTRACT_SRCS /clang:-ffp-contract=off under clang-cl
  (CMake sets MSVC for it, so the old if(NOT MSVC) skipped it); the set() moves above the
  compiler branches so that both read it.
- Why: clang-cl contracted them at its default: clang-cl /O2 /arch:AVX2 on master emitted 5 FMA
  instructions in matmul_kq.c (two in tn_dot_q5k_row_q8k), 17 in matmul_q6k.c, 22 in
  moe_experts.c and 27 in rht.c beyond its one intrinsic; with the flag, none. The Makefile and the
  other CMake compilers never contracted them (cl.exe makes no contractions under /fp:precise).
- Caveats: master's tests passed on clang-cl anyway (their bit checks compare two paths built
  alike); row 5-305's test_q5k_row_dot_bits, which holds the Q5_K row dot to a reference with
  one rounding a step, is the first to see it.
- Affected: CMakeLists.txt.

### 2026-12-24: rmsnorm.comp and rms_q8.comp products are precise (wip/w9-npu5, row 5-201)

- What: the normed value x * sc * w is `precise` in rmsnorm.comp, rms_q8.comp and mla_row.comp.
- Why: on Intel's Arc 140V (driver 32.0.101.8991) test_vk_ops test_rms_q8 failed 6 checks: a
  third of rms_q8's normed values differed from rmsnorm's in the last bit (worst 1.4e-7
  relative), and 47-158 of the 8-bit codes with them. A probe with both pipelines at each
  required subgroup size (8/16/32) showed the same difference at equal sizes, so the reduction
  order was not the cause; `precise` on the sum of squares or on sc alone changed nothing, and
  `precise` on the products alone removed every difference (ev: w9-npu5/ev/p201b-arc-lines.txt).
  The driver contracted the scalar and the vec4 product differently. On arnold's UHD 630 and
  llvmpipe the shaders already agreed; they still do.
- Affected: src/gpu/shaders/{rmsnorm,rms_q8,mla_row}.comp. No host code.

### 2026-12-24: LFM2 dense on Vulkan and CUDA (wip/w9-lfm2gpu, row 5-271)

- What: the loader fills the standard per-layer arrays (wq .. wo, w1 .. w3, the norms,
  q35_attn_q_norm / k_norm) as zero-copy views of a dense LFM2's hybrid-stack layers
  (lfm2_layer_views), and MoEConfig.sconv_layers marks its short-conv layers (bit l, at most 64
  layers). The GPU modules run LFM2's attention layers through their attention, KV and FFN code
  unchanged (NEOX RoPE over the whole head, unscaled; per-head Q/K norms), and a short-conv layer
  as in_proj, the conv, out_proj: q35_conv.comp and cu_q35_conv gain a gated mode (the input
  row is [b | c | x], the conv runs over b * x, the output is c * conv, no SiLU), each slot's
  history in scs [slot][conv layer][K - 1][dim] beside the KV, a row at position 0 starting
  from zeros. A short-conv layer holds no KV (part_shape, kv_layers).
- Why: LFM2 / LFM2.5 dense was the most-downloaded family the GPU refused (3.7M HF GGUF
  downloads, 2026-12-21).
- Caveats: whole model on one GPU only. cpu_supported() refuses LFM2 in a CPU part (its state
  is per sequence, as Qwen3.5's), so `--gpu-layers N` below all fails at start with that reason
  and auto falls back to the GPU alone or the CPU. No KV export (kv_info -1), no LoRA or
  steering (the CPU has neither for the hybrid stack), no speculative decoding (no undo of the
  conv history; batch_core_spec_refusal returns no device reason since the CPU cannot step
  LFM2 back either), no tensor parallel. lfm2moe (LFM2.5-24B-A2B) and Inkling 2 stay CPU-only.
- Affected: include/core/moe_config.h, src/core/gguf_loader.c, src/gpu/vk_model.c,
  src/gpu/shaders/q35_conv.comp, src/cuda/cu_model.c, src/cuda/cu_kernels.cu,
  src/backend/cpu_backend.c, src/cli/main.c, src/engine/batch_core.c, tools/mktiny_lfm2.py,
  tests (test_vk_model, test_cu_model, test_cu_ops, test_backend_split, e2e_gpu_split).

### 2026-12-24: the portable build's MXFP4 kernels have copies (wip/w9-cpumoe4-dist, row 4-56)

- What: transformer/mxfp4_dot joins KERNEL_TUS (Makefile) and DAVROS_KERNEL_SRCS (CMake):
  `make dist` compiles it at the baseline, with ISA_AVX2 and with ISA_AVX512, kernel_copies.h
  renames its four external functions, and kernel_dispatch.c's wrappers call the CPU's copy.
- Why: the TU picks its AVX2 and VNNI paths at compile time (TN_HAS_AVX2) and was compiled once at
  x86-64-v2, so every dist binary ran the scalar MXFP4 dot: GPT-OSS-20B decoded at 7.46 tok/s
  against release's 28.5 on a c7i (16 threads), with other bits than release's.
- Copies: each copy defines its own renamed globals; the VNNI functions with target attributes
  and the E8M0 table are statics, one set in each of the AVX2 and AVX-512 copies (the baseline
  copy has no AVX path), so nothing collides.
- Sweep of the other TUs with compile-time AVX guards outside the kernel copies, AVX2_TUS,
  AVX512_TUS and DISPATCH_DEFS: core/calibration overrides its macros under
  TN_FORCE_DISPATCH_ALL itself; math/batched_matmul (the ternary batch's unpack) and
  math/batched_matmul_f16 (F16 batches under 8 rows), sampling/temperature and
  multimodal/vision_encoder and vision_projector run scalar in dist. Measured on arnold (shared,
  ratios only): F16 batches of 4 rows (SmolLM2-135M F16 pp64 at --chunk 4) 41-45 tok/s in dist
  against 132-135 in release, same bits; BitNet I2_S pp64 within noise. Filed as rows, not
  changed here.
- Affected: Makefile, CMakeLists.txt, include/math/kernel_copies.h, src/math/kernel_dispatch.c,
  CHANGELOG.md.

### 2026-12-24: the --isolate-engine server reads its models' headers, not their weights (wip/w9-iso3, rows 2-20, 2-39)

- What: model_load_set_lite() makes every later load_gguf_model*() of the process lite:
  src_model_open (the mapping, not read in: mapped_file_set_populate(0)), the header, Config,
  MoEConfig, the context as the KV sizer (or a served model's LoadCtxFn) gives it, and a bare
  RunState (max_seq_len, kv_type); no weights_from_gguf, so no tensor is read, repacked (Q8_0
  16-row, Q4_K x8) or converted. main() sets it for the isolated server before the primary's
  load, which covers its served-model shells (served_shell_load) too. The server also skips
  what only the engine process uses: the draft model (it keeps the name), the --prm judge,
  --expert-stream's cache, and the --remote-layers workers' connection. Encoders and
  rerankers stay whole (rerank.c, systemone.c and embeddings.c read their heads in the
  server), as does a native ternary .bin model.
- Why: the server held a second copy of every model it served: 2.08 GB of anonymous memory
  for SmolLM2-1.7B Q8_0 on a c7i.4xlarge (VNNI 16-row repack), 878 MB for Qwen3-0.9B-A0.6B
  Q4_K_M, and spent 13 s on it before it started the engine process; a run-time load ran the
  load twice in series (25.7 s). After: 15 MB and 27 MB, the engine process started 62 ms and
  120 ms after the server, /health at 12.0 s instead of 25.6 s (1.2 s instead of 2.9 s), and a
  run-time load of the 1.7B in 12.2 s (MoE 1.3 s instead of 2.9 s). Row 2-39 (the shell's
  repack) is the same change for served models. Every server path that reads weights was
  found first (notes: the census) and is the engine process's or reads an encoder's or
  reranker's head, which stays loaded.
- Affected: src/cli/model_load.c, include/cli/model_load.h, src/cli/main.c,
  docs/design/engine-process.md, docs/WEBUI_GUIDE.md, CHANGELOG.md.

### 2026-12-24: /ready follows a silent engine process (wip/w9-iso3, row 2-41)

- What: the engine link marks its child silent (EngineLink.child_silent) when the child has
  said hello and sent nothing for silence_ns, checked on each turn of the link's loop, whose
  receive now also waits until that deadline; any message from the child clears it, and so
  does its death. /ready (not /load, not the request paths) is 503 while it is set. The
  deadline is ENGINE_SILENCE_NS, 10 s; DAVROS_TEST_SILENCE_MS sets it for tests.
- Why: a crashed engine process that dumps core keeps its end of the channel open until the
  core is written (an eofprobe on arnold: EOF and reap both at abort+1.274 s with cores,
  +0.134 s without), so the link's DOWN, the only death signal it has, came 66-126 s after an
  abort there and /ready said 200 meanwhile (row 2-38). The child sends a snapshot at least
  once a second; the longest gap measured on a c7i.4xlarge was 1006 ms, through run-time
  loads of SmolLM2-1.7B Q8_0 (26 s, 16-row repack) and Qwen3-0.9B-A0.6B Q4_K_M (x8), a load
  replayed after a crash, 300 kB-3 MB prompts and four long prompts at --parallel 4. A
  death signal before the core write is libxtc report 63.
- Affected: src/engine/engine_link.c, include/engine/engine_link.h, src/api/http_server.c,
  tests/e2e_engine_process.sh, docs/design/engine-process.md, docs/WEBUI_GUIDE.md,
  CHANGELOG.md.

### 2026-12-24: the engine link answers every call between an engine-process death and its successor's hello (wip/w9-iso3, row 2-40)

- What: link_call() no longer returns NULL on its own while no engine process said hello; it
  sends every call to the link (a state call first waits out a restart of the link proc, within
  its timeout), and link_handle() (on_call()) answers each: forwarded to a child that said
  hello, else at once. An unload is done by the replay list alone (replay_keep, so the next
  child loads the replayed state without it, or unloads a startup one) and answers "+"; any
  other call gets LINK_TEXT_NONE (NULL to the caller). An unload in flight when the child dies
  is done the same way (calls_end(), also in recover() for a killed link). A LoRA load that no
  engine process answered is a 503 with Retry-After 1 (engine_restarted), not a 500.
  DAVROS_TEST_HELLO_MS holds the engine process's hello for tests.
- Why: master dropped a call with no hello silently, so a caller that raced a death waited its
  whole timeout (60 s for an unload); and link_call() answered NULL at once while no child
  served, so an unload in that gap (a LoRA unload, or the registry's unload of an evicted
  served model) was lost: the next child replayed the adapter or model the server had dropped
  (the next load of the adapter: 500, already loaded). tests/e2e_engine_process.sh 'loragap':
  in the gap an unload answers 200 and a load 503 + Retry-After at once, then both load. Plants
  on a c7i: the link's silent drop fails both checks (unload 500 after 60008 ms); the
  caller-side check, and master's src, fail both (unload 500, alpha reloads 500).
- Affected: src/engine/engine_link.c, include/engine/engine_link.h, src/api/engine_child.c,
  src/api/lora_endpoint.c, src/api/http_server.c, tests/e2e_engine_process.sh, CHANGELOG.md.

### 2026-12-24: the CUDA MoE split polls for a segment's end (wip/w9-splitdec, row 5-305)

- What: queue_step's split loop waits for each segment through seg_wait: cudaEventQuery for up
  to CU_SEG_POLL_NS (500 us), then the end event's blocking sync (ev_end is
  cudaEventBlockingSync). cu_model_seg_polled counts the segments the poll saw end.
- Why: a decode step hands its rows to the host once per CPU layer (40 for Qwen3.6-35B-A3B),
  and waking from the blocking sync took about 19 us of each 440 us hand-off (thor nsys,
  c1). The device thread is the host pool's dispatching thread and idles while a segment
  runs, so the poll takes no CPU from the experts (simd pool 14.06 vs 14.08 cores).
- Caveats: the device thread uses 0.94 cores instead of 0.82-0.89 while the split decodes.
  A segment longer than 500 us (a long prompt step's) still sleeps.
- Affected: src/cuda/cu_model.c, include/cuda/cu_model.h, tests/test_cu_model.c (part 14).
### 2026-12-24: matmul_cm clamps its activations as vec4 (wip/w9-gpuvk5, master test failure)

- What: matmul_cm.comp's As loads clamp each vec4 of activations to +-65504 once, then convert
  its elements to f16, instead of clamping each element inside the conversion.
- Why: since c22fdd357 (the clamp), test_vk_ops dies with SIGSEGV on NVIDIA A10Gs with driver
  620.70.10: 20 of 20 runs on one g5.xlarge, 4 of 17 and later 8 of 8 on another. The crashing
  thread is the driver's own background compile (started by libnvidia-eglcore; in
  libnvidia-gpucomp under libnvidia-glvkspirv `_nv002nvvm`), after vkCreateComputePipelines
  has returned and while the test goes on with other work. davros creates every pipeline from
  one thread, so a lock around pipeline creation would not help. The parent of c22fdd357 ran 6
  of 6 there, c22fdd357 and every later Vulkan commit crashed 6 of 6.
- Trigger, on master's tree, 8 runs each: master crashed 8; without the shader's clamp 0 (the
  two planted 1e5 checks fail, as they should); without the test's planted 1e5 block 8;
  DAVROS_VK_IDOT=0 (no matvec_q8, no matmul_kq_cm) 8; DAVROS_VK_NO_COOPMAT=1 (no matmul_cm) 0.
  So it is the shader text, not the test's values.
- Forms (8 runs each, then 20 on each of two instances for the clean ones, master in the same
  rounds crashing 4 of 4 on each): float16_t(clamp(x[e])) per element (master) 8 of 8;
  float16_t(min(max(x[e]))) 7 of 8; f16vec4(clamp(vec4)) 8 of 8; clamp(vec4) then
  float16_t(x[e]) 0 of 8, 0 of 20, 0 of 20 (this change); float16_t(x[e]) with an infinite
  result set to +-65504 0 of 8, 0 of 20, 0 of 20 (more instructions, not taken).
- Bits: matmul_cm's outputs equal master's byte for byte on the A10G (both tiles, F32 and F16
  weights, inputs at and past 65504). llvmpipe and the UHD 630 have no cooperative matrices and
  build no matmul_cm, so nothing changes there.
- Affected: src/gpu/shaders/matmul_cm.comp only.

### 2026-12-24: test_ov_graph's module link builds on illumos (wip/w9-plat9, row 4-48)

- What: the Makefile rule for build/ov/ov_graph_defs.so (the OpenVINO graph builder linked as
  the module links it, for test_ov_graph) passes $(OS_DEFS) like every other compile.
- Why: src/ov/ov_cache.c calls utimensat() with AT_FDCWD and reads st_mtim.tv_nsec, which
  illumos's headers show only with __EXTENSIONS__ once _POSIX_C_SOURCE is set, so `gmake test`
  stopped there on illumos since row 5-50. The plant (master's command line on lixi, gcc 15.3)
  fails with those three errors; the fixed one links. clang 23 on illumos and clang 19 on
  FreeBSD compile both.
- Affected: Makefile (CMakeLists.txt has no such rule).

### 2026-12-22: the GPU part's KV in blocks (wip/w9-gpupaged, row 3-13)

- What: DV_ABI_PAGED_KV (DvPartSpec.kv_blocks, DvStep.table, the kv_blocks op). Every Vulkan and
  CUDA part keeps its KV in 16-position blocks laid out as today's slot region with max_seq 16;
  a part made without kv_blocks uses the fixed table (slot s's block s x max_blocks + p / 16).
  The kernels that read or write KV (kv_store, attn, attn_gqa, attn_rows, attn_sel; CUDA's
  kv_store, attn_kernel, attn_rows_kernel, attn_sel_kernel) look the block up through the step's
  tables (stage_tables: a row-relative offset per row, then entries), per position, except that
  CUDA's decode attn_kernel reads a 32-position tile's two block ids once a tile, a tile ahead
  (a lookup per position cost 2.5 % of a c1 decode step on thor). Absorbed MLA (attn_mla.comp,
  attn_mla_kernel) reads its one latent row a position, K and V at once, from each block. The
  batch core pages with parts (batch_core_paged) on a pool with no storage (KvPoolSpec.
  no_storage), sized by the fewest blocks any part holds and bounded by cfg->seq_len; the CPU
  part keeps a KvPool over its layers and attaches each row's state to its table. The planner
  counts a paged part's KV as kv_floor (one context, and 256 positions a request) and gives the
  part what its room leaves (kv_blocks_for). The block prefix cache registers after each parts
  step. A hit never reuses past n_known - min_tail (reuse_limit), so no step row writes a
  registered block (batch_core_cached_writes counts any). On parts that all have the
  kv_block_copy op (CPU, Vulkan, CUDA), a match that ends inside a block takes the slot's own
  last partial block back when the chain still leads to it (Slot.tail_*, kept at the free
  list's back by kv_pool_unref_last), else a fresh block that every part fills with a copy of
  the registered block's rows (Slot.cow_*, before the job's first step on the part), so the
  reuse count is the per-slot server's. The device draft's context step (cu_model_draft_ctx)
  stages its fixed table into tbl_d.
- Why: a device part reserved n_slots x max_seq of KV per layer at start, which cost GPU layers
  in a split and context in a whole-GPU server.
- Caveats: data mode, --kv-disk-dir (kv_read / kv_write name slots), tensor-parallel parts, Mamba and Nemotron-H keep the fixed table;
  so does auto with a whole-fitting model and --parallel > 1 (plan_fit may pick data after the
  part exists). Qwen4's indexer keys stay per slot. A prefill device's job and a disk fetch
  reuse whole blocks only. The device draft's KV stays per slot (row 3-141).
- Affected: include/backend/backend.h, src/engine/batch_core.c, src/kv_cache/kv_pool.c,
  src/backend/cpu_backend.c, src/gpu/ (vk_model.c, vk_backend.c, shaders), src/cuda/,
  src/cli/device_setup.c, src/api/http_server.c, docs/design/gpu-paged-kv.md, tests.

### 2026-12-24: CUDA decode steps keep MoE experts on the 8-bit GEMV by entries per expert (wip/w9-cudaq4, rows 5-302, 3-139)

- What: record_moe_experts, cu_model_same_kernel_rows and the part's kernel list switch a decode
  step's routed experts from cu_moe_gemv_kq8 to cu_moe_gemm at moe_gemm_from()'s rows:
  cu_moe_gemm_from(ne, top_k, kq8), 4 x ne / top_k + 1 for K-quant experts on 8-bit activations
  (CU_MOE_KQ8_ENTRIES 4: an expert's entries on average), else CU_MOE_GEMM_ROWS (8) as before.
  cu_moe_gemv_kq8 groups an expert's entries at most 8 at a time (no groups of 16). The test
  hook cu_model_set_q8_activations drops the part's graphs on a change. df_process queues no
  DFlash context rows for a session whose request has spec_tokens 0.
- Why: at 16 rows of Qwen3-Coder-30B-A3B an expert gets about one entry and cu_moe_gemm's
  32-entry tiles ran nearly empty (18.6 of a 28.6 ms step under nsys on thor's RTX PRO 4000;
  llama.cpp 10.1). Per layer (sh/ffnbench.cu, random picks): 16 rows 0.51 ms on the GEMV against
  1.08, 64 rows 0.87 against 1.60, 128 rows 1.43 against 1.70; with skewed picks the GEMM wins
  from about 4 entries an expert. Groups of 16 lost to groups of 8 at every row count tried.
  The graph hook: test_cu_model part 18's 8-bit pass replayed its F32 pass's graphs, so the 8-bit
  expert GEMV's batch invariance was never checked there. The context rows: a request that does
  not draft never asks for a block, so its context was never read.
- Bits: a bit-changing kernel switch under 3-29 keyed by (device, weight type, rows, role): rows
  x top_k / experts is a function of the rows for a given model. Decode steps of 8 to 64
  (Coder) or 128 (Qwen4) rows leave the F16 GEMM for the GEMV, whose entries have a 1-row
  step's bits. KL (40 x 512 chat-wrapped, llama.cpp v1.1.1 CPU no-repack bases, kl_divergence
  --device cuda --rows 16): Coder 0.007784 -> 0.006360 (paired -1.4e-3 [-4.8e-3, +4.5e-4]),
  Qwen4 0.053100 -> 0.054957 (+1.9e-3 [-1.1e-3, +4.7e-3]); no difference resolved.
- Affected: include/cuda/cu_kernels.h, include/cuda/cu_model.h, src/cuda/cu_kernels.cu,
  src/cuda/cu_model.c, src/engine/batch_core.c, tests/test_cu_ops.c, tests/test_cu_model.c,
  tests/test_gguf_loader_checks.c.

### 2026-12-24: an isolated server gives an evicted model's repacked rows back (wip/w9-iso2, row 1-90)

- What: served_model_unload()'s --isolate-engine branch calls malloc_trim(0) after it frees the
  server's shell of the model, as served_models_collect() does for an in-process model.
- Why: the shell loads the model as in process, so on an AVX-512 VNNI host it repacks its Q8_0
  projections (210 and 168 for the two SmolLM2 files of e2e_models), and glibc kept each freed
  copy in the loading thread's arena. On a dilbert c7i the parent's RSS grew from 2.53 to 6.58
  GB over e2e_models' 20 swaps; the KV sizer then read the lower free RAM and cut the 21st load
  of 'first' to a 1024-token context (180 MiB of KV instead of 1440), so both models fit the
  one-model budget, nothing was evicted, and 'second' stayed mapped ("evicted model: mappings
  1"). The parent's mapping is unmapped on eviction; the eviction did not happen. arnold (AVX2)
  does not repack Q8_0 and passed. The shell's repack itself is row 2-20's.
- Affected: src/api/served_model.c.

### 2026-12-24: --serve-model models follow an engine-process restart (wip/w9-iso2, row 2-38)

- What: served_models_link() gives each --serve-model shell the app registry (sh.reg), as
  set_engine() does for a run-time load, so a request queued on it when the engine process ends
  follows the restart (engine_wait_restart() finds the next link by name). A run-time load that
  the engine process never answered (the call ended with the process) is MODEL_LOAD_RETRY, a
  503, not 422. tests/e2e_models.sh's crash checks run with ulimit -c 0, and a new check stops
  the engine process (SIGSTOP), sends requests for both served models and a load, then kills it.
- Why: without sh.reg, engine_wait_restart() returned at once for 'second', which answered 503
  "the engine went down and none came back" while 'third' (a run-time load) followed. That shows
  only when a request reaches the dying process: on arnold systemd-coredump kept the aborted
  child 66-126 s, /ready stayed 200 until the link saw its end, and the check's requests landed
  in that window; with ulimit -c 0 master passes 37/0 there. The same window made the later
  on-demand load of 'second' a call to a dead process (422).
- Affected: src/api/served_model.c, tests/e2e_models.sh, CHANGELOG.md.

### 2026-12-24: the 8-bit expert GEMV puts several weight rows on a warp for short rows (row 5-301)

- What: gemv_kq8_body takes G lane groups (template parameter, default 1); cu_moe_gemv_kq8's
  launcher picks G 4 for rows of at most two super-blocks and 2 for at most four, when R x WR
  leaves room in the warp's value array. A lane does what lane L % (32 / G) did at G 1 and holds +0
  for the other groups' rows, so q8_reduce_rows gives the same bits.
- Why: an expert's down projection is as wide as its hidden layer (512 on Qwen4 and Qwen3.6: two
  super-blocks), so 24 of 32 lanes sat idle; at four rows the GEMV took 58.6 us alone, 23.1 now.
- Affected: src/cuda/cu_kernels.cu, tests/test_cu_ops.c.
### 2026-12-24: Q5_K routed experts on Vulkan (row 5-300)

- What: expert_type maps GGUF Q5_K to WT_Q5K (GGUF blocks unchanged, as the dense Q5_K native form
  stores them) and expert_kq counts it; kquant.glsl's kq_load16, which moe_mm and moe_mv read
  every K-quant expert through, reads Q5_K as Q4_K with the fifth bits on top.
- Why: the same Qwen3.6-35B-A3B UD-Q4_K_M down experts; vk_model_supported refused them.
- Affected: src/gpu/shaders/kquant.glsl, src/gpu/vk_model.c, tests/test_vk_ops.c,
  tests/test_vk_model.c.

### 2026-12-24: Q5_K routed experts on CUDA (row 5-300)

- What: CU_WT_Q5K (10), the GGUF Q5_K blocks unchanged on the device. load16 reads its fifth bits
  over Q4_K's nibbles (the F32 GEMV, cu_moe_gemv and the tensor-core cu_moe_gemm/cu_kq_gemm);
  kq_quarter<5> (q5k_fifth) does the same for the 8-bit GEMVs (cu_gemv_kq8, cu_moe_gemv_kq8), so
  record_moe's decode rows take kq8 as Q4_K and Q6_K experts do. expert_type, expert_loader_type,
  plain_bytes, expert_kq and cu_wt_name know it; moe_unsupported takes it on 256-wide inputs.
- Why: unsloth's Qwen3.6-35B-A3B UD-Q4_K_M keeps its down experts in Q5_K (37 of 40 layers), so
  only the MoE split ran it. Converting them to Q8_0 at upload would need 25.3 GB, more than the
  24 GB card; in their own blocks the whole model takes 23.1 GB.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  tests/test_cu_ops.c, tests/test_cu_model.c.

### 2026-12-24: F32 Gated DeltaNet alpha and beta on CUDA (row 5-300)

- What: q35_unsupported takes F32 ssm_alpha and ssm_beta; upload_linear stores them as they are
  (upload_tail_w), part_layout counts them so (tail_bytes), record_linear runs them on the F32
  GEMV (tail_mm), and layer_ws leaves them out of the projection kernels' lists (no F16 copy, no
  cuBLAS plan). mm_reads_xh and mm_f32_rows treat an F32 weight as a GEMV of every row, so
  norm_rows writes the F32 rows those two read.
- Why: llama.cpp's llama-quantize keeps those two tensors in F32 (unsloth's Qwen3.6-35B-A3B
  UD-Q4_K_M, the owner's daily model, and bartowski's Qwen3.5 quants), so CUDA refused them.
- Affected: src/cuda/cu_model.c, tests/test_cu_model.c.
### 2026-12-23: e2e_models reads the spec counters once they hold still (wip/w9-small6, row 1-88)

- What: tests/e2e_models.sh's settled() reads a counter until two reads 0.5 s apart agree (at
  most 4 s); the served-draft, draft-model and end-first checks read davros_spec_proposed_total
  and davros_spec_accepted_total through it.
- Why: under --isolate-engine the parent's /metrics reads the engine process's last snapshot,
  sent every 100 ms while it holds work (EP_SNAPSHOT_NS), so a read right after a reply can miss
  that reply's last step. The end-first check read r0 right after the drafted free_text reply:
  w9-small5's 'accepted 15 -> 16' (1 in 6) is that reply's last accept arriving between r0 and
  r1. A probe of 30 drafted replies, each followed by an immediate read and one 0.3 s later
  (dilbert c7i): 1 of 30 differ isolated, 0 of 30 in process.
- Affected: tests/e2e_models.sh.

### 2026-12-23: test_cu_model's CPU reference runs routed experts on F32 activations (wip/w9-small6, row 1-84)

- What: cpu_weights' reference (experts_to_f32) holds every routed expert as an F32 copy, its
  types GGUF_TYPE_F32, when the model has quantized experts, as test_vk_model's cpu_weights does.
- Why: the CPU's fused expert executor dots Q8_0, Q5 and K-quant experts on 8-bit activations,
  while moe_split and moe_device run the device part with q8_act off (F32 activations), so the
  reference measured the activations' rounding: GigaChat3.1-10B-A1.8B Q8_0 failed part 18's
  clear-row argmax on that alone (w9-gpufam6).
- Cost and guard: the copies are 4 bytes a weight (37.7 GB for GigaChat3.1's 9.4 B expert
  weights). f32_experts_fit makes them only when 1.5x their bytes are free (tn_get_free_ram);
  otherwise the parts that compare a MoE model's rows with the CPU (part 18's rows, parts 21 and
  22, taps) skip and print the bytes and the free memory, and the device-only checks still run.
  The MoE split's rows compare against the CPU's own experts (cpu_weights_host_experts), since
  the split's host layers run them as the server does.
- Tests: thor (RTX PRO 4000, sm_120), GigaChat3.1 Q8_0: master 282/284 (part 18's clear-row
  argmax 4 of 5, median 2.66e-2; taps fail), this test passes (median 5.12e-4, argmax 8/8);
  Qwen3-0.9B-A0.6B Q4_K_M master 288/289 (taps), this one passes. A plant that skips the copies
  fails part 18 on GigaChat; one that reads 16 GB free skips with the reason.
- Affected: tests/test_cu_model.c.

### 2026-12-23: --isolate-engine on Windows (row 2-17)

- What: engine_child_supported() and the Windows refusal are gone; the engine process's
  setvbuf passes BUFSIZ (the MSVC CRT fastfails on a size of 0 with a buffered mode, which ended
  every Windows engine process with exit 9 before its hello). e2e_engine_process runs under Git
  Bash: engine processes by the logged pid and tasklist, command line and working set from
  PowerShell, the crash-dump checks skipped where libxtc has no crash handler, and a segv whose
  child dies before its STARTED (two deaths, "died twice") accepted when the log shows one job
  armed in both children.
- Why: libxtc v2026.12.21 fixed report 50 (a Windows parent got a live child's messages only at
  its exit). Option B already put the whole engine in the child, so nothing else was POSIX-only.
- Affected: src/api/engine_child.c, include/api/engine_child.h, src/cli/main.c,
  tests/e2e_engine_process.sh, docs/design/engine-process.md.

### 2026-12-23: the Windows update check spawns curl through libxtc (row 4-11)

- What: on Windows curl_fetch runs System32\curl.exe through xtc_osproc_spawn (with
  xtc_osproc_opts_t.no_window, so CREATE_NO_WINDOW) and xtc_osproc_wait instead of its own
  CreateProcessA, STARTUPINFOEX handle list and pipe. curl writes the body to an xtc_fs_mkstemp
  file (-o), read back with davros_file_read and unlinked. POSIX keeps posix_spawnp and the pipe.
- Why: ROADMAP 4.3 (process spawn through libxtc on Windows); libxtc 25.6 added xtc_osproc's
  argv path there, with the same three-handle inheritance list davros built by hand, and
  v2026.12.21 added no_window (davros's report 49). xtc_osproc has no stdio redirect, so a file
  replaces the pipe; -S is dropped so curl writes nothing to the server's stderr, which the child
  now shares.
- Not changed: POSIX. Off a loop fiber (update_check runs on xtc_blocking_run's thread)
  xtc_osproc_wait's POSIX poll falls back to xtc_proc_sleep, which returns at once off a proc, so
  a POSIX move needs a probe first.
- Tests: test_update_check's Windows cases: an unreachable --update-api gives status error in
  about 2 s and leaves no temp file; test_curl_no_window starts the test binary DETACHED_PROCESS
  to run a check and counts the windows its curl.exe and curl's conhost.exe own (0).
- Affected: src/update/update_check.c, tests/test_update_check.c.

### 2026-12-23: the Q8_0 16-row form under the x8 experts' KV rule (wip/w9-small6, row 5-289)

- What: weights_gguf_r16_realize calls ex8_kv_ok (now taking the copies' freed mapped bytes and a
  RepackName for its [GGUF] lines) in place of its own test, which kept GGUF rows on any change of
  select_kv_strategy()'s tier or context. r16_freed measures what dropping the projections' pages
  takes off loader_mapped_bytes (dense tensors count as the 2 MiB granules they touch, so a sum of
  their sizes would overcount); ex8_need returns the experts' share-weighted bytes in its place.
- Why: the two repacks gave different answers to one question (row 5-255's rule, ruled
  2026-12-22): the strict test refused a Full F32 to Quantized I8 tier change at the same context,
  and a RAM-bound cut of a context of hundreds of thousands of tokens, while it ignored the
  --parallel pool.
- Tests: test_gguf_loader_checks' test_r16_kv_rule (a dense Q8_0 fixture, D 256, trained for
  65536, through ex8_load): the tier case, the sliding-window case, an explicit --ctx-size, the
  floor from both sides, the --parallel 4 pool with and without --ctx-size, and the deferred realize;
  the [GGUF] line's prediction equals the sizing after the load. r16_tier_child (the 1024 -> 512
  window) still keeps rows. Plants on the c7i (8488C): the old strict test fails 8 cases, the
  deferred refusal skipped fails its case, a summed freed count fails 5.
- Affected: src/core/gguf_loader.c, tests/test_gguf_loader_checks.c, CHANGELOG.md.

### 2026-12-23: the scratch-kept checks run without ASan's fake stack (wip/w9-small6, row 1-82)

- What: test_q4k_batch_tokens and test_q6k_matmul define __asan_default_options() as
  "detect_stack_use_after_return=0" (on Linux, where their test_tokens_scratch_kept() counts
  minor faults); the bound stays 32.
- Why: on meh (Xeon E5-2697 v2, AVX only) the Q6_K check took 44-57 faults on the third call
  under make test's gcc ASan build, 0 with detect_stack_use_after_return=0, still 46-57 with
  quarantine_size_mb=0; a release build keeps its scratch (0 faults, w9-small5's probe). ASan's
  fake stack gives each call of a function with addressable locals a frame in a per-thread
  region, so the scalar kernels' many small calls fault in new pages each GEMM. The Q4_K check
  took 1-3 there. Skipping the check under ASan would leave it to release builds no target runs.
- Tests: meh gcc 14 ASan, master's binaries: q6k 51/44/51 faults by default, 0/0/0 with the
  option (meh-out/a1.log); with the change, both binaries pass under make test's flags.
- Affected: tests/test_q4k_batch_tokens.c, tests/test_q6k_matmul.c.

### 2026-12-23: master builds on Windows again (MSVC, clang-cl)

- What: api_engine_state_call (engine_child.c) waits for its proc's answer on an xtc_notify with a
  bounded xtc_notify_wait, on xtc_clock_mono, instead of a pthread condvar with a CLOCK_MONOTONIC
  condattr; StateCall's done and refs are atomics. api_job_refs's thread-local payload is
  TN_THREAD_LOCAL, not `__thread`.
- Why: option B (b82913901, 2026-12-22) broke both Windows compilers: libxtc's Windows pthread
  shim has no pthread_condattr_setclock, clock_gettime or CLOCK_MONOTONIC, and MSVC has no
  `__thread`. No Windows build ran between that merge and 2026-12-23.
- Affected: src/api/engine_child.c, src/api/http_server.c.

### 2026-12-23: A DFlash draft on its target's CUDA part (wip/w9-dflash-3134, row 3-134)

- What: cu_model_draft_create puts a DFlash draft on the part that holds the whole model: a
  CuModel of its own (model_create on the part's device and stream, F16 KV for the part's slots and
  positions, no prompt run kernel) whose head is the part's (cls lent: no second copy of the
  0.8 GB head; the embedding stays the host's), made after the part's F16 copies, which leave
  its bytes free (made before them, it took the model's copies and the defaults lost 1.5%). cu_model_draft_ctx is dflash_inject on the device:
  the kept rows' taps gathered from the step-order half of tap_d, fc, its norm, each draft layer's
  K and V (K normed and rotated) into the draft's KV. cu_model_draft_block is dflash_propose's
  block pass: the block rows through the stack (graphed, keyed by shape) with every row's
  attention ending at its block's last position (a non-causal block; RoPE and KV at the true
  positions), the part's head and the device argmax, one D2H of the ids. BF16 weights convert to
  F16 at upload, a value past F16's range saturated and counted (dv_bf16_to_f16 returns the count;
  z-lab's Qwen3-4B draft has none). ABI DV_ABI_DEVICE_DRAFT: draft_create, draft_bytes, draft_ctx,
  draft_block (CUDA; CPU and Vulkan NULL). batch_core: BatchCoreOptions.draft_on_part sends
  df_process's context rows to draft_ctx right after the step (tap_d is the next step's) and
  df_propose's blocks to draft_block; the slots keep no draft state. device_setup: draft_room takes
  draft_bytes out of the room the context is fitted to when the GPU part holds the whole model;
  with --ctx-size and --parallel both given and no longer fitting, the draft stays on the CPU with
  the reason (ApiContext.draft_why, /v1/config's spec_note); draft_create after placement.
- Why: beside a GPU part the CPU draft cost more than it saved (thor opt-in 0.72-0.91x of --spec
  off), while llama.cpp's GPU-resident DFlash draft gave 2.24x at one request.
- Tests: test_cu_model part 24 (thor, sm_120, Qwen3-4B Q8_0 + z-lab bf16): draft KV vs
  dflash_inject 9.75e-04, block logits vs dflash_propose 1.32e-02 (tolerance 2e-2), argmax 12 of 12
  rows whose top two differ by more than 1%, a planted BF16 70144 saturated and counted. Plants:
  context without K's norm (KV 4.87), a causal block (logits 1.30), the old BF16 conversion (count
  0). test_gguf_loader_checks run 5: the batch core with draft_on_part over a CPU part whose module
  runs the draft ops on its own states gives the text without drafts and keeps drafts; plants
  ctx_flush without draft_ctx (0 context rows) and part_hidden_rows on the CPU path both fail.
  e2e_gpu_spec E2E_DEVICE_DRAFT=1: the load line and the note say the draft is on the device.
- Measured (thor RTX PRO 4000, Qwen3-4B Q8_0 + z-lab DFlash bf16, --parallel 16, ctx 4096,
  256 in / 128 out, 16 requests a level; A/A of --spec off 0.2/0.4/0.6% at c1/c4/c16; medians of 6
  rotated rounds): defaults (requests as sent) 1.001/1.000/1.001x of --spec off; opt-in 2.10x,
  1.54x, 0.98x (at c16 the policy's depth is 0.01: the context pass of every step still runs). The
  draft takes 2.7 GB of the GPU. The default stays opt-in: c16 is below 1.0x.
- Not yet: Vulkan (no host with cooperative matrices); the draft's KV in the paged blocks of row
  3-13; c16's cost (skip the context pass of a slot the policy will not draft for).

### 2026-12-23: MXFP4 experts' multi-use row dot (row 5-256)

- What: tn_dot_mxfp4_q8_0_multi (mxfp4_dot.c; EVEX VNNI, VEX VNNI and AVX2 forms) decodes a row's
  MXFP4 codes once a block and runs each use's eight lane sums and FMAs in the row dot's order, four
  uses a register pass. moe_experts takes it in phase 1 (gate and up, both MXFP4) and phase 2 (the
  down rows) for an expert with two or more uses; the uses' Q8_0 vectors in use_of order (x0_of,
  h0_of) beside the Q8K ones.
- Why: GPT-OSS-20B's CPU prompt was 0.71x llama.cpp's on thor, 87% of it in the MXFP4 experts' row
  dots, one decode a use (row 5-256's profile, floki).
- Bits: unchanged (each use's arithmetic is the row dot's; all-logits equal master on thor and
  arnold, chunk 1 and 32).
- Measured: thor, 48 threads, 6 rounds: pp256 177.9 -> 242.4 tok/s (A/A 1.000), pp512 172.9 ->
  231.5; tg64 20.7 both; llama.cpp CPU 249.4 / 254.3 / 19.8.
- Tests: test_moe_experts: the multi-use dot gives each use the row dot's bits at 1 to 9 uses, both
  forms; a GPT-OSS 3-row step gives each row the bits it has alone. A plant (the multi-use FMA as a
  multiply and an add) fails both.
- Affected: src/transformer/mxfp4_dot.c, include/transformer/mxfp4_dot.h,
  src/transformer/moe_experts.c, tests/test_moe_experts.c, CHANGELOG.md.

### 2026-12-23: CUDA prompt and decode kernels, same bits (wip/w9-cudaprompt, rows 5-276, 5-244)

- What: cu_moe_gemm's kq_gemm_kernel takes KQ_EXPERT_WR = 2 tiles of 16 weight rows a block and
  loads the next K step into registers before the current step's MMAs (the plain and trellis
  GEMMs get the prefetch at WR 1); rmsnorm_kernel keeps four loads in flight a thread and
  rope_kernel spreads a row over several blocks; the Gated DeltaNet scan (q35_scan_kernel) runs a
  block per (v-head, slot) with two barriers a row, the old kernel kept as cu_q35_delta_ref.
- Why: on thor's RTX PRO 4000 (sm_120) nsys put the routed experts' prompt GEMM at 36% of a
  Qwen3-Coder c16 run (L2-bound: every 16-row block reread its entries' activations), Gemma 4
  31B's 245 norms a token at 12 us each, and Qwen4's prompt scan at 640 us a layer (llama.cpp's
  chunked scan 97 us). Every change keeps each sum's order, so the logits are master's bit for
  bit (tools/kl_divergence --save on three models, byte-identical). Then (2026-12-23) the
  short conv's prompt rows in parallel (q35_conv_rows_kernel from 8 rows, cu_q35_conv_ref the
  old kernel): Qwen4's prompt conv 229 -> 71 us a layer, same bits.
- Tests: test_cu_ops part 7 (cu_moe_gemm entries = cu_kq_gemm's row bits), part 8 (cu_rmsnorm
  against a host model of its order, a row where pairing the squares changes the sum), part 9
  (the scan against cu_q35_delta_ref on three slots, outputs and states).
- Left: the chunked scan (an FP32 form gained 5% and moved bits: parked), Qwen4's F32 GEMVs,
  the decode attention of row 5-247 (attn_kernel, coordinated with the paged-KV stream).
- Affected: src/cuda/cu_kernels.cu, src/cuda/cu_model.c, include/cuda/cu_kernels.h,
  tests/test_cu_ops.c.

### 2026-12-23: a prompt-cache hit on device parts leaves two prompt rows (wip/w9-small5, row 5-290)

- What: GenSession.min_tail (the fewest prompt rows a cache hit leaves to compute; 0 or 1: the
  last row, as before) is honored by gen_session_start and gen_session_rebind; the batch core sets
  2 when it has device parts. tests/e2e_prompt_cache_device.sh sends a token-id prompt cold, then
  after a request that shared all but its last k tokens (k = 1, 2, 3, 5, 9): the hit must reuse
  n - max(k, 2) tokens; on CUDA the cached reply must be the cold one token for token (a model with
  MoE layers on the device is reported, not required: 5-147's MoE half is open); on Vulkan its
  logprobs must stay within 0.25 of the cold reply's. test_engine's data_prefix_test checks the
  two-row tail on CPU parts.
- Why: a hit that left one row ran it alone, as a decode row on a device part (cu_model.c
  stage_meta: a wanted row without its slot's previous position in the step), on other kernels
  than the cold run's prompt step gave it; the planner's chunk cut already refused that, a cache
  hit did not. Gemma 4 26B's CUDA split (row 5-277) and SmolLM2-1.7B Q4_K_M whole on CUDA changed
  greedy text. Vulkan picks a step's matmul kernels by its row count, so any shorter tail can
  move bits there: accepted under 3-29 (a GPU is invariant within one kernel choice).
- Tests: thor sm_120: e2e Gemma 4 26B split 10/0 and SmolLM2-1.7B whole 10/0; master 9/1 and 8/2
  (the 1.7B's tail-1 reply 0.52 nats off, text changed). arnold llvmpipe: Qwen3-0.9B split and
  SmolLM2-1.7B whole 10/0 (master 9/1 each). test_engine 211/211, plant (min_tail 1) 210/211.
- Affected: include/transformer/gen_session.h, src/transformer/gen_session.c,
  src/engine/batch_core.c, tests/e2e_prompt_cache_device.sh, tests/test_engine.c.

### 2026-12-22: e2e_tools' PERSON schema takes 4 tags (wip/w9-small5, row 5-273)

- What: the tags array of tests/e2e_tools.py's PERSON schema has maxItems 4 (was 3); the comment
  says why. Without a cap Qwen3-0.6B lists tags until max_tokens.
- Why: Gemma 4 26B-A4B on the CPU, CUDA and Vulkan wants a fourth tag after the third; with
  maxItems 3 the schema's last property and additionalProperties false leave it only tail
  tokens, 'ist' (-17.05) just above '"]' (-17.34), so greedy repeated "minimalististist..." to
  max_tokens. The grammar is right (w9-p0ev's probe: it takes '"]', '"]}' and refuses '"],');
  llama.cpp closes the array there, a 0.3-nat difference 17 nats down the tail.
- Tests: arnold CPU, Gemma 4 26B-A4B UD-Q4_K_M, `e2e_tools.sh schema`, --ctx-size 4096
  --parallel 2: master's test 3/2 (the loop, finish length), this one 5/0; `schema tools
  reasoning` on Qwen3-0.6B and Qwen3.5-0.8B 30/0 each.
- Affected: tests/e2e_tools.py.

### 2026-12-22: E2E_KEEP_LOGS, and e2e_models counts a crash request's deaths (wip/w9-small5, row 1-79)

- What: tests/e2e_keep.sh (sourced by e2e_server_io and e2e_models) copies $TMP/server.log to
  $E2E_KEEP_LOGS at each failing check. An engine process that arms DAVROS_TEST_FAULT from a
  job's messages logs "test fault armed by job <id>" (flushed: the fault ends the process).
  e2e_models' isolated crash() counts the deaths its request caused: 1, or 2 when the log shows
  the second child armed by the same job; any other second death fails the restart checks.
- Why: a crash request whose child dies before the parent saw it start is re-admitted to the
  next child (engine-process.md section 3), whose copy of the marked messages arms the fault
  again: two deaths for one request. arnold with 12 busy threads: 2 of 24 crash requests;
  without load 0 of 24. That was the g5 and arnold "restarts 3" (the kept log shows three
  aborts for two requests). e2e_server_io's one failure did not recur in 6 runs.
- Tests: arnold, isolated e2e_models with 8 busy threads: 4 rounds 37/0; the plant (no "armed
  by job" line) fails both crash checks, 35/2. f1 (master's test, 6 rounds): one 36/1 "restarts
  3" with its log kept: three aborts for two crash requests.
- Affected: tests/e2e_keep.sh, tests/e2e_models.sh, tests/e2e_server_io.sh,
  src/api/http_server.c.

### 2026-12-22: TEST_TIMEOUT 3600 on x86 hosts without AVX2 (wip/w9-small5, row 1-78)

- What: the Makefile's TEST_TIMEOUT default is 3600 s where /proc/cpuinfo on an x86_64 host has
  no avx2 flag, 1200 s elsewhere; a TEST_TIMEOUT given on the command line still wins.
- Why: meh (Xeon E5-2697 v2, AVX only) runs the scalar and AVX kernels under ASan:
  test_prefill_dev 1176 s alone at load 1 (w9-engproc: 1215 s, and a timeout at load 16).
  check-eval is not a test binary (matrix.sh's own 1800 s timeout covers it): meh needs 224 s
  and 1748 s for the two SmolLM2 fixtures, which the matrix's single 1800 s call cannot hold.
- Tests: `make -p` on werk and arnold (AVX2) gives 1200, on meh 3600, and TEST_TIMEOUT=0
  overrides it.
- Affected: Makefile, CHANGELOG.md.

### 2026-12-22: kl_divergence steps a device part as the server does (wip/w9-small5, row 1-74)

- What: without --rows, tools/kl_divergence's device part takes 512-row steps
  (DAVROS_PARALLEL_BATCH_GPU_DEFAULT), the CPU and --device host a whole chunk as before; the tool
  prints the part's device bytes. docs/EVAL.md says so.
- Why: the part took max_rows = --ctx, so at --ctx 4096 its scratch and logits were sized for 4096
  rows; Qwen4-35B as the split did not fit floki's 8 GB card where the server does.
- Tests: thor sm_120, Qwen4-35B split 2 x 4096: master peak 12330 MiB, this 7380 MiB (part 7.45
  GB), mean KLD 0.018496 both.
- Affected: tools/kl_divergence.c, docs/EVAL.md.

### 2026-12-22: e2e_moe_split's --parallel 4 starts give a context (wip/w9-small5, row 1-75)

- What: the two-group cache checks start their --cpu-moe --parallel 4 servers with --ctx-size
  4096, and the two "never became ready" failures print the server's last lines.
- Why: on llvmpipe the Qwen3-0.9B server at --parallel 4 and the model's full 40960 positions
  exited at start with "out of device memory (KV cache or scratch)": the part's K and V are one
  buffer each, 28 x 1024 x 40960 x 2 B = 2.35 GB a slot, past the 4 GiB maxBufferSize that
  llvmpipe, the UHD 630 and NVK report, though 60 GB was free. Not a slow start, not a hang.
  The fit that ignores the limit is row 5-283.
- Tests: arnold llvmpipe, master 90860d351's build: Qwen3-0.9B 26/2 with the old test, 28/0
  with this one; TinyMixtral 34/0.
- Affected: tests/e2e_moe_split.sh.

### 2026-12-22: MLA and DeepSeek-V3 routing on Vulkan and CUDA (wip/w9-gpufam6, rows 5-13, 5-10)

- What: absorbed MLA attention on the GPU (record_mla in both modules; attn_mla.comp,
  mla_row.comp, cu_attn_mla, cu_mla_rows): one cache row [latent | k_pe] a position (K = V, one
  KV head, no V cache), q_abs on k_b's per-head stacks, v_b after; DeepSeek-V3 routing
  (selection-only bias, group-limited routing) in moe_route.comp and cu_moe_route, leading dense
  layers per layer; CUDA runs an F32 shared expert (DeepSeek2's loader) on tail_mm, and its
  MoE split streams the selection bias with a host layer's set (CuStLay.psb).
  tools/mktiny_mla.py writes a small DeepSeek-V3-layout GGUF that test_cu_model and
  test_vk_model run as DAVROS_TEST_MLA_MODEL.
- Why: MLA models were refused outright (5-13's list; 5-10's routing). GLM-4.7-Flash and
  GigaChat 3.1 are among the most downloaded refused files (HF top 1000, 2026-12-21).
- Caveats: mla_kq_scale is copied into each module and must stay identical to the CPU's. MLA
  parts refuse KV export (vk_model_kv_*, cu_model_kv_*): the latent row has no canonical K/V
  form yet, so the host keeps no checkpoint of an MLA part. MLA parts refuse LoRA and steering
  (*_model_extras). The fused layout, tensor parallel and, on Vulkan, a selection bias beside
  the MoE split stay refused.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/{attn_mla,mla_row,moe_route,rope,kv_store}.comp,
  src/cuda/cu_model.c, cu_kernels.cu, include/cuda/cu_kernels.h, tests/test_{vk,cu}_{ops,model}.c,
  tools/mktiny_mla.py.

### 2026-12-22: Granite on Vulkan and CUDA (wip/w9-gpufam6, row 5-13)

- What: Granite's residual scale on the attention's and the dense FFN's outputs (the post-norm
  branch of record_attn / record_step on Vulkan, post_norm with no norm on CUDA, after the
  output bias as qwen3moe_attention.c and ffn.c order it) and its logit scale before the final
  soft-cap; both *_supported functions take them. Part 17 / window_sinks plant their sinks in
  units of the model's query scale.
- Why: Granite was refused at start (5-13's list); Granite 4.2 is the second-most downloaded
  refused family (HF top 1000, 2026-12-21).
- Caveats: Granite-MoE (`granitemoe`) stays refused: its experts add to the residual unscaled in
  moe_combine. Tensor parallel refuses the residual scale (post_norm sums on one device).
- Affected: src/gpu/vk_model.c, src/cuda/cu_model.c, tests/test_vk_model.c (parts 17, 23),
  tests/test_cu_model.c (window_sinks, granite_nope_softcap).

### 2026-12-22: the x8 expert repack on all CPUs; decode's x8 down units in phase 2 (wip/w9-cpumoe3, row 5-255)

- What: ex8_realize makes a pool of xtc_ncpus() threads and cuts each slab into its experts' 8-row
  groups (ex8_repack_task; the same bytes whichever thread writes them). moe_experts: when no x8
  unit of the down pass needs the AMX tiles, phase 2's items are 16 output rows and a thread runs
  every x8 expert's down unit for its rows before reducing them (phase2_x8_task), one dispatch.
- Why: the repack was 16.2 s of Qwen4's 19.5 s load on thor; a decode step's x8 down units took
  a dispatch of their own each layer (Qwen4 decode -2.3%).
- Bits: unchanged (all-logits equal before and after, thor and arnold).
- Measured: thor, load Qwen3-Coder 16.07 -> 5.45 s, Qwen4 19.53 -> 5.49 s; decode Qwen4 x8/master
  0.977 -> 0.986, Qwen3-Coder 0.992 -> 0.996; prompt unchanged.
- Affected: src/core/gguf_loader.c, src/transformer/moe_experts.c, CHANGELOG.md.

### 2026-12-22: Q4_K experts in the x8 form on the CPU (wip/w9-cpumoe3, row 5-255)

- What: load_routed_experts records each layer's Q4_K expert slabs (ex8_defer_layer: gate and up
  together, down when it is Q4_K, not a fused gate_up slab) where tn_q4k_x8_has_simd() and the
  fused MoE executor run; weights_gguf_r16_realize repacks them for the CPU's layer ranges
  (ex8_realize: a type slot's slabs all or none, one slab's file pages dropped as its copy is
  made, within R16_ROOM_SHARE of the room) and writes TN_MOE_TYPE_Q4K_X8 into the layer's
  expert type slots. moe_experts runs every use of such an expert on tn_q4k_x8_unit (16-row
  units over all of the expert's uses: AMX tiles from 16 uses, the AVX-512 VNNI unit from 4,
  the AVX2/AVX-VNNI GEMM, the GEMV for one use), the gate and up units in one dispatch and the
  down units in another (x8_task); their down dots land in dd as the GEMM experts' do.
- Why: the routed experts were 61% of a Qwen3-Coder 512-row step on the multi-vector row dot
  (650 GMAC/s on thor); the x8 kernels are faster at every use count (1.04x at one use, 3.8x
  at 64 with AMX, x8bench). Qwen3-Coder pp512 234 -> 335 tok/s, Qwen4 191 -> 234 (thor, 48
  threads, 6/6 rounds); decode -0.7%.
- Bits: a bit-changing switch under 3-29 keyed by device (the ISA tier: x86 with AVX2, as the
  dense x8 repack), like the dense loader's x8. Every use count runs the x8 family, whose
  kernels give the x8 GEMV's bits (q4k_amx.h), so a row's output does not depend on the step.
  KL (40 x 512 chat-wrapped, kl_divergence --device host): Qwen3-Coder 0.006397 against
  master's 0.006074 (llama.cpp no-repack base), 0.006354 against 0.006480 (llama.cpp's own
  repack as the base); Qwen4 0.058968 against 0.052562, and 0.056037 against 0.052385. Paired
  bootstrap: x8 against the repack base is within the CI of master against the no-repack base
  (Qwen4 +0.0035 [-0.0008, +0.0081]). llama.cpp's two kernels differ by 0.0537 on Qwen4. Per
  matrix (x8probe, every layer): x8 and the row dots are equally far from an F64 reference
  (1.68e-2, the Q8K rounding of the rows), 1e-7 from each other.
- Not on: ARM, RISC-V and the scalar tier (row dots); GPU parts and the MoE split (their layers
  never reach the realize); --expert-stream; DAVROS_MOE_FUSED=0.
- KV sizing: the copies are anonymous memory where the file's pages were reclaimable, so the
  sizing after the load gives a smaller context or pool where RAM bounds it (arnold: Qwen3-30B
  in 21 GB 40960 -> 1024; Qwen4 on the host 785327 -> 548769). ex8_kv_ok predicts that sizing
  with and without the copies (select_kv_strategy_w, kv_strategy_budget_tokens_w; the
  --parallel slots from kv_strategy_set_slots) and keeps GGUF rows, with a [GGUF] line, where
  the copies would cut an explicit --ctx-size, a trained context that fits without them, a
  RAM-bound context below max(EX8_CTX_FLOOR 32768, half), a --ctx-size x --parallel pool that
  fits without them, or a pool below half; a deferred realize may cut nothing. The sizing
  tier is no gate (Full F32 and Quantized I8 size one context; the line prints both).
- Tests: test_moe_experts' test_x8_experts (row 0 alone == row 0 in 2-, 8- and 64-row steps,
  bit for bit, on AVX2, AVX-512 VNNI and AMX on thor; x8 == GGUF rows within rel L2 1e-5). A
  plant that runs steps of fewer than 4 rows on the row dot fails it.
  test_gguf_loader_checks' test_x8_experts_kv_rule: each rule's case taken or refused, the
  prediction never above the load's own sizing; a plant of each rule fails its cases.
- Affected: src/core/gguf_loader.c, src/transformer/moe_experts.c, src/transformer/moe_ffn.c,
  src/math/matmul_q4k_x8.c, src/math/kernel_dispatch.c, src/kv_cache/kv_strategy.c,
  src/cli/main.c, include/math/matmul_q4k_x8.h, include/math/kernel_copies.h,
  include/transformer/moe_experts.h, include/kv_cache/kv_strategy.h, tools/bench_pp.c,
  tools/kl_divergence.c, tests/test_moe_experts.c, tests/test_gguf_loader_checks.c,
  CHANGELOG.md.

### 2026-12-22: A device part's hidden rows for DFlash and MTP drafts (wip/w9-dflash, rows 3-113, 5-265)

- What: DvBackendOps set_taps and end_taps (ABI DV_ABI_HIDDEN_ROWS): between steps the host
  names the hidden rows a draft reads (layer-input indices; DV_TAP_HC_OUT, Qwen4's streams after the
  last layer; DV_TAP_NORM_OUT, the final-normed hidden), and after each step end_taps gives every row's
  taps side by side in step order. CPU parts (forward_taps, row_hidden), CUDA (record_tap in
  record_step, graph-captured: set_taps drops the graphs; cu_hc_mean for Qwen4's layer taps;
  a gather to step order, one D2H copy) and Vulkan (record_tap's vk_copy regions into a host-visible
  buffer, hc_elem's new mean mode; set_taps takes a new command-cache generation). batch_core's
  part_taps probes the one part at create (refused over a layer split, routes, the MoE split);
  part_taps_on sets the taps before the first step with a drafting job; stage_collect hands
  end_taps to df_process or mtp_process (part_hidden_rows), whose CPU pass ctx_flush runs while
  the next step is on the device. Beside a GPU part such a draft drafts only for a request with
  "speculative": true (batch_core_drafts_on_request; /v1/config spec off with the note). The spec
  policy times a device step from before plan (Group.t_spec), where the draft's passes run.
- Why: a DFlash draft (3-113) and an MTP layer (5-265) read the model's hidden states, which only a
  CPU step handed back; on a GPU part they drafted nothing. With the draft on the CPU, drafting
  beside a GPU is slower than none in every cell on thor (opt-in 0.72-0.91x of --spec off), so it
  is opt-in until the draft runs on the device (row 3-134); the defaults match --spec off.
- Tests: test_vk_model part 23 and test_cu_model taps_check: two layer taps and the head's tap on the
  device vs the CPU batched forward's (llvmpipe 1.16e-06, RTX Vulkan 1.29e-03, CUDA 6.08e-04 at F32
  activations; CUDA graphed == eager bit for bit), a tap outside the part refused, none set none kept.
  test_batch_core_preempt: an MTP draft on a part with set_taps drafts (its taps the nextn pairing),
  without it or over two parts is refused with the reason. test_gguf_loader_checks:
  dflash_beside_a_part (runs 3 and 4: the pass during the next step, a prompt step's before it,
  no taps or pass for requests that do not draft) and test_dflash_slow_draft_beside_a_part (the
  policy settles at depth 0). e2e_gpu_spec's E2E_HIDDEN_DRAFT leg: default requests spec off with
  the note and the --spec off text; "speculative": true the --spec off text with drafts kept.
- Affected: include/backend/backend.h, src/backend/cpu_backend.c,
  src/cuda/{cu_backend.c,cu_kernels.cu,cu_model.c}, include/cuda/{cu_kernels.h,cu_model.h},
  src/gpu/{vk_backend.c,vk_model.c,shaders/hc_elem.comp}, include/gpu/vk_model.h,
  src/engine/batch_core.c, tests/{test_batch_core_preempt.c,test_cu_model.c,test_vk_model.c,
  e2e_gpu_spec.sh}, CHANGELOG.md, docs/WEBUI_GUIDE.md.

### 2026-12-22: LoRA adapters and steering on Vulkan and CUDA parts (wip/w9-gpufeat, row 5-93)

- What: DvStep.extras ([n] DvRowExtras: each row's adapter and SteerUse, NULL when no row has
  either) and DvBackendOps.step_extras (ABI DV_ABI_STEP_EXTRAS). batch_core's stage_begin fills
  the array from the rows' RunStates; the CPU backend copies it into its part RunStates; the
  Vulkan and CUDA modules keep device copies of the adapters steps used (n_slots entries by
  LoRAWeights.id, LRU) and of the vectors (by address), and per step run LoRA for the targets
  that share an input (q/k/v, o, gate/up, down) as one shrink, t = A x in f32 from the
  projection's f32 input (lora_a.comp, lora_a_kernel: a warp per rank row), and one expand,
  y += scale B t with B kept transposed (lora_b.comp, lora_b_kernel: a thread per output), in
  attention.c's and ffn.c's places, and steer_apply's add/project after each layer, each row
  through its own entry (S-LoRA style: one step mixes adapters). device_setup's extras check
  (every part's step_extras) replaces the "CPU only" refusals; /v1/config
  features.device.lora/steering and parts[i].lora/steering. The CLI's
  --lora and --control-vector with --device are checked after placement, and the one-shot
  device prompt now carries --lora. A served model on a device (--serve-model, --models-dir)
  refuses only what its parts lack (served_place reads its own extras check) and loads the
  control vectors. Under --isolate-engine the engine process runs the parts, and a job's
  adapter and vector cross by name in the JobSpec (option B), so no field was added. CUDA's
  norm_rows and act_mul_h write every row's F32 when a step has adapters (the shrink reads
  F32).
- Why: ROADMAP 5.14 (owner ruling 2026-12-07 (a)): LoRA and steering refused every GPU model.
- Speed (A10G, SmolLM2-135M F16, the public rank-64 Reasoner-V2 adapter, c1 decode): CUDA
  2.08 ms a token without an adapter, 3.72 with it (llama.cpp --lora 1.81 and 4.44); a fused
  one-block-per-row kernel took 8.0 and per-target launches 6.2. A plain request on the
  branch runs as on master (468 tok/s both).
- Tests: test_vk_model part 23 and test_cu_model's row_extras (two seeded adapters on all seven
  targets, a vector, a plain row; each row against the CPU's run, the plain row bit for bit
  against a part without extras, project mode); plants drop the down delta, give every row
  slot 0, skip steering at a layer, or drop 1/dot(d, d): each fails. test_api_info pins the new
  /v1/config fields. e2e_lora.sh and e2e_steering.sh gain E2E_LORA_DEVICE / E2E_STEER_DEVICE
  legs (CPU text, mixed batch, run-time load, a --serve-model model on the device, CLI), and
  e2e_steering takes E2E_SERVER_ARGS for an --isolate-engine run; batch_core sending no extras
  fails all five, the engine process's job reader dropping the names fails 2 + 3 isolated
  checks, and the old served-model refusals fail both --serve-model checks.
- Affected: include/backend/backend.h, src/backend/cpu_backend.c, src/ov/ov_backend.c,
  src/engine/batch_core.c, src/cli/{device_setup,main}.c, include/api/api_server.h,
  src/api/api_info.c, src/gpu/{vk_model,vk_backend}.c, src/gpu/shaders/{lora_a,lora_b,steer}.comp,
  src/cuda/{cu_model,cu_backend}.c, src/cuda/cu_kernels.cu, tests/test_{vk,cu}_model.c,
  tests/test_api_info.c, tests/e2e_{lora,steering}.sh, tools/bench_serve.py, CHANGELOG.md.
  src/api/served_model.c.

### 2026-12-22: DAVROS_POOL_CONTENDED_MS can turn the contended window off (lead)

- What: the SIMD pool passes DAVROS_POOL_CONTENDED_MS to xtc_par's contended_ns as written (ms):
  below 0 off, 0 libxtc's default (a 50 ms lease), above 0 the lease's length. It used to go
  through env_int(), which maps a negative value to davros's default (1000 ms).
- Why: libxtc's report 43 bisect (p177) found that its window-off arms had run at 1 s: since
  libxtc 2.7, 0 means the default lease, so this A/B aid had no way to turn the window off.
- Caveats: the A/B aid only; the default (unset) is unchanged at 1000 ms.
- Affected: src/threading/thread_pool.c.

### 2026-12-22: Vulkan's cooperative-matrix matmul saturates its f16 inputs (wip/w9-gpufam6)

- What: matmul_cm.comp clamps each activation to +-65504 before its f16 conversion, as the CUDA
  module's half_sat (6fcc5aa2c) does; test_vk_ops plants an activation of 1e5 on both tile
  shapes.
- Why: an activation past f16's range became inf and the row's outputs NaN on any
  cooperative-matrix device (A10G: Granite 3.3 with part 17's planted sinks gave NaN logits for
  every row of a 24-row step, the same step without cooperative matrices 1.4e-5 from the CPU).
- Caveats: the clamp changes no finite result. matmul_q8_cm and matmul_kq_cm take 8-bit codes
  and f16 scales of bounded range; attn*.comp keep f32.
- Affected: src/gpu/shaders/matmul_cm.comp, tests/test_vk_ops.c.

### 2026-12-22: the CUDA MoE split's prompt time (wip/w9-splitprof, rows 5-262, 5-269)

- What: a streamed prompt step (record_streamed) now runs each host layer's FFN in two halves
  (st_ffn): the router and its biases go to the device first (st_route), the device routes
  (record_moe_route) and its picks come back (st_pick_h, st_pev), and only the picked experts
  are copied from the staging buffer (st_copy, in runs; the cache's slots gather only picked
  ones) before the experts run (record_moe_experts). Layers with a shared expert stream: the
  shared expert stays resident (upload_shared, counted by shared_pieces in part_layout), and
  Qwen4's layers stream with their mixers around the FFN (st_attn, record_q4_post; the FFN
  reads xb unnormed). The fixed stream count on CUDA is cu_stream_rows_fixed:
  dv_stream_rows_fixed capped at 256 rows (Vulkan keeps the shared rule).
- Why: a streamed step copied every expert of every host layer (12.4 GB a 265-token
  Qwen3-30B-A3B prompt at --n-cpu-moe 34), where llama.cpp copies the used ones; Qwen4 and
  shared-expert models never streamed (all their prompt experts on the CPU), and Qwen4's fixed
  count (512) kept even a streamable model's 265-row chunks on the CPU. Profile and tables:
  /scratch/davros/w9-splitprof/profile.md and report.md.
- Caveats: each streamed host layer now waits for its picks (one device round trip a layer);
  the staging fill still writes every expert, so a host whose fill is the bottleneck (thor:
  ~21 ms a layer) gains less than one whose PCIe copy is (floki: ~34 ms a layer). Real text at
  256+ rows picks most experts, so the copy saving is largest on short chunks and on prompts
  that repeat tokens. The 256 cap comes from probes on two hosts (RTX 3070 Ti Laptop: 256 rows
  for Qwen3-30B-A3B and Qwen4-35B-A3B; RTX PRO 4000: 128).
- Affected: src/cuda/cu_model.c, include/cuda/cu_model.h, tests/test_cu_model.c (part 20's
  moe_streamed_picks, the stream rows check in main, part 20 on shared-expert models).

### 2026-12-22: the engine link on libxtc v2026.12.21 (wip/w9-xtc21-ob, libxtc reports 57, 44, 56)

- What: engine_child.c's channel_send calls xtc_xproc_send / xtc_xproc_parent_send from the
  sender fiber, which parks while the socket is full, instead of running each send on the
  blocking pool (report 57's interim). engine-process.md section 3 says why the link does not
  use xtc_xproc_child_body (a recv_to router beside the supervised body; report 59 drafted),
  and section 10 what v2026.12.21 changed for reports 56 and 44.
- Tests: e2e_engine_process 49/49 (bigframe: 300 kB to 3 MB requests); with libxtc's 57 fix
  reverted, bigframe fails (503s, the server exits 70). Delivery delay on a c7i: every frame
  within 2 ms with libxtc's 44 fix, about half at c1 waiting 15-20 ms without it; tok/s and
  TPOT within the A/A spread; the restart path unchanged (about 0.8 s to /ready).
- Affected: src/api/engine_child.c, src/engine/engine_link.c, src/runtime/rt_stats.c,
  docs/design/engine-process.md.

### 2026-12-22: xtc_batch re-checked against libxtc v2026.12.21 (wip/w9-xtc21p2, libxtc report 47)

- What: docs/design/libxtc-architecture.md section 3.3(c) says what v2026.12.21 answers of
  report 47 (free units from any thread, the experimental tier's promise, run-time placement;
  the restart row since 2.2) and lists the decisions that keep the batch scheduler davros's,
  each by function; section 2.2 and open question 9 no longer say a group cannot be made on a
  running loop.  The same list, with file:line, answers libxtc's question on item 2 (is a
  shared charge the only gap?) in davros's libxtc reports.
- Affected: docs/design/libxtc-architecture.md.

### 2026-12-22: the disk store takes a 'D' by its envelope's sender (wip/w9-xtc21p2, libxtc report 39)

- What: kvstore.c's on_cast() is the server's handle_cast_info (libxtc v2026.12.21), and
  done_cast() compares the envelope's sender (xtc_msg_info_t.from) with the writer it monitors
  instead of a pid the writer wrote into the 'D'. KvDoneMsg loses that field (nothing else read
  it); test_kv_disk's and the store DST's hand-built 'D's follow.
- Why: a proc that wrote the writer's pid into a 'D' passed the old check, and a 'D' naming the
  write in progress then freed its record under the writer (planted bug 16's failure). Only
  davros's own procs send to the store, so this closes a trap, not a hole.
- Tests: test_kv_disk's stray_done_driver also casts a 'D' in the old layout that names the
  writer's pid; master's kvstore.c takes it (ASan heap-use-after-free in write_orphaned), this
  one refuses it. Planted bug 16 is still caught at 200 seeds and at row 1-60's pinned seed.
- Affected: src/kv_cache/kvstore.c, tests/test_kv_disk.c, tests/dst/kvstore.c.

### 2026-12-22: the pressure-drop skips become plain checks (wip/w9-xtc21p2, libxtc report 38)

- What: tests/e2e_kv_disk.sh section 11b (the snapshot store written at shutdown) and
  tests/e2e_server_io.sh section 7c (a second prompt keeps the first one's blocks) check again
  whether or not the server logged a memory-pressure drop; the skip helper and the summary's
  skip count leave e2e_kv_disk, and docs/WEBUI_GUIDE.md drops the sentence about a false event
  in a server's first seconds.
- Why: both skips covered libxtc report 38 (an unprivileged PSI trigger fired on its first stall
  update on a long-uptime host). libxtc v2026.12.21's listener reads the PSI total at create and
  at each event and passes an event on only when the total grew by the trigger's 150 ms.
- Tests: arnold (kernel 7.3, 4 d uptime), report 38's probe: the 2.8 library 5 of 20 runs with a
  false event, the 3.0 one 0 of 20. The two checks on the 2.8 tree are the plant.
- Affected: tests/e2e_kv_disk.sh, tests/e2e_server_io.sh, docs/WEBUI_GUIDE.md, CHANGELOG.md.

### 2026-12-21: the whole engine in the --isolate-engine child (wip/w9-engproc, option B)

- What: --isolate-engine re-runs davros as an engine process (xtc_xproc_spawn_entry, the
  server's prepared argv minus its secrets) that loads and places the model and runs the
  engines, batch core and devices as in process; the server keeps HTTP. engine/job_spec turns a
  job's request half into bytes; engine/engine_link carries the ENGINE_* messages across (the
  parent's link proc in the engine's place, the child's root and parent link), holds unstarted
  jobs over a child's death and answers started ones 503; EP_SNAPSHOT feeds the parent's
  EngineShared and engine_counters(); EP_CONFIG and EP_TEXT_CALL give /v1/config and /metrics
  from the child; traces count steps in the child (DV_TAIL_STEPS). Encoder jobs and pooled rows
  cross with their inputs and come back with their outputs after the EpDone (api/job_wire.c);
  frames past 512 KiB cross as EP_CHUNK pieces.
  --engines N run in the one child; LoRA and served-model loads and unloads are state calls
  (engine_link_state) the link replays to each new child before its first job; the server keeps
  a shell of each served model (its tokenizer and config; the engine process loads it whole)
  at a link index of its own. The device proxy
  (backend/isolate.c, cpu-isolated, tests/dst/isolate_stub.c) is gone, and with it the
  refusals of every placement, the MoE split, --tensor-parallel, -ot and --expert-stream.
- Why: owner ruling 2026-12-18 (option B; the 2-19 rule that isolation implies --placement
  single is reversed). Today's proxy cost 9-16% on Qwen3.5-0.8B and could not run the split.
- Tests: tests/dst/engine.c DST_LINK=1 (L1-L4, plants 24-28); test_job_spec;
  tests/e2e_engine_process.sh (replaces e2e_isolate_engine.sh); e2e_crash_dump.sh and
  e2e_otlp.sh isolated cases; test_args' placement checks reversed; isolated sections in
  e2e_rows_beside_gen, e2e_lora, e2e_models and e2e_remote_layers; E2E_SERVER_ARGS in
  e2e_encoders, e2e_parallel, e2e_lora and e2e_models.
- Affected: src/engine/{job_spec,engine_link,engine}.c, src/api/{engine_child,http_server,
  api_info,req_trace,job_wire,embeddings,rerank,systemone,lora_endpoint,served_model}.c,
  src/cli/{main,args,device_setup,device_multi}.c, Makefile, CMakeLists.txt, tests/,
  docs/design/engine-process.md, CHANGELOG.md.

### 2026-12-22: GPU test bounds from each device's own error (wip/w9-tests4, rows 1-69, 1-71, 1-72, 1-52, 1-54, 5-267)

- What: test_vk_model part 8 skips the logit bound at a CPU router near tie (MoERouteFix RECORD's
  new margin array, route_margin()); part 17 runs on the matvec; test_cu_model part 23's
  reference runs the kept rows in as many rows as the armed step (bit for bit); TP's 8-bit
  prefill is held to the F16-cache part; kq_invariance's values to a one-row GEMV part;
  e2e_parallel's recurrent device leg runs its servers on Vulkan's matvec.
- Why: each failure was a router near tie, an f16-input step, or a reference that ran other
  kernels; the device-measured numbers are in each commit.
- Affected: include/transformer/moe_router.h, src/transformer/moe_router.c, tests/test_moe.c,
  tests/test_vk_model.c, tests/test_cu_model.c, tests/e2e_parallel.sh.

### 2026-12-21: the MoE split's bound from the CPU's whole model (wip/w9-tests4, row 1-49)

- What: slot_match's median bound is per slot: 2e-2, or the CPU's whole model's median row
  distance from the GPU's whole where that is larger (cpu_whole_bound).
- Why: the split's host experts run on 8-bit activations as the CPU's whole model does, so the
  split sits between the two wholes; on Qwen3-0.9B-A0.6B (28 layers, no router choice) the
  CPU's whole is 6.2e-2 from the GPU's and the split up to 4.7e-2, past the flat 2e-2.
- Affected: tests/test_backend_split.c.

### 2026-12-21: test_vk_model's position 299 against the scalar tier too (wip/w9-tests4, row 1-70)

- What: part 5's three position-299 checks that miss the CPU on the run's own tier recompute
  position 299 on the scalar tier (ref299_match, cpu_scalar_299) and pass within the same
  bound and argmax of that.
- Why: on arnold the CPU reference runs AVX2+FMA, which parts from the GPU and the scalar
  tier at the tiny qwen4exp's router near tie at position 292 (row 1-64): an ISA tier is part
  of the device, so the test, not the code, was wrong (7.18e-3 against 1e-3).
- Affected: tests/test_vk_model.c.

### 2026-12-21: stdout line-buffered (wip/w9-tests4, row 1-49)

- What: main() sets stdout line-buffered; e2e_moe_split runs its host-shape server under
  stdbuf -o64 and fails when a "Warning: " does not start a line of the log.
- Why: with stdout fully buffered and stderr not, a buffer boundary inside a stdout line let
  a stderr warning land in its middle when both go to one file, which failed
  e2e_moe_split's "the host shape's context" on some masters (arnold's UHD). e2e_remote_layers'
  REPL check waited for "tok/s", which the start-up banner now writes at once; it waits for
  the "[gen] N tok/s" line of a finished reply.
- Affected: src/cli/main.c, tests/e2e_moe_split.sh, tests/e2e_remote_layers.sh, CHANGELOG.md.

### 2026-12-21: bench_pp --batch on hybrid-stack models (wip/w9-tests4, row 1-56)

- What: bench_pp gives each extra --batch sequence a NemotronHState (one row), as the batch
  core's slot_nemo() does.
- Why: the extra states had RunState.nemo NULL, so Nemotron-H, LFM2, Granite-4.0-H,
  Falcon-H1 and Inkling 2 failed the first batched prefill and bench_pp exited 1 silently.
- Affected: tools/bench_pp.c.

### 2026-12-21: rng_float() below 1, planted bug 16 at 50 seeds (wip/w9-tests4, rows 1-58, 1-60)

- What: rng_float() returns the largest float below 1 for the 64 states whose 31-bit draw rounds
  to 2^31 as a float; test_sampling checks one such state. tests/dst/kvstore.c pins seed
  0xe6d5c63add66b1da, on which planted bug 16 frees a write's record under the writer.
- Why: rng_float() returned exactly 1.0 there (the sampling loops' fallback; a byte cast of
  256.0 in nine test fillers). The default sweep caught bug 16 on 11 of its 200 seeds and none
  of the first 50, so check-dst-bugs at DST_SEEDS=50 (the matrix's count) failed on master.
- Affected: src/sampling/rng.c, tests/test_sampling.c, tests/test_moe_experts.c,
  tests/dst/kvstore.c.

### 2026-12-22: no software prefetch in the MoE expert kernels (wip/w9-cpumoe3, row 5-254)

- What: moe_experts.c's prefetch_row (a prefetcht1 per 64-byte line of the gate and up, or down,
  rows MOE_PF_ROWS ahead) is gone from phase 1 and phase 2.
- Why: on thor's GPT-OSS decode profile phase1_task's own samples were nearly all its prefetch
  loops. floki (i7-12800H, 12 threads on 6 P-cores + SMT, tg64 after pp16, 6 rounds rotated):
  GPT-OSS-20B MXFP4 +9-12% (rounds 0-3, A/A within 2%), Qwen3-30B-A3B Q4_K +4.3% (A/A 0.996-1.004),
  Qwen1.5-MoE Q8_0 +8% at the best rounds (NOISY host). thor (48 threads, one a core):
  Qwen3-Coder and Qwen4, prompt and decode, within 0.5%. Same bits in every arm.
- Tests: none; the change removes hints only (the A/B's all-logits hashes show equal bits).
- Affected: src/transformer/moe_experts.c, CHANGELOG.md.
### 2026-12-22: Gemma 2 on Vulkan and CUDA (wip/w9-gpufam6, row 5-13)

- What: Gemma 2's attention soft-cap (a score s becomes cap tanh(s / cap) after the scale and
  before the mask, qwen3moe_attention.c's order): a specialization constant (CAP) of attn,
  attn_gqa and attn_rows on Vulkan, CuAttnOpt.softcap in attn_kernel and attn_rows_kernel on
  CUDA; both *_supported functions take attn_softcap. test_vk_model's NULL-MoEConfig refusal
  now runs only where the weights show the need (experts, QK norm): Gemma 2's own head width
  does not, and the old condition read past wq.
- Why: Gemma 2 was refused at start (5-13's list).
- Caveats: Qwen4's sparse attention (attn_sel) takes no soft-cap; a Qwen4 model with one stays
  refused.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/attn*.comp, src/cuda/cu_model.c,
  cu_kernels.cu, include/cuda/cu_kernels.h, tests/test_vk_model.c (part 23),
  tests/test_cu_model.c (nope_softcap).
### 2026-12-22: SmolLM3 on Vulkan and CUDA (wip/w9-gpufam6, row 5-13)

- What: SmolLM3's NoPE layers (nope_step, every fourth) skip the RoPE dispatch in Vulkan's
  record_attn and CUDA's attention step (config_layer_is_nope, as qwen3moe_attention.c's
  q3_rope), and both *_supported functions take nope_step.
- Why: SmolLM3 was refused at start (5-13's list); it is the fourth-most downloaded refused
  family (HF top 1000, 2026-12-21).
- Caveats: Llama 4's NoPE layers (temperature, chunked attention, QK L2 norm) stay refused.
- Affected: src/gpu/vk_model.c, src/cuda/cu_model.c, tests/test_vk_model.c (part 23),
  tests/test_cu_model.c (nope_layers).

### 2026-12-22: CUDA meta block's float rows 16-byte aligned (wip/w9-tests4-5272, row 5-272)

- What: meta_ints_bytes() rounds the meta block's int section (7 ints a row) up to 16 bytes;
  all seven sites that find the float rows after it (meta_bytes, part_layout, record_in,
  record_q4_ple, record_g4_ple, stage_ngram, g4_tok_row) take their offset from it.
- Why: at max_rows % 4 != 0 Qwen4's n-gram rows (and Gemma 4's token rows) were misaligned for
  gemv_f16_kernel's float4 reads: the first step lost the device (HTTP 503).
- Affected: src/cuda/cu_model.c, tests/test_cu_model.c (part 24), CHANGELOG.md.

### 2026-12-22: a prompt step's MoE routing runs on the pool (wip/w9-cpumoe3, row 5-255)

- What: forward_rows_impl (moe_ffn.c) routes its rows with route_rows_task, dispatched on the
  pool from MOE_ROUTE_DISPATCH_ROWS (16) rows: per row the router select (gating, top-k,
  weights) and the shared expert's sigmoid gate. The used-expert marks stay on the calling
  thread. A fixed-routing context (--fit-measure's record or replay, moe_route_fix_get) counts
  rows on its thread, so with one set the rows route in order there as before.
- Why: Qwen4's 256-expert routing took 5.1 ms a layer for 512 rows on one thread (top_k_select
  and the softmax's expf on the dispatching thread while 47 threads spun). Qwen4 pp512 179.8 ->
  191.0 tok/s, Qwen3-Coder 222.9 -> 231.1 (thor, 48 threads, 6/6 rounds, A/A within 0.7%, same
  bits); decode unchanged.
- Tests: test_moe_experts' rows-at-once cases gain a gated shared expert (Qwen2-MoE's sigmoid
  gate) and a 40-row step; a plant that reads row 0's gate input for every row and one that
  skips each pool task's first row each fail them.
- Affected: src/transformer/moe_ffn.c, tests/test_moe_experts.c, CHANGELOG.md.

### 2026-12-21: libxtc v2026.12.21 (ABI 3.0.0) (wip/w9-xtc21)

- What: third_party/libxtc from c71819c4 (v2026.12.12, ABI 2.8.0) to af6d6d86 (v2026.12.21,
  the fourth development release of libxtc's 3 line, SONAME libxtc.so.3). libxtc's
  scripts/migrate-3.0.sed over src, include, tests and tools (60 lines in 27 files: the
  `_d` RCU names, xtc_down_info, xtc_topology_cpu_t, xtc_recv_match_info, xtc_par_stat,
  xtc_sim_clock_is_active, xtc_slab_pressure_create, xtc_sim_external_t), then the hand list
  (scripts/migrate-3.0.txt): xtc_aio_pread / xtc_aio_pwrite take a size_t length and return the
  count through `size_t *out_n` (file_io.c, kv_disk.c); xtc_runtime_tuning_visit replaces
  xtc_runtime_tuning_check_ex (/debug/runtime); xtc_notify_create(NULL, &n) (10 calls);
  xtc_net_apply_tcp_opts(fd, &co, NULL) (2). CMakeLists.txt's MSVC library drops
  src/xtc_deprecated.c, which 3.0 removed. `make XTC_STRICT_CONTEXT=1` configures libxtc with
  --enable-strict-context (a variant field, so a switch rebuilds).
- Before it, in its own commit: the five timed waits whose run-out davros compared with
  XTC_E_AGAIN (device_worker.c's two, through last_done_settled(); http_server.c's models
  keeper and TLS key rotator; kvstore.c's writer) test xtc_err_is_timeout(), which 2.8 has, so
  that commit changes nothing on 2.8. Every other timed wait davros calls is read only against
  XTC_OK (the census in libxtc's docs/upgrading-3.0.md, 17 of its 52 calls used).
- Tests: with 2.x's comparison planted back on 3.0, e2e_models fails "keep-alive" (the keeper),
  e2e_tls fails "no ticket key rotation in 10 s" (the rotator), test_kv_disk fails
  pieces_driver "freed after the disk was idle" (the writer), and the new
  test_rt_stats test_stop_join_keeps_a_live_fiber reports an ASan heap-use-after-free in
  report_done (the device worker). libxtc's own build: 0 warnings with gcc and clang at the
  davros flags (report 52 fixed).
- Affected: third_party/libxtc, 27 files of the rename, src/runtime/file_io.c,
  src/kv_cache/kv_disk.c, src/api/debug_endpoints.c, src/engine/device_worker.c,
  src/api/http_server.c, src/kv_cache/kvstore.c, tests/test_rt_stats.c, Makefile,
  CMakeLists.txt, docs/design/libxtc-architecture.md, CHANGELOG.md.
### 2026-12-21: Qwen3-MoE prompt steps keep their scratch between calls (wip/w9-cpumoe3, row 5-255)

- What: qwen3moe_attention_forward_rows keeps its N-wide Q, K, V and attention-output buffers in
  one grow-only per-thread buffer (s_q3_rows_buf), and parallel_matmul_q4k_tokens and
  parallel_matmul_q6k_tokens keep their Q8K activations in per-thread buffers, instead of a
  malloc and free per call.
- Why: at 512 rows a step each buffer is 1-8 MB, which glibc maps and unmaps per call, so every
  layer of every prompt pass faulted its pages in again: 2.3 M minor faults a pass on thor at 48
  threads, 35% of the cycles in the kernel's page-table spin lock under the pool's tasks.
  Qwen3-Coder-30B-A3B pp512 in one step 152 -> 223 tok/s (6/6 rounds, A/A 0.985-1.016, same
  bits); 128-row steps, decode and Qwen4 (whose paths already used thread buffers) unchanged.
- Tests: test_q4k_batch_tokens and test_q6k_matmul (a third 512-token call takes under 32
  minor faults), test_forward_batch's test_qwen3moe_rows_scratch_kept (a third 2560-row step
  likewise). On master each fails (337-374 and 160 faults, debug and release); with the change
  0-13.
- Affected: src/transformer/qwen3moe_attention.c, src/math/matmul_q4k.c, src/math/matmul_q6k.c,
  the three tests, CHANGELOG.md.
### 2026-12-21: DFlash block drafts on the CPU (wip/w9-dflash, row 3-113)

- What: arch `dflash` loads as a draft only (generic dense path, wide heads, no embedding or
  head: dflash_bind lends the target's; TransformerWeights.dflash holds fc, its norm, the taps,
  block size, mask token and causal flag). transformer/dflash.c: dflash_inject writes each kept
  target row's context (its tapped hidden states through fc and the norm, then every layer's K
  and V) into the draft's KV; dflash_propose runs one block [input token, MASK x (B - 1)] per
  drafting session, the block's rows attending to each other both ways
  (SpecBatchScratch.attn_end in qwen3moe_attention_forward_rows). The target's taps come from
  the batched forward (SpecBatchScratch.tap_out, forward_taps; Qwen4: the hc streams' mean).
  batch_core: MTP_DFLASH beside the MTP kinds (df_alloc, df_process after a CPU step,
  df_propose in plan), the slot's dpc tracking the draft context's tokens so a job that
  reuses the slot's prefix keeps drafting; /v1/config spec "dflash"; device parts refused with
  a note until the hidden-rows ABI op.
- Why: row 3-113 (every GPU engine and llama.cpp ship DFlash/DSpark); the device path and the
  MTP-on-a-part op (5-265) follow on this.
- Tests: test_gguf_loader_checks test_dflash_draft_matches_reference: a scalar reference of
  z-lab's modeling_dflash.py (injected context, non-causal block) vs dflash_inject +
  dflash_propose, two sequences in one call vs one alone, a DFlash 2 file refused. Plants:
  causal block, fc norm dropped, K norm dropped, tap one layer off. e2e: arnold, Qwen3-4B Q8_0 +
  z-lab's DFlash, greedy text equal to --spec off on 4 prompts, 243 of 404 drafts kept.
- Limits: a job whose prompt KV the prompt store restored drafts nothing (no draft context for
  the restored rows); the server's drafts per step stay at most 8 of a 16-token block.
- Affected: src/core/gguf_loader.c, src/core/weights.c, include/core/weights.h,
  src/transformer/{dflash.c,forward.c,qwen3moe_attention.c,qwen4.c}, include/transformer/{dflash.h,
  forward.h}, include/speculative/spec_scratch.h, src/engine/batch_core.c,
  include/engine/batch_core.h, src/api/api_info.c, src/cli/{args.c,model_load.c},
  src/speculative/spec_decode.c, tests/dst/fake_core.c, tests/test_gguf_loader_checks.c,
  docs/WEBUI_GUIDE.md, CHANGELOG.md.
### 2026-12-20: A request's constraint waits for the reasoning block the prompt opened (wip/w9-p0ev, row 5-263)

- What: gen_session_begin holds a request's own constraint (a GBNF grammar that is not a tool
  call's, or json_mode) when the prompt ended by opening a reasoning block (`<think>` or Gemma
  4's `<|channel>thought`): GenSession.held_gbnf / held_json, released when the reply's last
  bytes (held_tail) contain the block's end tag, so the grammar starts on the answer. Tool
  grammars keep their own optional block (grammar_think) and are not held.
- Why: Qwen4's template (and Qwen3.5/3.6's with thinking on) opens `<think>` in the generation
  prompt; the json_schema grammar then constrained the reply from its first token, the JSON
  went to reasoning_content and content was empty on every device (row 5-263's e2e_tools on
  the GPU). llama.cpp's response_format parser follows its reasoning parser the same way.
- Tests: test_tool_calls' scripted session gains a choice after a prompt-opened `<think>`
  (the plant, the hold off, writes the choice at once: "tz"). e2e_tools' schema checks send
  reasoning_budget_tokens 64; the budget-with-required check uses half the free reasoning's
  tokens when that is under 16 (Qwen4 thinks 6 tokens there).
- Affected: src/transformer/gen_session.c, include/transformer/gen_session.h,
  tests/test_tool_calls.c, tests/e2e_tools.py, CHANGELOG.md.
### 2026-12-20: a recurrent state's draft undo on CUDA (wip/w9-cudaundo, row 5-260)

- What: cu_model_seq_arm and cu_model_seq_settle (DvBackendOps seq_arm, seq_settle; ABI 25,
  no bump), the Vulkan module's contract and bits. plan_rb (after stage_meta) lists each armed
  slot's rows by device row in rb_list_h; an armed step copies the list in, snapshots the
  listed slots' rs, cs and Qwen4 conv ring (cu_list_rows by the device's slot list), and
  records each linear layer's qkv, beta and alpha rows and the n-gram layer's conv inputs by
  the device's row list, so its CUDA graph serves any list (key bit 57). Settle restores and
  replays the kept rows through cu_q35_conv and cu_q35_delta on the records in place, writes
  the kept rows' ring entries back (and the host token ring), then waits on the stream.
- Why: a CUDA part of a Gated DeltaNet model drafted nothing (5-215's refusal).
- Caveats: one part holding every layer; the MoE split and tensor-parallel parts have no
  undo (seq_arm -1, a disarm too: the spec_note names row 5-266); an MTP draft on any device
  part drafts nothing (row 5-265: the part does not hand back the trunk's streams). The
  snapshot doubles the recurrent state's memory (part_layout counts it, rb_bytes).
- Affected: src/cuda/cu_model.c, cu_kernels.cu, cu_backend.c, include/cuda/, src/engine/
  batch_core.c, tests/test_cu_model.c (part 23), tests/test_batch_core_preempt.c.

### 2026-12-20: streamed prompt steps take the cache's experts from its slots (wip/w9-kernels, row 5-257)

- What: on CUDA, a streamed prompt step's cache layer (st_cached) fills and copies only the
  experts without a slot (st_fill's skip, st_copy_uncached's runs of host-to-device copies)
  and copies the slots' experts into the streamed set on the device: Q4_K as they are,
  Q6_K down through cu_q6k_plain (src/cuda/cu_hotexp.cu), which lays GGUF's 210-byte
  blocks out as plain_host does, d as f32. st_dev then holds the bytes st_fill would have
  written, so the step's bits are the uncached streamed step's.
- Why: row 5-257. Every streamed layer copied all its experts, cached or not.
- Measured: floki RTX 3070 Ti Laptop, Qwen3-30B-A3B Q4_K_M --cpu-moe --moe-cache-mib auto
  (3582 MB, about 24 of 128 experts a layer), 256-word prompts, A master: first token at one
  request 1660-1665 ms, the branch 1418-1427 (four rounds, interleaved); at four requests
  3563/3733 against 2939/3292. A first version that gathered with a thread per block
  (uncoalesced) gained nothing (1690 ms).
- Tests: test_cu_model part 21's streamed run (both parts stream from 16 rows; half the
  experts cached): the cached part's logits keep the uncached streamed part's bits, and
  some experts came from the slots. Planted: no gather, and Q6_K copied raw: each fails.
- Affected: src/cuda/cu_model.c, src/cuda/cu_hotexp.cu, include/cuda/cu_kernels.h,
  include/cuda/cu_model.h, tests/test_cu_model.c.

### 2026-12-20: a fixed stream threshold for the MoE split (wip/w9-kernels, row 5-259)

- What: DvHostFfn.stream_rows' default is DV_STREAM_FIXED (-2); the part takes
  dv_stream_rows_fixed (backend.h): 16 rows for each expert a row's picks leave unread
  (ne / top_k; 8 for MXFP4), at least 8, 0 on a device with host memory. The startup probe
  (st_probe, stream_probe) runs only for DAVROS_MOE_STREAM_ROWS=probe. A module of ABI 26 or
  older reads -2 as -1 and measures, as before.
- Why: row 5-259. A streamed step's experts run on the GPU's kernels, so a measured threshold
  (16 rows one start, 8 the next) made a prompt's bits depend on a timing; a kernel choice may
  depend only on the device, the weight type, the rows and the step's role. The constants come
  from 60 probe runs on floki (Qwen3-30B-A3B 256, GPT-OSS-20B 64, Qwen3-0.9B 8 to 64) and the
  host's rates per weight (MXFP4 about half of Q4_K's).
- Tests: test_cu_model part 20 (two parts made with the default stream from
  dv_stream_rows_fixed); e2e_moe_split (two starts, one at --threads 1, stream from the same
  count with no probe line and give the same log-probabilities on a 300-token prompt; with the
  old default planted: 8 rows probed at 1 thread, 32 at the default).
- Affected: include/backend/backend.h, include/engine/host_ffn.h, src/engine/host_ffn.c,
  src/cuda/cu_model.c, src/gpu/vk_model.c, tests/test_cu_model.c, tests/e2e_moe_split.sh.

### 2026-12-20: a run says which GPU kernels each part uses (wip/w9-kernels, row 3-131)

- What: DvBackendOps.part_kernels (backend ABI 27, DV_ABI_PART_KERNELS) writes a part's
  kernels as one line of key=value pairs; backend.h's comment on the op lists the keys and the
  "off:<why>" reasons. vk.c records why cooperative matrices, int8 cooperative matrices or
  integer dots are off (vk_kernel_why); vk_model_kernels names each weight type's prompt
  kernel from mm_kernel and the pipeline names. cu_model.c's mm_by_rows picks its kernel
  through mm_kind, which cu_model_kernels also reads, so the report and the step cannot
  disagree. device_note_kernels prints a `[kernels]` line a part and keeps the line in
  ApiContext.part_kernels; api_info.c parses it once into `features.device.kernels` and
  `parts[i].kernels`. A module of ABI 26 or older, and an `--isolate-engine` part (the proxy
  leaves the op NULL), report "unknown".
- Why: row 3-131. The A10G Gemma 4 26B KL could not say whether the cooperative matrices ran.
- Tests: test_api_info test_config_part_kernels (an ABI 26 module's part is "unknown", an ABI
  27 one's line is an object in device and parts[]; each fails on its own plant: a
  dv_part_kernels that ignores the table's size, a raw string in device.kernels);
  e2e_gpu_split checks the `[kernels]` line and device.kernels' keys on each module.
- Affected: include/backend/backend.h, src/gpu/vk.c, src/gpu/vk_model.c, src/gpu/vk_backend.c,
  src/cuda/cu_model.c, src/cuda/cu_kernels.cu, src/cuda/cu_backend.c, src/backend/cpu_backend.c,
  src/backend/isolate.c, src/ov/ov_backend.c, src/cli/device_setup.c, src/cli/main.c,
  src/api/api_info.c, tests/test_api_info.c, tests/e2e_gpu_split.sh, docs/WEBUI_GUIDE.md.

### 2026-12-20: Vulkan draft undo refuses the MoE split, keeps Qwen4's rings (wip/w9-cudaundo, row 5-260)

- What: vk_model_seq_arm returns -1 on a MoE split part (host set), a disarm too;
  batch_core_spec_refusal probes it once at create (a disarm of slot 0) and keeps the note in
  BatchCore.spec_why, which batch_core_spec_note returns. vk_model_seq_settle returns -1 when
  it must replay a step that took no snapshot of the slot (rb_snapped). The whole-model undo
  also snapshots Qwen4's n-gram conv ring (ple_hist's slot, rb_ple) and token ring (q4_tok,
  rb_tok) and writes the kept rows' entries back at settle.
- Why: forward_split returns before plan_rb, so a split step took no snapshot and recorded no
  rows, yet seq_arm armed and seq_settle replayed from an rb_snap never written: Qwen4-35B
  --cpu-moe with --spec ngram lost the prompt after the first rejected draft (10 of 18 replies
  garbage on floki). The rings are keyed by position, so rejected drafts overwrite entries
  the next rows read (P+2's conv entry is P-8's with 3 drafts and kr 10).
- Tests: test_vk_model part 21 runs Qwen4 at P 12, D 8 (keep 0, 1, 2, 8) and settles a
  slot its step took no snapshot of (-1); test_backend_split's MoE split refuses seq_arm;
  test_batch_core_preempt's refusal names row 5-266 when seq_arm refuses a disarm.
- Follow-up: the split's undo is row 5-266.

### 2026-12-20: test_vk_model's cooperative-matrix bounds for the tinies (wip/w9-tests3, row 1-63)

- What: kl_cm (an f32-activation 24-row prompt step on cooperative matrices against f32) is
  checked under a fixed cap (KL 1e-2, argmax 18/24); part 7b skips a model with no 8-bit weight
  and, for one whose CPU 8-bit path rounds nothing, takes min(2 kl_cm + 1e-4, 1e-2). Parts 10
  and 6c check the mixed step against the same steps run alone, and a recurrent model against
  the CPU at 5e-2 with cooperative matrices; part 20 keeps its steps on the matvec.
- Why: the random-weight tinies ran with DAVROS_VK_NO_COOPMAT=1 on the RTX because those
  checks measured the f16 inputs (and a recurrent state carrying them), not a fault.
- Affected: tests/test_vk_model.c.

### 2026-12-20: remote-layers chunk slope, MoE argmax near ties, ISA split (wip/w9-tests3, rows 1-61, 1-64, 1-65)

- What: chunk_cost_add lowers a held slope at most to half per point (the first slope whole);
  test_cu_model part 18 keeps the CPU's argmax only on rows whose top two logits are farther
  apart than SPLIT_MAX_REL of the logits' RMS.
- Why: one chunk that ran fast read a slope near 0 and sized the next past twice the 5 s cap
  (sizes 9, 25, 7; a 10 s flight on meh). The tiny Qwen4 Q4_K_M's three argmax changes were
  its three closest top-two pairs (0.54-0.71 apart against a per-logit error of about 1.5).
  arnold's and meh's CPU forward of the tiny qwen4exp part at position 292 (row 1-64) because
  the router's 8th and 9th experts at layer 3 tie to 3e-8, which AVX2+FMA (arnold) and the
  scalar tier (meh, which has no AVX2) break differently: an ISA tier is part of the device in
  the invariance rule, so no code changes.
- Affected: src/distributed/chunk_cost.c, tests/test_tensor_rpc.c, tests/test_cu_model.c,
  CHANGELOG.md.

### 2026-12-20: changelog.py check flags repeated [Unreleased] entries (wip/w9-tests3, row 1-62)

- What: `check` reports two entries of one version that start with the same 60 characters,
  unless each ends with a different `<!-- id: name -->`. Eleven distinct master entries that
  share an opening got ids; the older `--engines` text (still "one engine per NUMA node"),
  kept beside its rewrite since 2026-11-21, is gone.
- Why: merges kept an older and a newer text of one change 19 times since 2026-11-21, found
  by hand each time. Run on the CHANGELOG before each of seven cleanup commits, 60 flags 19
  of the 21 entries they removed; 100 would have missed four more and the live `--engines`
  copy.
- Affected: tools/changelog.py, tools/test_changelog.py, CHANGELOG.md,
  docs/ai/changelog-guidance.md.
### 2026-12-18: Gemma 4 E2B and E4B on CUDA (wip/w9-gemma4g3, row 5-243 stage 3)

- What: cu_model.c takes Config.kv_layers, ple_dim and w->ffn_dim, as the Vulkan commit
  before it: CuLayer.kv_src (kvd 0, no K or V, attention at the source's kv_ofs), CuLayer.hid,
  the token rows staged in meta (g4_tok_row), record_g4_ple and record_g4_tail. F32 PLE
  weights (the real files' inp_gate and proj) run on cu_gemv_wide and stay out of the F16
  copies and cuBLASLt plans; part_layout counts every piece. A part past layer 0 is refused.
- Why: row 5-243 stage 3.
- Tests: test_cu_model's reference takes per-layer FFN widths and the PLE weights in the GPU's
  forms; fixed_bytes and two_parts expect the refusal; plants as Vulkan's. A better-conditioned
  tiny (g4e3q1: queries' norm scale 1) passes every check; g4e2 misses two bounds by
  conditioning (cuBLAS-KV at position 300, the 8-bit KV argmax count on Q4_K_M).
- Affected: src/cuda/cu_model.c, tests/test_cu_model.c, CHANGELOG.md.

### 2026-12-18: Gemma 4 E2B and E4B on Vulkan (wip/w9-gemma4g3, row 5-243 stage 3)

- What: vk_model.c takes Config.kv_layers, ple_dim and w->ffn_dim. A layer that reads an
  earlier layer's KV (config_kv_source) has Layer.kv_src and kvd 0: no K or V projection, no
  V norm, no kv_store, and its attention reads the source layer's kv_ofs; kv_runs and kv_io
  skip it. Each layer's dense FFN takes its own width (Layer.hid). The per-layer embeddings:
  the host decodes each row's per_layer_token_embd row and scales it (g4_tok_row, uploaded
  with the step); record_g4_ple projects the embedding rows (per_layer_model_proj), norms
  each layer's slice and adds the token rows; record_g4_tail runs GELU(inp_gate x) times the
  layer's slice (silu_mul.comp's new row stride), proj, post_norm and the residual before
  layer_output_scale. A part past layer 0 is refused, as the CPU's parts are.
- Why: row 5-243 stage 3; E2B and E4B were refused on the GPU.
- Tests: test_vk_model on a tiny E2B layout (g4e2.py: 8 layers, PLE 64, layers 4-7 reading
  layers 2 and 3's KV, their FFN twice as wide) in F32, Q8_0 and Q4_K_M; its CPU reference
  takes each layer's FFN width and the PLE tail in the GPU's forms. Five plants (the PLE
  slice off by a layer, a shared layer reading the wrong KV, the FFN width of layer 0, the
  token rows dropped, the tail dropped) each fail. test_backend_split checks both backends'
  refusal of a part past layer 0.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/silu_mul.comp, tests/test_vk_model.c,
  tests/test_vk_ops.c, tests/test_backend_split.c, CHANGELOG.md.

### 2026-12-17: Gemma 4 26B-A4B on CUDA (wip/w9-gemma4g, row 5-243)

- What: cu_model.c runs gemma4_moe_ffn's layer on the device as the Vulkan entry below does:
  CuExperts gains rsc (router_scale / sqrt(dim)), esc (expert scales) and the three branch
  norms, CuModel the g4a/g4b rows; record_ffn runs dense_ffn() (the dense FFN's first half,
  factored out of record_ffn) and then record_g4_moe(): the dense branch's down projection
  normed by post_norm_1, the router on rms(x) * rsc, the experts on pre_norm_2(x), their sum
  into g4a (cu_moe_combine's new set), post_norm_2, the sum, post_ffw_norm, the residual, and
  layer_output_scale after it. cu_moe_route and cu_moe_route_ref take esc. The byte count
  (part_layout) and upload_layer take the dense branch beside a device layer's experts.
  hc_setup refuses the hot-expert cache for a Gemma 4 host layer with the reason (its types,
  its widths, or the dense branch beside the experts) through cache_why; st_layout does not
  stream it.
- Why: row 5-243.
- Tests: test_cu_ops' router part with escale, bit for bit (764/764 on an A10G, sm_86).
  test_cu_model supported_refusals: 26B taken, on the device and beside the MoE split; the tiny
  26B-layout models (g4m2 q8_0, q4m) on an A10G: MoE on the device single rows within
  SPLIT_MAX_REL of the CPU (median 2.2e-2 and 2.8e-2), the split's rows within it, the cache
  refused by name; plants (router input scale off, expert scale off, GELU as SiLU, the dense
  branch zeroed) each fail the device rows' bound. The first MoE-split part's free-memory check
  misses by 1.5 MB on those models (a second identical part fits its count: a first use of
  kernels, not a counting miss). Real files (A10G, whole on the device): 26B UD-Q4_K_M KL
  0.0099 to llama.cpp's CPU base on 40 chat-wrapped chunks of 512, top-1 97.3%.
- Affected: src/cuda/cu_model.c, src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h,
  tests/test_cu_ops.c, tests/test_cu_model.c.

### 2026-12-17: Gemma 4 26B-A4B on Vulkan (wip/w9-gemma4g, row 5-243)

- What: vk_model.c runs gemma4_moe_ffn's layer on the GPU (record_g4_moe): the dense GeGLU
  branch beside the experts (its w1/w3/w2 uploaded beside them, upload_g4_moe) normed by
  post_norm_1; the router on rms(x) times router_scale / sqrt(dim) (one rmsnorm with the
  scale folded into its weight); moe_route.comp's new escale multiplies each pick's weight by
  its expert's scale; the GELU experts on pre_norm_2(x); moe_combine.comp's new set writes
  their sum instead of adding it; then post_norm_2, the sum of the branches, post_ffw_norm
  and the residual, then layer_output_scale. The MoE split runs the layer on the host:
  host_ffn's run adds gemma4_layer_tail (the output scale) after ffn_forward_batch, and
  Gemma 4's host layers take no partial runs (no hot-expert cache) and do not stream (the
  streamed set holds no dense branch: stream_layout's shortcut).
- Why: row 5-243 (agent models on the GPU). The refusal in vk_model_supported_split goes;
  a dense model carrying Gemma 4's expert tables is refused instead.
- Tests: test_vk_ops moe_route against moe_route_ref with escale, bit for bit.
  test_vk_model on tiny 26B-layout checkpoints (6 layers, 16 experts top 4, fused gate_up,
  Q4_K gate_up / Q5_1 down in q4m; w9-gemma4g g4m2.py), each part against the CPU: F32,
  Q8_0 and q4m 481/481 on llvmpipe; plants (router input scale off, per-expert scale off,
  GELU as SiLU, the dense branch zeroed) each fail 5 checks. The CPU reference now
  dequantizes Q8_0 experts too (the CPU's executor dots them on 8-bit activations). The
  8-bit-activation parts hold a MoE whose own CPU 8-bit path misses their bounds (a tiny
  random router flips picks at near ties) to that path's error. test_backend_split's MoE
  split on the F32 model: every host row has its FFN's bits alone, and the cached split
  makes no cache; the output-scale plant fails the row checks.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/moe_route.comp, moe_route_ref.comp,
  moe_combine.comp, src/engine/host_ffn.c, include/engine/host_ffn.h, tests/test_vk_ops.c,
  tests/test_vk_model.c, tests/test_backend_split.c.

### 2026-12-17: Q5_0 and Q5_1 routed experts on CUDA (wip/w9-gemma4g, row 5-239)

- What: cu_model.c's expert_type() takes GGUF Q5_0 as CU_WT_Q5_0 (the dense projections'
  layout and load16() code: nibbles, fifth bits, scales) and Q5_1 as the new CU_WT_Q5_1 (the
  same planes with a scale and a min per block). load16() decodes Q5_1 from Q5_0's codes (c -
  16) back to c * scale + min, as gguf_dequant_q5_1, so cu_moe_gemv and cu_moe_gemm (F16
  inputs on the tensor cores) read the CPU's weights. The streamed prompt steps and
  upload_experts lay them out with plain_host(), as every other expert type.
- Why: as the Vulkan entry below (Qwen1.5-MoE's Q5_0 and Gemma 4 26B-A4B's Q5_1 down experts).
- Tests: test_cu_ops typed_experts (MXFP4's test made per type): Q5_0 and Q5_1 at an inner
  width of 224 through cu_moe_gemv and cu_moe_gemm against the CPU's dequantizers in double;
  the plants (Q5_1's min dropped, Q5_0's fifth bits off) fail their type's checks.
  test_cu_model supported_refusals: Q5_x down experts 96 wide taken, Q4_K and Q6_K refused.
- Affected: src/cuda/cu_kernels.cu, src/cuda/cu_model.c, include/cuda/cu_kernels.h,
  tests/test_cu_ops.c, tests/test_cu_model.c.

### 2026-12-17: Q5_0 and Q5_1 routed experts on Vulkan (wip/w9-gemma4g, row 5-239)

- What: expert_type() takes GGUF Q5_0 and Q5_1 as WT_Q5_0 and WT_Q5_1. vk_q5_planes() lays an
  expert out as three planes (every block's 16 nibble bytes, then its 4 fifth-bit bytes, then
  its f16 scale, Q5_1's scale and min), the bits GGUF has; moe_w.glsl's load_w8() decodes 8
  elements of a block as gguf_quant.c's dequantizers do, so moe_mm and moe_mv read the CPU's
  weights. The K-quant width check stays per matrix (gate and up against dim with their type,
  down against expert_hidden_dim with its type): Q5_x down experts 704 wide (Gemma 4 26B-A4B)
  run where a Q4_K or Q6_K down of that width is refused.
- Why: Qwen1.5-MoE-A2.7B's Q4_K_M has Q5_0 down experts and Gemma 4 26B-A4B's UD-Q4_K_M has
  Q5_1 down experts (a third of its bytes); both were refused. A Q8_0 copy at upload would not
  be exact for Q5_1 (vk_to_q8_0 requantizes it) and costs about 2.3 GB on the 26B (lead,
  2026-12-17).
- Tests: test_vk_ops test_moe_mv Q5_0 and Q5_1 at an inner width of 224 (not a multiple of
  256) against the CPU's dequantized dot; the plants (Q5_1's min dropped, Q5_0's fifth bit off)
  each fail their type's three moe_mv checks. test_vk_model supported_refusals: Q5_x down
  experts 96 wide taken, Q4_K and Q6_K at that width refused.
- Affected: src/gpu/vk_model.c, include/gpu/vk_model.h, src/gpu/shaders/moe_w.glsl,
  tests/test_vk_ops.c, tests/test_vk_model.c.

### 2026-12-18: test_vk_model's KV export and window checks on cooperative matrices (w9-gemma4g3)

- What: part 19's kv_read and kv_write bounds take the file's cooperative-matrix rule (1e-2 with
  f16-input prompt matmuls, 1e-3 without), and part 17 counts an argmax change only where the
  CPU's top two logits are farther apart than near_tie() (KV16_MAX_DIFF of the logit range).
- Why: on an RTX 3070 Ti (NVIDIA ICD) master's Gemma 4 31B tiny failed both: kv_read 1.13e-2 of
  5.08 against 1e-3 x scale, kv_write 2.98e-3 against 1e-3, and part 17's argmax at KL 9.5e-6.
  Every earlier run was on llvmpipe or the UHD 630, which have no cooperative matrices.
- Affected: tests/test_vk_model.c.

### 2026-12-17: a per-binary timeout in make test (wip/w9-flaky, row 1-47)

- What: run-tests and test-tsan run each binary under `timeout $(TEST_TIMEOUT)` (default 1200,
  0 for none); a timeout prints `FAIL: <binary> timed out after N s (TEST_TIMEOUT)` and fails
  the run like any failing binary. Without timeout(1) (stock macOS) nothing changes.
- Why: test_batch_core_preempt ran 1-3 hours on a loaded arnold and held `make test` (rows
  1-31, 1-44); the 1200 s limit lived only in agents' scripts.
- Also (rows 1-31, 1-43, 1-44): the debug variant compiles KERNEL_TUS at -O1 (KERNEL_OPT) with
  ASan and UBSan on; master's test_batch_core_preempt took 2.5-2.9x as long beside it under the
  same load. Not in the KERNEL_COPIES=1 rules (make dist's, never a sanitizer build).
- Affected: Makefile, CHANGELOG.md.

### 2026-12-17: Qwen4's sparse-attention indexer on Vulkan (wip/w9-qwen4moe, row 5-231)

- What: qsa_store.comp (mode 0: each row's raw key into its slot's keys; mode 1: a row that
  completes a block pools it: mean, k_norm RMSNorm, NEOX rotation at the block's first cell),
  qsa_pick.comp (block scores, bisection top-k over order-preserving keys, ties to the earlier
  block, the tail; 0 while the blocks fit) and attn_sel.comp (attention over the picked cells,
  over the dense output) as cu_qsa_store, cu_qsa_pick and attn_sel_kernel. record_qsa() runs
  them after each full layer's dense attention, the query heads through qk_norm and rope. The
  raw keys count per position (vk_model_kv_bytes_per_pos), the pooled keys and the step
  scratch in q4_dev_bytes. vk_model_qsa_sel() reads the picks for the tests. The dense cap is
  gone.
- Why: the previous commit stopped a Qwen4 part's context at the indexer's dense budget.
- Caveats: attn_sel.comp holds a row's picked cells' scores in shared memory (QSA_SEL_MAX 4096;
  q4_supported refuses an indexer past it). One attn_sel pipeline: Qwen4's full layers share a
  head width.
- Verified: see the commit message.
- Affected: src/gpu/vk_model.c, include/gpu/vk_model.h, src/gpu/shaders/{qsa_store,qsa_pick,
  attn_sel}.comp, tests/test_vk_model.c, CHANGELOG.md.

### 2026-12-17: Qwen4 and Qwen3.5/3.6-MoE on Vulkan (wip/w9-qwen4moe, row 5-231)

- What: vk_model.c runs Qwen4 (qwen4exp) in the CUDA module's order: hc_norm.comp,
  hc_elem.comp (act, mix, combine, fill, zero), ple_gate.comp, ple_conv.comp (a per-slot ring
  keyed by position), q35_delta.comp's sig_gate (Qwen4's sigmoid(z) gate), stage_ngram (the
  host hashes and decodes each row's n-gram rows into pemb), upload_q4, record_q4_pre /
  record_q4_post, the head mixer before the classifier. vk_model_supported's w->q4 and
  q35_supported's is_moe refusals are gone, so qwen35moe runs too, whole or as the MoE split.
- Why: row 5-231's Vulkan half (agent models on the GPU).
- Caveats: a Qwen4 part holds every layer; the split runs a step in one group (group_cut 0,
  no overlap probe: res lives at row offset 0 across segments); Qwen4's layers do not stream;
  until the next commit's indexer shaders a Qwen4 part refuses a context past the dense
  budget. Shader loads through an optional address load from a valid one, then select (lavapipe
  runs the load either way).
- Verified: see the commit message.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/{hc_norm,hc_elem,ple_gate,ple_conv,
  q35_delta}.comp, tests/test_vk_model.c, tests/test_backend_split.c, CHANGELOG.md.

### 2026-12-17: Qwen4 and Qwen3.5/3.6-MoE on the CUDA MoE split (wip/w9-qwen4moe, row 5-231)

- What: host_ffn_model_ok allows linear-attention models (Qwen3.5/3.6, Qwen4: the state is the
  attention's, the host's FFN keeps none). record_q4_layer splits into record_q4_pre (up to the
  FFN mixer's output in xb, x zeroed) and record_q4_post (x into the streams); at a host layer
  the segment hands the host xb, the next segment opens with record_q4_post. Qwen4's layers do
  not stream. q35_unsupported's MoE refusal is gone (qwen35moe runs whole or split).
- Why: an 8 GB card runs Qwen4-35B only as the split (row 5-231's second half).
- Caveats: graphs off under the split; streamed prompt steps off for Qwen4 (record_streamed has
  no streams) and for layers with a shared expert; the host's DvHostFfn contract (backend.h)
  says what Qwen4's run takes and returns.
- Verified: see the commit message.
- Affected: include/backend/backend.h, include/engine/host_ffn.h, src/engine/host_ffn.c,
  src/cuda/cu_model.c, tests/test_cu_model.c, CHANGELOG.md.

### 2026-12-16: a recurrent state's draft undo on Vulkan (wip/w9-qwen35gpu, row 5-215, ABI 25)

- What: DvBackendOps.seq_arm and seq_settle (DV_ABI_SEQ_ROLLBACK 25). Before a step the batch
  core arms each session's draft rows on the part (part_arm_rollbacks); the step snapshots the
  armed slots' rs and cs and records each linear layer's qkv, beta and alpha rows of the slot
  (rb_snap, rb_rec); after consume, seq_settle with the kept count restores the snapshot and
  replays the slot's decode row and kept drafts through q35_conv and q35_delta (the step's own
  kernels: the same bits). Every draft kept settles nothing.
- Why: with the forward alone a recurrent model on a device drafted nothing
  (batch_core_spec_refusal); now it drafts as on the CPU.
- Caveats: one part holding every layer only (a split or data mode drafts nothing, with the
  reason); the isolate proxy does not carry the ops, so --isolate-engine drafts nothing; at most
  8 drafts a step (VK_Q35_RB_ROWS 9 rows a slot); the snapshot doubles the state's memory
  (counted in vk_model_fixed_bytes).
- Verified: see the commit message.
- Affected: include/backend/backend.h, src/gpu/vk_model.c, src/gpu/vk_backend.c,
  src/engine/batch_core.c, src/api/api_info.c, the other backends' ops tables,
  tests/test_vk_model.c, tests/test_batch_core_preempt.c, tests/e2e_parallel.sh,
  tests/dst/fake_core.c.

### 2026-12-15: the MoE split's GPU expert cache on CUDA with the host's bits (wip/w9-hotexp, row 5-245)

- What: `--moe-cache-mib` on `--device cuda`. Each host expert layer keeps an even share of
  slots of its routed experts on the GPU (Q4_K gate/up, Q4_K or Q6_K down), filled with experts
  0..n-1 and moved to the most-picked at step boundaries (hits halved every 64 steps, 2x margin,
  16 swaps a step). The host routes and quantizes the rows; DvHostFfn.run_cached (ABI 26) hands
  the device the cached picks and the rows' Q8_K bytes, the device runs them with
  src/cuda/cu_hotexp.cu while the host runs the others, and the host adds every pick in pick
  order. A check at create runs one expert on both sides (DvHostFfn.expert_ref) and refuses the
  cache, logged and in /v1/config `moe_cache`, on any differing output. The module reports a
  cache with the host's bits through DvHostFfn.cache_exact, and the host labels the cache
  `exact` only from that: Vulkan's module is ABI 26 too but never sets it, so its cache keeps
  the `[KNOWN] row 5-250` label. hc_setup keeps the layers
  whose slots fit when the device has less room than asked. The bottom commit gives clang and
  gcc builds the same Q6_K expert bits (NO_FMA_CONTRACT_TUS, check-contract under make test).
- Why: Strata's mechanism (rivals report 2026-12-14); a cache that changes no bit lets the
  placement move experts freely (the invariance rules), where Vulkan's cache (row 5-17) changes
  results with history.
- Tests: test_cu_model part 21 (40-row prompt step and 8 decode steps, half and all experts
  cached, bit-equal to the uncached split; the planted one-ulp mismatch refused naming the
  output; a cache asked beyond the device's room keeps the slots that fit);
  test_moe_experts test_rows_external; e2e_moe_split's CUDA arm (log-probabilities and greedy
  text equal, moe_cache exact, with DAVROS_MOE_STREAM_ROWS=0 for both servers: the measured
  stream threshold depends on timing).
- Verified: thor RTX PRO 4000 and floki RTX 3070 Ti; floki A/B in /scratch/davros/w9-hotexp.
- Affected: src/cuda/cu_hotexp.cu, src/cuda/cu_model.c, include/backend/backend.h,
  src/engine/host_ffn.c, src/transformer/moe_experts.c, src/transformer/moe_ffn.c,
  src/cli/device_setup.c, src/cli/args.c, src/api/api_info.c, Makefile, CMakeLists.txt.

### 2026-12-14: Qwen3.5/3.6 on Vulkan (wip/w9-qwen35gpu, row 5-215)

- What: dense Qwen3.5/3.6 runs on a Vulkan part. A Gated DeltaNet layer runs record_linear():
  the qkv, z, beta and alpha projections, q35_conv.comp (the causal conv1d and SiLU, a thread a
  channel), q35_delta.comp (L2-norm of q and k, the decay and beta gates, the delta rule, the
  gated norm; a workgroup a v-head, a thread a state column) and the out projection. The full
  layers split wq's [Q | gate] (q35_gate.comp), rotate NEOX over attn_rope_dim and gate the
  attention output. Each slot's recurrent state and conv history live in two part buffers (rs,
  cs); a row at position 0 reads zeros. The KV holds the full layers only. vk_model_fixed_bytes
  counts the state per slot (it takes n_slots; placement passes --parallel's slots).
- Why: row 5-215 (P0, agent models on the GPU).
- Caveats: a recurrent model on a device part drafts nothing (batch_core_spec_refusal, shown in
  /v1/config), as the device state has no undo yet (rollback ops: next commit, ABI 25); its
  kv_io returns -1 (no state export); the CPU's parts refuse Qwen3.5, so no CPU/GPU split;
  Qwen3.5-MoE and Qwen4 stay refused.
- Verified: see the commit message.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/q35_*.comp, src/gpu/vk_backend.c,
  src/engine/batch_core.c, src/api/api_info.c, src/backend/cpu_backend.c,
  src/cli/device_setup.c, src/cli/device_multi.c, tests/test_vk_model.c,
  tests/test_batch_core_preempt.c, tests/test_placement.c, tests/e2e_parallel.sh.

### 2026-12-13: GPUs take K-quant embedding tables the file keeps (wip/w9-qwen35gpu)

- What: vk_model_supported() and cu_model_supported() size a file-kept embedding row
  (embd_raw) at the model's width, cfg->dim, as embed_row() decodes it.
- Why: both asked gguf_row_bytes(type, 32), the bytes of a 32-element row, which is 0 for
  the K-quants' 256-element blocks, so every model whose loader keeps a Q4_K, Q5_K or Q6_K
  token_embd in the file (Qwen3.5-2B Q4_K_M's Q6_K table) was refused on both GPUs.
- Verified: supported_refusals in test_vk_model and test_cu_model take a file-kept Q6_K
  table; with the old check planted back, the Vulkan case fails.
- Affected: src/gpu/vk_model.c, src/cuda/cu_model.c.

### 2026-12-16: the libxtc pin names the tagged v2026.12.12 commit (lead)

- What: third_party/libxtc moves from `3dd5f293` to `c71819c4`, the commit Codeberg's signed
  tag v2026.12.12 peels to. The two commits have the same tree (`5ff3372f`), author, date and
  message, so the build, the binaries and `davros --version` are unchanged.
- Why: `3dd5f293` came from a release range libxtc later rewrote, and no Codeberg branch or tag
  reaches it (libxtc report 53). A clone still gets it by sha today; a gc on the forge may drop
  it. Every earlier pin is reachable from a Codeberg ref.
- Affected: third_party/libxtc, docs/ai/project-overview.md.

### 2026-12-15: the VNNI form of the MXFP4 row dot (wip/w9-cpumoe, row 5-227)

- What: transformer/mxfp4_dot.c's tn_dot_mxfp4_q8_0 takes the vnni value of
  tn_q8_0_act_vnni_ok() (moe_experts.c passes its vq8) and runs a vpdpbusd form, EVEX or VEX
  under its own target attribute as q8_0_act.c's kernels do; every form reads the E8M0 scale from
  a 256-entry table. The encodings' values are now TN_Q8A_VNNI_EVEX and TN_Q8A_VNNI_VEX in
  math/q8_0_act.h.
- Why: a third of a GPT-OSS-20B decode step is this dot, one dependent chain per block
  (/scratch/davros/w9-cpumoe/profile.md). The MXFP4 codes are at most 12 in magnitude, so maddubs
  never saturates and vpdpbusd gives the same int32 lane sums: same bits.
- Tests: test_moe_experts checks the host's VNNI form against the AVX2 form bit for bit over
  rows whose blocks take every E8M0 byte.
- Verified: floki (i7-12800H, AVX-VNNI), 12 threads on CPUs 0-11, bench_pp GPT-OSS-20B tg64, 6
  interleaved rounds after an A/A (0.985-1.010): +0.5% to +5.2%, median +2.1%; the prompt's
  logits hash equal. thor (12 threads on 6 cores and their SMT siblings, EVEX): +1.5% to +17%
  (median +3.3%),
  A/A 0.90-1.08. Microbench (one core beside a busy SMT sibling, Alder Lake build): 283 to 233
  ns a 2880-wide row.
- Affected: src/transformer/mxfp4_dot.c, include/transformer/mxfp4_dot.h,
  src/transformer/moe_experts.c, src/math/q8_0_act.c, include/math/q8_0_act.h,
  tests/test_moe_experts.c.

### 2026-12-15: LFM2.5-24B-A2B (lfm2moe) on the CPU (wip/w9-archs, row 5-192)

- What: `lfm2moe` loads as LFM2 (the hybrid stack's short-conv and attention layers) with the
  FFN of every layer past `leading_dense_block_count` routed (NemoFfn.router): sigmoid gating
  over 64 experts, the top 4 by probability plus `exp_probs_b`, weights renormalized and
  scaled by `expert_weights_scale` when the file has one, SiLU-gated experts through
  moe_experts_forward_rows (llama.cpp lfm-base.cpp build_lfm_moe_ffn, lfm2moe.cpp).
- Why: the second most-downloaded text architecture davros refused (1.0% of the top-200 GGUF
  downloads on 2026-12-15).
- Tests: test_gguf_loader_checks test_lfm2's lfm2moe variant (layer 0 dense, layer 1 routed
  over 4 experts, a selection bias that forces one expert into every pick, experts of their own
  scales): decode and prompt chunk against the scalar reference. Plants (no selection bias, no
  renormalization, no scale, softmax gating, the dense lead off by one) each fail it.
- Verified: thor, LiquidAI LFM2.5-24B-A2B-Q4_K_M: KL to llama.cpp 1579b02's CPU base (F32 KV,
  -fa off, no repack) on 40 chat-wrapped chunks of 512: davros 0.0304 (same top 92.3%), llama.cpp's
  own default CPU run 0.0288 (92.1%); paired bootstrap +1.7e-3 [-1.1e-4, +3.5e-3], not
  resolved; PPL 12.518 against the base's 12.486.
- Affected: src/core/gguf_loader.c, src/transformer/nemotron_h.c, include/transformer/nemotron_h.h,
  src/math/rope.c, tests/test_gguf_loader_checks.c.

### 2026-12-15: Inkling 2 Mini on the CPU (wip/w9-archs, row 5-192)

- What: transformer/inkling2.{h,c} runs `inkling2_loop` as llama.cpp 1579b02's inkling2.cpp and
  inkling2-loop.cpp build it: relative-position attention (no RoPE: a learned bias over clipped
  relative queries, per-query sink logits, log-scaled positions on full layers, q/k L2 clips, V
  RMS norm, a sigmoid output gate), causal short convs with residuals (K and V, with
  input-dependent taps on full layers; attention and expert outputs), block attention residuals
  (softmax depth mixes of RMS-normed block states), 128 experts top 8 (sigmoid with selection
  bias, p / sum x 8, SITU activation on a merged gate_up), and the loop: layers [6, 18) three
  times, later passes gated by controllers that mix the previous pass's bank. Each of the 48
  layer visits has its own KV and conv state. It hangs off the hybrid stack
  (`NemotronHWeights.ink`, the state in `NemotronHState`), so the CLI, the server's batched rows
  over several sequences, perplexity and the GPU refusals take it as they take Nemotron-H.
  Sliding slots keep a ring of window + 64 rows; a call's runs go through in waves of 64 rows.
  Tool format TOOL_FMT_INKLING (api/tool_calls.c): message blocks, thinking to
  reasoning_content (or kept with its markers under reasoning_format none), calls from
  `NAME<|content_invoke_tool_json|>{"name","args"}`; required/named and lazy grammars.
- Why: the most-downloaded text architecture davros refused (4.2% of the top-200 GGUF
  downloads on 2026-12-15; row 5-192).
- Tests: test_gguf_loader_checks test_inkling2 (8-layer fixture, loop core [2, 6) x 2, every
  piece live) against a scalar reference written from llama.cpp's graph: decode, one chunk on a
  2-thread pool, 3 + 4 rows, two sequences in one call, a 140-row chunk (3 waves, ring wrapped).
  22 plants (mix norm, block start, sink, relative bias, window, tau, q clip, V norm, gate,
  dynamic taps, conv history, FFN conv, weight norm, controllers, bank, prelude, head mix, ring,
  SITU) each fail it. test_tool_calls test_inkling plus grammar, lazy and detection cases on the
  model's own template; 5 plants each fail.
- Verified: thor (2 x 56-core Xeon, AVX-512), ggml-org Inkling-2-Mini-IQ4_NL: KL to llama.cpp's
  CPU base (F32 KV, -fa off, no repack) on 40 chat-wrapped chunks of 512: davros 0.00284, same
  top 97.8%, against llama.cpp's own default CPU run 0.00303 (paired bootstrap -1.9e-4
  [-4.9e-4, +6.6e-5], not resolved); PPL 6.790 against llama.cpp's 6.799. Greedy on 3 chat
  prompts x 48 tokens: 2 equal llama.cpp's text, the haiku parts at character 127.
- Affected: src/transformer/inkling2.c, include/transformer/inkling2.h,
  src/transformer/nemotron_h.c, include/transformer/nemotron_h.h, src/core/gguf_loader.c,
  src/transformer/moe_experts.c (SITU), src/tokenizer/pretokenize.c, src/api/tool_calls.c,
  src/api/http_server.c, tests/test_gguf_loader_checks.c, tests/test_tool_calls.c,
  tests/e2e_tools.py, tests/assets/tool_templates/.
### 2026-12-15: an eager CUDA step's rows embedded under their copy, and only the logits the host reads copied back (wip/w9-l4lat, rows 5-198, 5-219, 5-220)

- What: cu_model's stage_meta defers an eagerly launched step's embeddings on the first part
  (over CU_GRAPH_MAX_ROWS, or graphs off) to record_in, which embeds them in 8 pieces and
  queues each piece's copy as it is written; record_out copies back only the non-greedy wanted
  rows' logits on a step graph_for is not capturing (CuModel.capturing).
- Why: the L4 c16 trace against vLLM (w9-l4lat report.md): after 5-193 a decode step's
  post-step idle is 0.24 ms, and a mixed step idles about 4 ms (1.7 ms host embedding, 1.25 ms
  rows copy, 0.4 ms eager launch, 0.55 ms logits copy). These two take the embedding gap (1722
  to 126 us) and the logits copy (547 to 42 us). Together that is under the serving A/B's noise
  (no CHANGELOG entry). The c16 TPOT gap to vLLM is GPU busy time (GEMMs: report.md table).
- Not done, as measured: 5-220's device-id lookahead (all idle is ~2.4% of c16 TPOT; needs the
  token table on the device and two steps in flight), 5-219's graphs past 64 rows (0.4 ms eager
  idle a mixed step, 0.05 ms of TPOT). A vectorized act_mul measured 3% slower and was dropped.
- Tests: test_cu_model 9b with graphs off and a decode row in a 90-row mixed step; 9d with
  graphs off; four planted bugs each fail (L4, SmolLM2-135M F16 and Llama-3.2-1B F16).
- Affected: src/cuda/cu_model.c, tests/test_cu_model.c.

### 2026-12-15: Qwen4's per-row prompt steps on the pool (wip/w9-cpumoe, row 3-130)

- What: qwen4.c's hc_mix() runs its per-row steps (the streams' RMSNorm, the low-rank scale,
  injection copy and SiLU, the gate sigmoid and stream mean) and hc_combine() over the SIMD pool
  by rows (q4_rows(): inline for one row). The packing of the low-rank rows stays serial, in row
  order. qwen35_attention.c runs each row's gated norm inside q35_rows_delta_task, after the
  v-head's recurrence, instead of a serial loop over rows and heads after the dispatch.
- Why: a 280-row Qwen4-35B-A3B prompt step spent 1.5 s of its 2.7 s on the dispatching thread
  alone (bench_pp's pool line), most of it in hc_mix's sigmoid (186 M expf a pass) while 47
  threads spun (profile: /scratch/davros/w9-cpumoe/profile.md).
- Tests: test_qwen4_hyper_connections_and_ngrams runs the live fixture's rows on a 3-thread pool
  and checks them bit for bit against the inline rows; a row-offset plant in the norm, gate or
  combine task fails it, and one in the delta task fails the qwen35moe and qwen4 rows checks.
- Verified: thor, 48 threads on CPUs 0-47, bench_pp pp280 chunk 128, 6 interleaved rounds with
  an A/A arm: 167-192 tok/s against master's 81-116 (B/A 1.66-2.07 every round, A/A 0.93-1.24);
  the 280 rows' logits hash equal; tg16 unchanged.
- Affected: src/transformer/qwen4.c, src/transformer/qwen35_attention.c,
  tests/test_gguf_loader_checks.c.

### 2026-12-14: the Vulkan MoE router a workgroup per row (row 5-240, wip/w9-moedec)

- What: moe_route.comp runs a workgroup per row (vk_model.c dispatches n workgroups) where one
  invocation ran a row: the row's probabilities go to shared memory, computed once with the old
  expressions (the softmax's max a workgroup max, its sum in expert order in one invocation),
  and each expert's rank in (probability descending, index ascending) order is counted against
  the others; the first k ranks are the picks the old k strict-> scans took, so the picks and
  weights keep their bits. The old shader stays as moe_route_ref.comp, test_vk_ops' reference.
- Why: the CUDA router's case (row 5-240): one invocation ran k passes over every expert with an
  exp per expert per pass. On thor's NVIDIA Vulkan driver, Qwen3-Coder-30B-A3B decodes at c1
  35.1 -> 45.8 tok/s.
- Affected: src/gpu/shaders/moe_route.comp, moe_route_ref.comp (new), src/gpu/vk_model.c,
  tests/test_vk_ops.c (test_moe_route; test_gpt_oss_moe dispatches a workgroup a row).

### 2026-12-14: CUDA K-quant experts on 8-bit activations at decode (row 5-240, wip/w9-moedec)

- What: moe_rows' GEMV branch runs Q4_K and Q6_K experts on cu_moe_gemv_kq8 (8-bit activations
  in blocks of 256, integer dots) when 8-bit activations are on (the default; DAVROS_CU_Q8_F32
  and other expert types keep cu_moe_gemv). The kernel is gemv_kq8_kernel's body per expert:
  gemv_kq8_body now reads and writes rows through a row source (Q8Rows for the dense kernels,
  unchanged; Q8Entries for an expert's gathered or scattered entries), so each entry has
  cu_gemv_kq8's bits for its row on its expert. The grid spans the step's entries: block z works
  when z starts a group of R entries of expert eid[z]. Gate and up share the dense path's
  quantized xb (xq_of); down's input is quantized into u's buffer.
- Why: the F32 expert GEMV took 4.41 of an 11.1 ms token after the router fix (llama.cpp's
  mul_mat_vec_q on Q8_1 activations: 2.03). Now 2.17 plus 0.19 of quantization.
- Caveat: decode rows' bits change (F32 to 8-bit activations); KL vs llama.cpp's CPU on the
  chat-wrapped 40 x 512: 0.0078 -> 0.0064, no difference resolved. c16 is flat: at 16 rows each
  expert gets about one entry and the step's time is elsewhere.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  tests/test_cu_ops.c (moe_kq8_type), tests/test_cu_model.c (part 18 on 8-bit activations).

### 2026-12-14: the CUDA MoE router a warp per row (row 5-240, wip/w9-moedec)

- What: cu_moe_route's moe_route_kernel runs a warp per row (four rows a 128-thread block)
  where it ran one thread per row: lane l holds experts l, l + 32, ... (NJ of them, a template
  picked by the expert count), computes each probability once, and each of the k picks is a
  warp argmax over the free experts. The softmax's sum still adds the experts in expert order,
  ties still go to the lowest index, and the picks are taken on the probabilities, so the
  picks and weights have the old kernel's bits for every gating (softmax, sigmoid, GPT-OSS's
  softmax of the picks), bias, renormalisation and scale. The old kernel stays as
  moe_route_ref_kernel (cu_moe_route_ref), the test's reference.
- Why: at one row a step the old kernel ran the whole softmax and k passes over all experts,
  an expf per expert per pass, in one thread: 191 us a layer on Qwen3-Coder-30B-A3B (128
  experts, top 8), 9.2 of a 20.9 ms token (w9-rivals' nsys). Now 3.3 us, 0.16 ms a token
  (llama.cpp's topk_moe_cuda: 0.15). Decode on an RTX PRO 4000: c1 55.2 -> 91.5 tok/s.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, tests/test_cu_ops.c (route_parts).
### 2026-12-15: Qwen4's sparse-attention indexer on CUDA (wip/w9-qwen4gpu, row 5-231's third commit)

- What: cu_kernels.cu gains cu_qsa_store (each row's raw indexer key into its slot's keys; a row
  that completes a block pools the block: mean, RMSNorm by k_norm, NEOX rotation over
  attn_rope_dim at the block's first cell), cu_qsa_pick (each row's block scores, the sum over
  heads of relu(q . k) / sqrt(qsa_dim); the top_k / ratio blocks by an order-preserving bisection,
  ties to the earlier block, plus the incomplete tail, ascending; 0 while every block fits) and
  cu_attention_sel (attention over a row's picked cells, over the dense output, for rows with
  picks). record_qsa() runs them after the dense attention of each full layer. The keys and the
  pooled keys are per slot in the part's arena, counted per position by
  cu_model_kv_bytes_per_pos. The 2051-cell context cap of the previous commit is gone.
  cu_model_qsa_sel() reads the last layer's picks for the tests.
- Why: the 2051 cap was the same limit the CPU removed in row 5-203; the lead made it part of
  row 5-231's done.
- Caveats: picks follow the CPU's qwen4_qsa_pick exactly on equal inputs (test_cu_ops qsa_parts,
  and on Qwen4-35B's own queries and pooled keys at 3000 tokens); on the model's own drift about
  2% of the cells differ, as llama.cpp's GPU arm does (KL 0.0162 against its 0.0139 at 4096).
- Verified: see the commit message.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  include/cuda/cu_model.h, tests/test_cu_model.c, tests/test_cu_ops.c.

### 2026-12-15: Qwen4 on CUDA (wip/w9-qwen4gpu, row 5-231's second commit)

- What: Qwen4 (`qwen4exp`) runs whole on one CUDA part. cu_kernels.cu gains the hyper-connection
  kernels (cu_hc_norm, cu_hc_act, cu_hc_mix, cu_hc_combine) and the n-gram embedding's
  (cu_ple_gate, cu_ple_conv with a per-slot history ring of (k - 1) x ngram + 1 rows). The
  n-gram table (10.7 GiB of IQ4_NL for Qwen4-35B) stays on the host: stage_meta hashes and decodes
  each row's n-gram rows and sends them in the step's meta ([R][ple_w] after ord), so no ABI
  change. upload_q4 takes the mixers (2 x n_layers + 1). Each Qwen4 block writes into a zeroed x
  that hc_combine folds into the streams; the head gathers the streams' res. q4_unsupported
  refuses the MoE split, the MTP block and a part that does not hold every layer.
  qwen4_ngram_rows moved to qwen4.h as a static inline for the module.
- Why: row 5-231 (Qwen4 on the GPU).
- Caveats: whole on one GPU only; Vulkan, the MoE split and MTP drafts are later rows. This
  commit alone caps the context at 2051 (the indexer's dense budget); the next commit lifts it.
- Verified: see the commit message.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  include/transformer/qwen4.h, src/transformer/qwen4.c, tests/test_cu_model.c.

### 2026-12-15: Qwen3.5/3.6 on CUDA (wip/w9-qwen4gpu, row 5-231's first commit)

- What: dense Qwen3.5/3.6 runs on a CUDA part, as on Vulkan (5-215), with the same state layout:
  rs [slot][linear layer][nv][128][128] and cs [slot][linear layer][k - 1][conv], F32, in the
  part's arena. cu_kernels.cu gains cu_q35_conv (a thread a channel), cu_q35_delta (a block of
  128 a v-head, the state column in registers) and cu_q35_gate. The kernels walk the step's rows
  in step order through a new meta array (ord: step row to device row), since stage_meta puts
  decode rows first. record_attn() hands a linear layer to record_linear(); full layers split
  wq's [Q | gate], rotate NEOX over attn_rope_dim unscaled and gate the attention output. The
  KV holds the full layers only (kvl of n_kvl). cu_model_fixed_bytes takes n_slots and counts
  the state per slot. Tensor parallel and kv_io refuse a recurrent model.
- Why: row 5-231 (Qwen4 on the GPU) needs Gated DeltaNet on CUDA; the lead gave the CUDA forward
  to this stream (w9-qwen35gpu keeps the rollback ops, ABI 25).
- Caveats: no drafts on a CUDA part yet (no seq_arm/seq_settle: spec is off with the reason in
  /v1/config's spec_note; Vulkan has the undo, 5-215), no CPU/GPU split, no state export.
  e2e_parallel's recurrent device leg passes either form. test_cu_model's part 17 checks a Gated
  DeltaNet model over its first 8 layers (the two GEMM paths drift apart with depth), and part 12
  on the 8-bit KV runs only where a third copy fits.
- Verified: see the commit message.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  include/cuda/cu_model.h, src/cuda/cu_backend.c, tests/test_cu_model.c, tests/e2e_parallel.sh.

### 2026-12-14: Qwen3.5/3.6 on Vulkan (wip/w9-qwen35gpu, row 5-215)

- What: dense Qwen3.5/3.6 runs on a Vulkan part. A Gated DeltaNet layer runs record_linear():
  the qkv, z, beta and alpha projections, q35_conv.comp (the causal conv1d and SiLU, a thread a
  channel), q35_delta.comp (L2-norm of q and k, the decay and beta gates, the delta rule, the
  gated norm; a workgroup a v-head, a thread a state column) and the out projection. The full
  layers split wq's [Q | gate] (q35_gate.comp), rotate NEOX over attn_rope_dim and gate the
  attention output. Each slot's recurrent state and conv history live in two part buffers (rs,
  cs); a row at position 0 reads zeros. The KV holds the full layers only. vk_model_fixed_bytes
  counts the state per slot (it takes n_slots; placement passes --parallel's slots).
- Why: row 5-215 (P0, agent models on the GPU).
- Caveats: a recurrent model on a device part drafts nothing (batch_core_spec_refusal, shown in
  /v1/config), as the device state has no undo yet (rollback ops: next commit, ABI 25); its
  kv_io returns -1 (no state export); the CPU's parts refuse Qwen3.5, so no CPU/GPU split;
  Qwen3.5-MoE and Qwen4 stay refused.
- Verified: see the commit message.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/q35_*.comp, src/gpu/vk_backend.c,
  src/engine/batch_core.c, src/api/api_info.c, src/backend/cpu_backend.c,
  src/cli/device_setup.c, src/cli/device_multi.c, tests/test_vk_model.c,
  tests/test_batch_core_preempt.c, tests/test_placement.c, tests/e2e_parallel.sh.

### 2026-12-13: GPUs take K-quant embedding tables the file keeps (wip/w9-qwen35gpu)

- What: vk_model_supported() and cu_model_supported() size a file-kept embedding row
  (embd_raw) at the model's width, cfg->dim, as embed_row() decodes it.
- Why: both asked gguf_row_bytes(type, 32), the bytes of a 32-element row, which is 0 for
  the K-quants' 256-element blocks, so every model whose loader keeps a Q4_K, Q5_K or Q6_K
  token_embd in the file (Qwen3.5-2B Q4_K_M's Q6_K table) was refused on both GPUs.
- Verified: supported_refusals in test_vk_model and test_cu_model take a file-kept Q6_K
  table; with the old check planted back, the Vulkan case fails.
- Affected: src/gpu/vk_model.c, src/cuda/cu_model.c.


### 2026-12-14: Gemma 4 31B on CUDA (wip/w9-gemma4, row 5-221 stage 1)

- What: cu_model takes the Vulkan commit's per-layer KV layout (`kv_ofs`, `pos_elems`) in its
  kv_store and attention kernels, kv_read/kv_write and its byte counts. attn_kernel<512> gives a
  lane two 16-byte chunks of a row and meets the warps one query head at a time (static shared
  memory under 48 KiB). V from K is a device copy of K's projection before its norm and RoPE;
  the V norm rides on the QK-norm kernel; `layer_output_scale` and the final soft-cap are
  cu_scale. cu_attention_rows stays 64 and 128 wide, so a two-shape part takes no prompt-block
  attention. The E2B/E4B, 26B-A4B and Gemma 2 soft-cap refusals stay; tensor parallel refuses
  Gemma 4.
- Why: P0 for v1 (row 5-221).
- Tests: the tiny Gemma 4 runs test_cu_model (F16 and Q8_0); new kv_io_check (the KV export
  against the CPU's cache, every layer's own shape); test_cu_ops' attention at 512 wide with
  groups of 8 and 1. The six plants each fail test_cu_model on the RTX 3070 Ti. The split
  attention and 8-bit KV bounds take Gemma 4's (unscaled queries over 512-wide heads carry the
  cuBLAS prompt steps' F16 rounding further: 3.1e-3 against 1.3e-3).
- Verified: floki RTX 3070 Ti (cuda-leg.sh): test_cu_ops 744/744, test_cu_model 690/690
  SmolLM2 and the tiny Gemma 4 (F16, Q8_0), e2e_gpu_split, e2e_cli_device cuda 8/0. 31B Q4_K_M
  whole on thor's RTX PRO 4000 (24 GB, sm_120, `--placement single`): greedy 3 chat prompts x 32
  tokens equal the CPU's text; KL to llama.cpp 1579b02's CPU on 40 chunks of 512 (each chunk a
  chat turn, base PPL 16.3) 0.0083, same top 97.9%.
  With 5-233's CPU part, `--gpu-layers 30` (layers 0-29 on the CPU, 30-59 on the card): greedy
  equals the CPU's text on CUDA (3 of 3) and on Vulkan (2 of 3; the haiku's near tie).
- Affected: src/cuda/cu_model.c, src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h,
  tests/test_cu_model.c, tests/test_cu_ops.c.

### 2026-12-14: Gemma 4 31B on Vulkan (wip/w9-gemma4, row 5-221 stage 1)

- What: vk_model runs Gemma 4 31B. Each layer has its own head width and KV head count
  (`layer_hd`, `config_layer_kv_heads`): the KV cache keeps per slot and position every layer's
  heads x width (`pos_elems`), a layer's block at `kv_ofs`; the kv_store and attention shaders
  take (kv_ofs, pos_elems) in the push constants where they took (layer, n_layers), the same
  arithmetic for one-shape models. Attention takes 512-wide heads: the shared Q row is sized by
  the HD spec constant, a second pipeline set (`p_attn_s`, `p_attn_gqa_s`) serves the sliding
  layers' shape, rope.comp's angle table holds 256 pairs, attn_reduce and qk_norm loop past
  LOCAL. V from K (no attn_v) is a device copy of K's projection before its norm and RoPE; the
  V norm rides on qk_norm.comp as more heads without a weight; `layer_output_scale` and the
  final soft-cap are scale.comp. kv_read/kv_write and the KV and fixed byte counts follow the
  per-layer shapes. A part with two shapes takes no prompt-block attention (attn_rows: 64 and
  128 wide only). The refusals for E2B/E4B (per-layer embeddings, shared KV, FFN widths),
  26B-A4B (experts beside the dense FFN) and Gemma 2's attention soft-cap stay.
- Why: P0 for v1 (agent models on the GPU, row 5-221); Gemma 4 ran on the CPU only.
- Tests: a tiny random Gemma 4 in 31B's layout (6 layers, 8 heads, 256/512 widths, 4/1 KV heads,
  layer scales 0.5-1.0; transformers fp32 -> llama.cpp's converter, F32/F16/Q8_0;
  `/scratch/davros/w9-gemma4/g4t/g4t.py`) runs test_vk_model; the CPU matches transformers on
  it at KL 1.5e-6. New: test_vk_model part 19 (the KV export against the CPU's cache, every
  layer's own shape, and a written slot stepping as the GPU's own). Six plants (soft-cap off,
  V norm off, out_scale off, V-from-K reading nothing, kv_ofs uniform, the 512 path taking 256)
  each fail test_vk_model on llvmpipe.
- Verified: arnold llvmpipe test_vk_model 462/462 on the tiny model (F32 and Q8_0), test_vk_ops
  708/708 UHD and 400/400 llvmpipe. Gemma 4 31B Q4_K_M on the UHD 630 (`--placement single`),
  greedy 3 chat prompts x 32 tokens: prompts 0 and 2 the CPU's text; the haiku parts at its
  second word. KL to llama.cpp 1579b02's CPU on 40 chunks of 512, each chunk a chat turn (raw
  wiki text puts the instruct model at PPL 13000; in a chat turn the base scores 16.3): 31B whole
  on thor's RTX PRO 4000 through the NVIDIA driver 0.0087 (8-bit activations) and 0.0081 with
  DAVROS_VK_IDOT=0 (f32 activations, the UHD's and llvmpipe's path); the UHD at 2-row steps on
  chunk 1 0.0063.
- [KNOWN] The UHD and llvmpipe have no accelerated integer dot products, so Q4_K and Q6_K run on
  f32 activations there, and on Gemma 4 their KL to an 8-bit-activation base (llama.cpp's CPU,
  davros's CPU) runs above the CPU's on some chunks. That distance does not measure error: on a
  tiny Gemma 4 Q4_K_M against transformers fp32, f32 activations come out closer than 8-bit
  ones (KL 0.4262 against 0.4285, paired 95% interval [-0.0030, -0.0016]).
- Not done: 31B on the UHD at long prompt steps (one 512-row FFN unit outlasts i915's
  preemption timeout: proposed row), E2B/E4B, 26B-A4B.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/{attn,attn_gqa,attn_rows,attn_reduce,kv_store,
  qk_norm,rope,scale}.comp, include/gpu/vk_model.h, tests/test_vk_model.c, tests/test_vk_ops.c.
### 2026-12-14: Strata and Basalt, surveyed and measured on thor (wip/w9-rivals, row 1-48)

- What: docs/research/llm-engines-survey.md 11.14-11.16 and two 6.2 columns (Strata v0.2.31,
  Basalt v0.7.3, each claim cited at its tag); docs/reports/rivals-thor-2026-12-14.md, the
  measurement on thor with llama.cpp v1.1.1 as the reference: Table A2 (Qwen3-Coder-30B-A3B
  Q4_K_M whole on the RTX PRO 4000: davros CUDA 0.38x/0.49x/0.57x llama.cpp at 1/4/16 requests,
  with an Nsight split per decode token), Table A1 (Qwen4-35B-A3B Q4_K_M at one request: davros
  CPU against llama.cpp CPU, llama.cpp GPU with CPU experts and Strata), Table B (each engine's
  own pack and defaults, with KL against one llama.cpp base).
- Why: owner question, 2026-12-14 ("where are we against Strata and Basalt").
- Found: davros's CUDA MoE router runs one thread per row (9.2 of 20.9 ms a token at one
  request; llama.cpp 0.15 ms), and its routed experts' decode GEMV is F32 (4.4 ms against
  llama.cpp's 2.0 + 0.7). Row 5-240 takes both.
- Verified: every engine built from source on thor with CUDA 13.0.88; runs under thor-hold.sh,
  waiting for a load under 4; A/A before the A2 A/B; evidence under /scratch/davros/w9-rivals/ev.

### 2026-12-13: the CPU part runs QK-norm and wide-head models (wip/w9-cpupart, ROADMAP 5.3, row 5-233)

- What: backend/cpu_backend.c's parts take a model with mc->has_qk_norm (Qwen3, Gemma 3, Gemma 4
  dense, Phi-3, OLMo 2 and the other wide-head files). Such a part keeps the model's own Config,
  weights and MoEConfig and runs transformer_forward_layers(l0, l1) with the layers' own indices;
  its slots hold the wide-head cache for [l0, l1) only (qwen3moe_run_state_alloc_layers). kv_io moves
  each own-KV layer's heads at its own width (Gemma 4); kv_bytes_per_pos counts the same. part_create
  refuses a range that cannot run alone: Gemma 4's per-layer embeddings past layer 0, a layer whose
  KV source is before the range, a slice of Gemma 3n. A routed-expert model without shared experts
  (Qwen3-MoE, Mixtral) runs the same way, its layers at their own indices (a Mixtral part's generic
  cache holds layers 0 .. l1 - 1; the CLI's CPU part starts at layer 0). supported() refuses shared
  experts, MLA and recurrent layers. device_note_kv_types names a wide-head CPU part's KV f32.
- Why: cpu_supported refused every QK-norm model, so --gpu-layers could not split Qwen3 or Gemma
  (Gemma 4 31B on an 8 GB card; w9-gemma4), auto served them on the CPU alone (5-153), and
  tools/kl_divergence had no CPU base for them.
- Dense models keep the view path (weights_layer_view, a Config of l1 - l0 layers): the generic
  KV cache is indexed from layer 0 and its ranges share the layer index with the view.
- kv_strategy's kv_bytes_per_token counts every layer when kv_layers >= n_layers, so the CPU
  part's byte count and the strategy's agree for any range.
- Tests: test_backend_split's model-free refusals (test_cpu_refusals), the wide-head kv_io layout,
  and the split's greedy text on 3 prompts x 32 tokens against one CPU part (test_split_text, Vulkan
  with F32 KV; CUDA with F16 KV); test_kv_bytes skips a backend that refuses the model (it ran
  part_create unchecked and crashed in Vulkan's upload on Gemma 4). test_backend_load's reference
  states come from run_state_alloc_model. e2e_gpu_split's QK-norm case expects auto to weigh the
  splits and --gpu-layers 14 to serve with both parts busy.
- Verified: test_backend_split's plants each fail alone (the split's CPU part without QK-norm:
  Qwen3-0.6B and Gemma 3 1B 6 checks each; Gemma 4's sliding layers at the global width: 3; kv_io
  sized by the widest layer: 4). Split text 3/3 prompts on llvmpipe (SmolLM2 F16, Qwen3-0.6B,
  Gemma 3 1B) and on CUDA (RTX 3070 Ti: Qwen3-0.6B, Gemma 3 1B). kl_divergence --device cpu on
  Qwen3-0.6B: a base whose CPU rerun scores KLD 0; on Gemma 4 31B, chunk 1 0.358 against
  llama.cpp's CPU base (llama.cpp's own CPU 0.359 after 3 chunks).
- Routed experts (step 2): test_backend_split on TinyMixtral (CPU split bits, KV sizes, kv_io, split
  text 3/3) and Qwen3-MoE tiny (the same, text 2/3 + a near tie of 0.10); e2e_moe_split 29/0;
  TinyMixtral --device vulkan --gpu-layers 6 on the UHD 630 gives the CPU server's reply.
### 2026-12-13: libxtc builds with its own configured flags (wip/w9-xtc1212)

- What: the `$(XTC_LIB)` rule clears `MAKEOVERRIDES`, so the `CFLAGS=...` that `make release`
  and `make debug` put on their sub-make's command line no longer reaches libxtc's own make
  through `MAKEFLAGS`. libxtc's objects compile with the flags its configure chose
  (`-std=c11 -D_DEFAULT_SOURCE -fPIC -pthread -DXTC_BUILDING_DLL`, plus davros's optimisation,
  arch and sanitizer flags passed at configure time), where they compiled with davros's
  (`-std=c99 -Wpedantic -D_POSIX_C_SOURCE=200809L`).
- Why: `build/xtc/make.log` held about 400 warnings (gcc 402 release, clang 321), nearly all
  C11 keywords under `-std=c99 -Wpedantic`, and no `-std=c11` at all; no warning count read
  that log.
- Affected: Makefile.

### 2026-12-13: shared experts on the GPU MoE path, Vulkan and CUDA (row 5-232, wip/w9-shexp)

- What: a MoE layer whose experts run on the device now runs its shared expert there too
  (Qwen2-MoE / Qwen1.5-MoE, and the shared expert of Qwen3.5-MoE, Qwen3-Next and Qwen4):
  gate, up and down uploaded as dense projections in the forms the dense FFN takes, the
  projections on mm()'s kernels, and Qwen2-MoE's gate logit (ffn_gate_inp_shexp . xb) in f32
  on the router's kernel. moe_combine (Vulkan shader, CUDA kernel) adds sigmoid(logit) times
  the shared output after the routed sum, moe_ffn.c's order. Both modules' refusals of
  shared experts and of the gate are gone; a shared expert type the upload does not take, a
  K-quant on a width that is not a multiple of 256, and a width past hidden_dim are refused.
- The MoE split: a host layer's shared expert runs on the host with its experts
  (moe_ffn_forward_rows_partial), the layer's experts and shared expert in one place.
- Not done: a layer with a shared expert does not stream its prompt steps (stream_layout,
  st_layout: `shortcut:` comments); the hot-expert cache's layers are host layers, so their
  shared expert is the host's.
- Tests: supported_refusals cases in test_vk_model and test_cu_model; a tiny random qwen2moe
  (8 experts, top 4, shared 512 wide; arnold /scratch/davros/models/w9shexp/q2mtiny-*.gguf,
  w9-shexp q2mtiny.sh) through test_vk_model, test_backend_split and test_cu_model. Plants
  (gate dropped, gate logit on the residual instead of the normed row, gate applied to the
  gate projection, the host's rows path without the shared expert) each fail.
### 2026-12-13: libxtc v2026.12.12, ABI 2.8.0 (wip/w9-xtc1212)

- What: the submodule moves from main `a3d44713` to the tag v2026.12.12 (`3dd5f293`, 47
  first-parent commits). `dist/version.in` reads 2.8.0 and `dist/release.in` 2026.12.12, so
  `davros --version` and `/debug/runtime` print `2026.12.12`. What davros can see: the child
  pump of an `xtc_xproc` channel waits for room in the root's mailbox instead of dropping the
  frame (`--isolate-engine`'s device process); the library's own messages (a DOWN, a reply)
  are never refused for a full mailbox; the simulator keeps per-pair delivery order (report
  40), which can move check-dst schedules. Nothing davros calls was renamed: no
  `xtc_exit_pid_deadline`, `xtc_proc_loop`, `xtc_unlink`, `xtc_xproc_link`,
  `xtc_net_unix_recv_creds` or `xtc_io_poll` in src, include, tests or tools, no switch over
  `xtc_err_t` (the two new enumerators), and davros runs no coroutine tasks, so the coroutine
  wait fixes (`xtc_accel_wait_fence`, `xtc_blocking_run`) do not reach it. No davros code has
  to change for the bump.
- Affected: third_party/libxtc, CHANGELOG.md, docs/ai/project-overview.md.

### 2026-12-12: no fixed 600 MB ceiling on the Qwen3.5 family's attention KV (wip/w9-qwen4idx)

- What: q35_run_state_alloc() allocates the context it is given; the loaders no longer lower
  cfg->seq_len to a smaller state. --ctx-size and select_kv_strategy() decide the context.
- Why: the ceiling guarded against the sizer's old head width and MemAvailable's self-count,
  both fixed (ae83c0a77, true_room 5-161/5-177 B); it held Qwen4-35B-A3B to ~12.6k tokens.
- Tests: test_qwen35_context_is_the_state sets 300 positions through the sizer and loads a
  2.4M-position context past the old ceiling (fails with the ceiling planted back);
  DAVROS_TEST_Q35_KV_BYTES is gone; e2e_completions' Qwen3.5 leg uses --ctx-size 512.

### 2026-12-12: Qwen4's sparse attention indexer (row 5-203, wip/w9-qwen4idx)

- What: transformer/qwen4_qsa.c runs the indexer of each Qwen4 full-attention layer: a raw key
  per position, a pooled key (mean of 4 raw keys, k_norm, rotated at the block's first cell) per
  complete block, the per-query block scores (sum of rectified head dot products) and the top
  indexer.top_k / ratio blocks plus the incomplete tail. q35_full_rows attends over the picked
  cells; while every complete block fits the budget the dense loop runs unchanged.
- Why: the loader capped Qwen4 at 2048 tokens, where dense and sparse attention agree.
- Where the state lives: RunState.q4_qsa, per position (raw) and per block (pooled), in the
  slot's state, not in the batch core's KV pool. Qwen4 is recurrent, so it has no prefix reuse,
  prompt store, disk checkpoints or device parts that would need to carry the keys (no DvKvIo
  or format change). Positional storage means rejected draft rows leave nothing to undo: a row
  rewrites its own position and the row that completes a block pools it.
- Ties between equal block scores go to the earlier block (llama.cpp's top_k leaves them
  unordered).
- Tests: test_gguf_loader_checks test_qwen4_sparse_attention_pick (a scalar reference, a
  rewrite of positions as a rejected draft does, a zero query's ties) and
  test_qwen4_sparse_matches_dense_below_budget (bit-identical logits below the budget).
### 2026-12-12: served models get their trained context, sized from free RAM (wip/w9-servedctx, row 3-125)

- What: served_model_load() sizes the context in a LoadCtxFn (load_gguf_model_ctx(), called
  after the weights are mapped): the ModelLoadSpec's ctx_size, else --ctx-size, else the KV
  sizer's tier, capped by kv_strategy_size() at --kv-ram-fraction of the free RAM less the KV
  the primary and the other served models hold (ApiContext.models_kv_bytes), and the true room.
  The slots share that budget's positions. On the CPU the model's files and KV must fit
  model_registry_room() (budget less pinned models): cut to fit with a warning, refused below
  512 tokens with MODEL_LOAD_NO_ROOM (409). The load answer and /v1/models add
  trained_context_length.
- Why: SERVED_MODEL_CTX_MAX held every served model to 8192 tokens (user report on thor).
- Verified: see the commit message.
- Affected: src/api/served_model.c, src/cli/model_load.c, src/kv_cache/kv_strategy.c,
  src/engine/model_registry.c, src/cli/main.c, src/cli/args.c, tests/e2e_models.sh.

### 2026-12-12: a chat body that fails inside a message no longer leaks its content (wip/w9-apifix, row 1-41)

- What: chat_request_free() also frees the slot after the last counted message, and
  parse_messages frees a message's content before a repeated "content" replaces it.
- Why: parse_messages counts a message only at its closing '}', so a parse error after a
  message's "content" (or its content parts) returned with that copy in an uncounted slot; and
  a second "content" overwrote the first copy. The 1-41 fuzz_json campaign found both.
- Verified: tests/fuzz/corpus/json/crash-message-leak-on-parse-error and
  crash-message-content-twice, each of which LSan reports without its half of the fix.
- Affected: src/api/json_parse.c.

### 2026-12-12: fuzz_json reaches the Ollama translations (wip/w9-apifix, row 1-41)

- What: tests/fuzz/fuzz_json.c's parse_dialects() runs dialect_ollama_to_chat() as /api/chat
  and /api/generate, and ollama_embed_to_openai(); make_corpus.py adds Ollama seeds.
- Why: the Ollama routes take no API key, and no harness reached their body parsers
  (w9-fuzz P7).
- Verified: the replay of the json corpus; the 1 h clang campaign (see the commit).
- Affected: tests/fuzz/fuzz_json.c, make_corpus.py, corpus/json, README.md.

### 2026-12-12: the GBNF work bound is 2M stack operations a call (wip/w9-apifix, row 3-118)

- What: GBNF_MAX_WORK (include/sampling/gbnf.h) drops from 20M to 2M.
- Why: one call could spend up to 20M operations (about 200 ns each on arnold and meh), and
  `root ::= .?**{2000}+` spent 1.3 s a call (6.2M), so a request could spend that on every
  token (w9-fuzz P4). The largest per-call
  work measured for grammars a client writes (a probe copy of gbnf.c logging each call's
  work): e2e_tools 89k to 128k on Qwen3-0.6B and Qwen3.5-0.8B; 16 tools of 8 typed parameters,
  a 60-property schema and an anyOf schema through the server 131k; 32 tools of 12 parameters
  on Qwen3's vocabulary 215k (96 tools pass the grammar's size limits first); review F6's anyOf
  of 200 objects and a nested schema under 132k; the unit tests 20k at most. 2M is about 10x
  the largest.
- Verified: test_gbnf's test_work_limit (a grammar needing between 2M and 20M fails with "too
  much work per token"), passing under the old bound; the A/B in the commit message.
- Affected: include/sampling/gbnf.h, tests/test_gbnf.c.

### 2026-12-12: the Responses API carries a tool's strict (wip/w9-apifix, row 3-124)

- What: api_dialect.c's map_tools copies a flat Responses tool's `strict` into the chat tool's
  `function`, where tools_strict() (row 3-110) reads it.
- Why: it was dropped, so a strict tool whose schema the grammar cannot take ran unconstrained
  under /v1/responses instead of being refused.
- Verified: test_api_dialect and an e2e_tools responses case, each failing without the copy.
- Affected: src/api/api_dialect.c.

### 2026-12-12: a Qwen3-Coder bare call whose value holds "</function>" (wip/w9-apifix, row 3-122)

- What: qwen_bare_try (api/tool_calls.c) tries each "</function>" in turn, up to 8, and
  takes the call at the first one after which it reads; with none it holds the call for more.
- Why: the call ended at the first "</function>", so a value holding the tag (code that
  writes it) made the call read as content. llama.cpp reads a value up to its "</parameter>".
- Verified: a test_tool_calls case, failing in every split with only the first tried.
- Affected: src/api/tool_calls.c.

### 2026-12-12: a schema, tool parameters or regex that is not UTF-8 is refused by name (wip/w9-apifix, row 3-117)

- What: json_value_bad_utf8() (api/json_value.c) finds the first key or string of a tree that
  is not UTF-8 and gives its path; json_schema_to_gbnf() and tools_normalize() refuse with it.
  regex_gbnf.c's rx_utf8 also refuses overlong forms, surrogates and code points past U+10FFFF.
- Why: json_value_parse keeps a raw string's bytes as sent, and the GBNF compiler's "line N:
  invalid UTF-8" was the client's only message, naming a grammar line it never wrote (w9-fuzz
  P1). The check sits at the schema compile, not in json_value_parse: the parser reads every
  request body (and a model's tool-call arguments), and there a refusal would turn any stray
  byte in a message into a 400.
- Verified: test_json_schema, test_regex_gbnf and test_tool_calls cases, each failing with the
  check planted out; fuzz_schema and fuzz_regex no longer excuse "invalid UTF-8", with three
  new corpus inputs.
- Affected: src/api/json_value.c, json_schema.c, tool_calls.c, src/sampling/regex_gbnf.c.

### 2026-12-12: the disk store's server reads its directory masked in every callback (wip/w9-apifix, row 3-116)

- What: kvstore.c's on_init and on_info run under xtc_mask_enter()/xtc_mask_leave(), as
  on_cast and on_call already did.
- Why: a kill that landed inside on_init's kv_disk_open scan unwound with the half-built
  index not yet in k->disk, so no later init or terminate freed it (4288 B per hit in the
  store DST's 1000-seed sweep, seed 0x344b9addb2edba00 alone). on_info reaches the same scan
  through pending_settled.
- Verified: the seed is pinned in tests/dst/kvstore.c, where LSan fails check-dst on it with
  the old on_init.
- Affected: src/kv_cache/kvstore.c, tests/dst/kvstore.c.

### 2026-12-12: the CUDA MoE split streams its prompt steps' host experts to the GPU (wip/w9-cudamoe)

- What: cu_model.c's split part copies a host layer's router, experts and GPT-OSS biases
  (st_layout) into a device buffer for each prompt step of st_rows rows or more and runs that
  layer's FFN on the device's expert kernels (record_streamed, record_st_ffn); the host fills
  the next layer's pinned staging buffer (st_fill, on DvHostFfn.par) while the GPU runs the
  copy and FFN before it. st_probe measures the crossover at create as vk_model.c's
  stream_probe. part_layout and cu_model_fixed_bytes count the set's buffer and the expert
  scratch; cu_model_fixed_bytes takes the DvHostFfn.
- Why: row 5-223. The CUDA split ran every prompt row's host experts on the CPU: 6.2 s to the
  first token of a 260-token prompt on GPT-OSS-20B at --n-cpu-moe 16 (llama.cpp 0.65 s).
- Verified: floki A/B (6 rounds + A/A): c1 2.55x, c4 3.25x, TTFT 6189 -> 858 ms;
  test_cu_model part 20.
- Affected: src/cuda/cu_model.c, src/cuda/cu_backend.c, include/cuda/cu_model.h,
  tests/test_cu_model.c.

### 2026-12-12: the MoE split's CUDA fit counts the copies the part gets (wip/w9-cudamoe)

- What: placement_moe_split_own() takes the probe part's backend count plus the runtime's
  bytes where the device lost more than that; a context cut below the host's warns on stderr,
  and refuses the start with --ctx-size given (device_ctx_cut()).
- Why: row 5-224. The probe's elastic cuBLAS F16 copies (1.41 GB on GPT-OSS-20B at 7.89 GB free)
  counted as fixed: --n-cpu-moe 14 cut every request to 256 positions, silently.
- Verified: floki probe at N=16/14/12; test_placement; e2e_gpu_split.
- Affected: src/cli/device_setup.c, src/cli/device_multi.c, src/engine/placement.c,
  include/engine/placement.h, include/cli/device_setup.h, src/cli/main.c, src/cli/args.c.

### 2026-12-12: Qwen3-Coder's call without <tool_call> arms the lazy grammar (wip/w9-qcoder2)

- What: under Qwen3-Coder's template (tool_template_bare_calls()), the lazy grammar's trigger
  takes a second word, "<function=", which arms once a name and ">" follow it; the grammar's
  Qwen XML root also starts at "<function=" name, ending at "</function>". GbnfTrigger gains
  `alt` (a literal; arm_at ends its name), so no per-request strings are owned.
- Why: row 3-119 parsed the bare call but it ran unconstrained under tool_choice auto, as
  3-108's trigger was only "<tool_call>". An unoffered name arms and the grammar refuses it, so
  that text stays free (gbnf_lazy_feed returns 1), as "<function=notatool>" must.
- Verified: see the commit message.
- Affected: include/sampling/gbnf_lazy.h, src/sampling/gbnf_lazy.c, src/api/tool_calls.c,
  include/api/tool_calls.h, src/api/http_server.c, tests/test_tool_calls.c.
### 2026-12-12: a stale grammar prefetch job no longer frees the state while another walks it (wip/w9-lazy2)

- What: prefetch_run() in sampling/gbnf.c sets `walking` only when it takes the pending mask;
  a job that finds nothing pending leaves the flag alone.
- Why: it wrote `walking = pending`. With two pool threads, two jobs of one state can run at
  once, and in either order one clears `walking` under the other's walk: a stale job (its mask
  claimed) finding nothing pending while the newer job walks, or a stale job taking the newer
  job's pending mask and the newer job then finding nothing pending. The next gbnf_state_* call
  then changed the state under that walk. Found by the 3-108 x 5-193 case in test_tool_calls (a
  lazy grammar armed after free text): TSan reported intern_out() racing with itself, and ASan
  leaked a state's per-state tables. test_gbnf pins the pool to one thread, which never runs
  two jobs at once, so its prefetch test could not see it.
- Verified: see the commit message.
- Affected: src/sampling/gbnf.c.

### 2026-12-11: Anthropic /v1/messages/count_tokens (wip/w9-lazy, row 3-109)

- What: `POST /v1/messages/count_tokens` translates the body as /v1/messages does (no
  max_tokens), builds the job, and runs the session's own prompt build (gen_session_prepare:
  template render and tokenization) on the blocking pool; answers {"input_tokens": N}.
- Why: seven engines serve it and Claude Code calls it (w9-agent survey, P-1).
- Verified: test_api_dialect; e2e_dialects checks the count equals /v1/messages's
  usage.input_tokens for a text body and a body with tools and a system prompt.

### 2026-12-11: tool-call grammar under tool_choice auto (wip/w9-lazy, rows 3-108, 3-110)

- What: a lazy grammar (sampling/gbnf_lazy.{h,c}): the reply samples freely while a watcher
  looks for the format's call marker in its text; at the marker a GbnfState of
  tool_grammar_lazy()'s grammar starts, fed the text from the marker, and constrains the call
  until it may end, then the reply is free again. Triggers per format in tool_grammar_trigger():
  each format's own marker; harmony's ` to=functions.` outside message bodies; Llama 3's
  `{"name"` and Llama 4's `[name(` at the reply's start only (their parsers read a call only as
  the whole reply); Command-R's whole `Action:\n```json` opening. `<|python_tag|>` calls stay
  free. A reasoning block at the reply's start never arms it. tools[].function.strict (3-110)
  folds in: a schema the grammar cannot take leaves auto unconstrained unless a tool is strict
  (then 400). The DeepSeek call grammar also takes the V3/R1 fenced form.
- Why: the w9-agent trial (P-12): Qwen2.5-1.5B under auto wrote `{{"name": ...}}}}` and davros
  returned it as content (0/2 calls; llama-server, lazy, 2/2).
- Verified: test_tool_calls (lazy grammar per format, the doubled-brace reply through
  gen_session) with plants; e2e on arnold (every e2e_tools leg, the trial's request, the agent
  set); text replies byte-identical to master; decode A/B on floki (report-draft.md).

### 2026-12-12: the CLI's --prompt with a GPU --device runs on the CPU when no layer is placed (wip/w9-cliauto, row 5-226)

- What: cli_device_up() in src/cli/main.c returns 2 when device_setup() left no device part
  and no prefill part (--gpu-layers 0, or --placement auto picking the CPU alone), after
  tearing its context down; main() then leaves CliAppModel.dev NULL and the prompt runs on
  the CPU CLI's own path (cli_job_run).
- Why: with --parallel 1 and no part, start_parallel() makes no batch core, so
  cli_prompt_run() refused and the CLI exited 1 with "the engine did not run the generation"
  (row 5-11 brought it in; auto picks the CPU alone on a UHD 630 for SmolLM2-1.7B, and on
  llvmpipe for any model).
- Tests: tests/e2e_cli_device.sh case 4 (--gpu-layers 0, and auto's CPU-alone pick from a
  placement cache entry the test rewrites): exit 0, Paris, the CPU CLI's text.

### 2026-12-11: Qwen3-Coder calls without the opening <tool_call> (wip/w9-qcoder, row 3-119)

- What: tool_template_bare_calls() (TOOL_FMT_QWEN_XML under a template without "<think>",
  llama.cpp's qwen3-coder.cpp:13,21 test) sets ToolStream.bare_calls (http_server.c). Then
  scan_qwen_bare() starts a call at "<tool_call>" or the full "<function=N>" of an offered tool,
  whichever comes first, holding back a partial prefix of either; qwen_bare_try() reads the call
  with QX_XML's xml_call() up to "</function>" and takes a "</tool_call>" after it if written.
- Why: Qwen3-Coder-30B-A3B often writes prose and then the call without <tool_call>; davros
  returned it as content with finish_reason stop and pi stopped after one turn (reported on thor).
  llama.cpp takes the bare opener for Qwen3-Coder only (qwen3-coder.cpp:177-181).
- Verified: test_tool_calls (prose then a bare call, with and without </tool_call>, every split;
  "#include <functional>", an unoffered name and a malformed bare call stay content; no bare
  calls without bare_calls; only Qwen3-Coder.jinja of the Qwen XML templates takes them). The
  user's request on thor's CPU (Qwen3-Coder-30B-A3B Q4_K_M, temperature 0): master 31013ec91
  answers stop with the call in content, the fix answers tool_calls bash {"command":"ls *.h"},
  streamed and not.

### 2026-12-11: GPT-OSS-20B against llama.cpp at one config on an 8 GB GPU (wip/w9-gpufam, item 3)

- What: docs/reports/gpt-oss-20b-floki-llama-2026-12-11.md. No code change.
- Why: the head's comparison rule (identical config first). On floki's RTX 3070 Ti with the
  experts of layers 0-15 on the CPU in both engines, davros CUDA serves 0.26-0.29x llama.cpp
  v1.1.1 CUDA and 0.35-0.38x its Vulkan build at c1, c4 and c16 (six rounds, slower in all).
  The report places the gap in the CUDA split's CPU side and records two findings: davros
  Vulkan refuses GPT-OSS beside the split (expert biases), and the CUDA split's fit counts the
  probe part's cuBLAS copies as fixed bytes, cutting the context at --n-cpu-moe 14.
- Affected: docs/reports/.

### 2026-12-11: moe_mm skips other experts' entry columns by subgroup (wip/w9-gpufam-skip, row 5-205)

- What: in moe_mm.comp the threads of a pair of entry columns are consecutive (tx = lid / 16),
  so a subgroup whose columns all belong to another expert than the tile's skips the inner
  multiply-add loop. Each kept output sums the same products in the same order.
- Why: a tile holds up to 32 entries of one expert, and a step with few entries an expert
  (GPT-OSS at 32 rows: 4 entries for most of its 32 experts) masked most of a tile's columns
  while every thread still ran their multiply-adds.
- Verified: floki RTX 3070 Ti, test_vk_prefill prompt step, 6 rotated rounds, master built
  twice for the A/A: GPT-OSS-20B 32 rows -45.0% (A/A 0.01%), Qwen3-30B-A3B 16 rows -48.5%
  (0.09%), 64 rows -40.8% (0.39%). test_vk_ops on the UHD 630 and llvmpipe (moe_mv against
  moe_mm, the split-against-unsplit bit compare).
- Affected: src/gpu/shaders/moe_mm.comp.

### 2026-12-11: Gemma 3 on Vulkan and CUDA (wip/w9-gpufam, row 5-13)

- What: vk_model and cu_model run Gemma 3: the sqrt(dim) embedding scale on the embedded row,
  the post-attention and post-FFN norms (x += rmsnorm(wo . att) and rmsnorm(w2 . h), the CPU's
  order), act_type 2 (GeGLU in its tanh form, ffn.c's ffn_activate) in silu_mul.comp and
  act_mul_kernel, the query scale Config.attn_scale, and the sliding layers' own RoPE table
  (rope_freq_swa over the whole head, unscaled, as qwen3moe_attention.c's q3_rope_rotate).
  vk_model_fixed_bytes counts that table. The supported checks lift the post-norm, GeGLU and
  sliding-RoPE refusals; soft caps (Gemma 2, 3n), Gemma 4's per-layer pieces, a post-FFN norm
  after routed experts, the sliding table with a partial rotary width, and on CUDA post-norms
  under tensor parallel stay refused.
- Why: P0 item 3 for v1 (the agent families on both GPU backends); Gemma 3 ran on the CPU only.
- Tests: test_cu_model's dense parts take the first 8 tokens of a fixed sentence in the
  model's own tokenizer (test_vk_model's prompt_tokens). SmolLM2's ids, which they used, are
  junk in Gemma's vocabulary: a per-layer probe (one GPU part per layer against
  transformer_forward_layers, on llvmpipe and the RTX) found every layer's own error at
  1.5-9.7e-05 and the F16 cache's rounding growing to 3.7e-03 of the logit range over 26 layers
  on those ids, 6.8-8.0e-05 on the sentence's. No bound changed.
- Verified: floki RTX 3070 Ti, google_gemma-3-1b-it Q8_0: test_vk_model 871/871, test_cu_model
  540/540; Gemma greedy CPU against --device vulkan (arnold llvmpipe) and --device cuda (T4),
  3 prompts x 32 tokens, identical. Six plants each (GeGLU, both post-norms, the sliding RoPE
  table, the embedding scale, the attention scale) fail test_vk_model and test_cu_model on
  gemma.
- Affected: src/gpu/vk_model.c, src/gpu/shaders/silu_mul.comp, src/cuda/cu_model.c,
  src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, tests/test_vk_model.c,
  tests/test_cu_model.c.

### 2026-12-10: GPT-OSS on CUDA (wip/w9-gpufam, row 5-13)

- What: cu_model runs GPT-OSS as vk_model does. cu_moe_route takes the router's logit bias and a
  gating (0 softmax, 1 sigmoid, 2 the top k raw logits then a softmax of those k, moe_router.c's
  SOFTMAX_WEIGHT); cu_moe_bias adds each pick's expert bias after gate and up (sorted rows) and
  after down (scattered rows); act_mul_kernel's act 3 is moe_experts.c's swiglu_oai. MXFP4 experts
  (CU_WT_MXFP4) are relaid at upload, not converted: plain_host splits GGUF's 17-byte blocks into
  every block's 16 code bytes, then every block's E8M0 byte, so load16 reads a 16-element chunk as
  one 16-byte load and decodes the low or high nibbles; cu_moe_gemv and cu_moe_gemm (tensor cores)
  both take it through load16. The file-kept Q8_0 embedding decodes a row at a time through the
  host's dequant (embed_row), as the CPU's embed_token_raw. cu_model_supported lifts the gating,
  bias, MXFP4 and act 3 refusals; a selection-only bias (DeepSeek-V3) and act 3 in a model with
  dense FFN layers stay refused.
- Why: P0 item 3 for v1 (the agent model families on Vulkan and CUDA); GPT-OSS was refused on
  CUDA after it ran on Vulkan.
- Tests: test_cu_ops part 9 (test_vk_ops' test_gpt_oss_moe ported: picks exact, weights, biases
  and swiglu_oai within 6e-8; MXFP4 experts through the GEMV and the tensor-core GEMM against
  tn_dequant_mxfp4 in double, 6.5e-8 and 1e-7); test_cu_model supported_refusals (GPT-OSS taken;
  a selection bias, dense act 3 and a file-kept table with no uploadable head refused).
  GPT-OSS-20B MXFP4 greedy, CPU against `--device cuda --placement single` on a T4 (all 24
  layers and the experts on the device, 13.29 GB), 3 prompts x 32 tokens: identical. After the
  rebase onto 5-181 (the biases in moe_rows on both expert kernels, the gating and bias in
  record_moe's route): floki RTX 3070 Ti test_cu_ops 652/652, test_cu_model SmolLM2 681/681 and
  Qwen3-0.9B-A0.6B 180/180 (parts 9b and 18), e2e_batch_invariance CUDA MoE leg at
  E2E_BI_MBT=64, GPT-OSS-20B greedy with `--n-cpu-moe 16` identical to the CPU.
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  tests/test_cu_ops.c, tests/test_cu_model.c.

### 2026-12-10: the KV true room counts the read set's granules, the pass scratch and the reclaim reserve (wip/w9-cpufix, row 5-177)

- What: one function, true_room() in kv_strategy.c, behind select_kv_strategy_w() and
  kv_strategy_budget_tokens(): free less the mapped read set, less the largest forward
  pass's scratch (spec_batch_scratch_bytes at KVStrategyOptions.pass_rows: --parallel-batch,
  or generate_prefill_rows() if larger), less kv_reclaim_reserve() (the zones' high watermarks
  from /proc/zoneinfo, less the boost in force that their "high" lines include, times 1 +
  vm.watermark_boost_factor / 10000). The loader counts the read
  set as the mapped_file_granule() units (2 MiB on Linux, by file offset) its whole tensors
  touch, each once. The cap is still min(master's cap, true room): it can only lower a cap.
- Why: with the hint fixes above, master's cap on the 30.8 GiB c7i (4127-4168 tokens) still
  paged 1 run of 7: the 3905 MiB read set is held in 2 MiB folios (4255 MiB resident, 4400 MiB
  granule union), and the reserve (213 MiB) and scratch sit beside it. --ctx-size 4000 and
  3850 were clean 3 of 3 each.
- Open: row 5-177 is not closed. 5 runs at this change's earlier form were clean, but it
  counted the zones' boost twice; with the boost counted once those inputs give master's cap
  in 4 of the 5, so the c7i run must be repeated (banjo).
- Unchanged: FreeBSD, illumos, macOS, Windows (no true room; kv_reclaim_reserve() is 0).
  Hosts where the weights fit keep master's cap to the token (60% of free binds first).
- Tests: test_kv_cache test_strategy_true_room_terms (fixed inputs: a 30 GB c7i cut, a
  c7i.8xlarge-sized and an arnold-sized room at master's cap), test_reclaim_reserve_parse
  (arnold's boosted zoneinfo: the boost comes off once); test_gguf_loader_checks
  x8_kv_count_child (byte granule: the 5-161 counts; 2 MiB: shared granules once).

### 2026-12-10: populated mappings stay in the LRU, released tensors leave the cache (wip/w9-cpufix, row 5-177)

- What: mapped_file_open() puts POSIX_MADV_RANDOM only on a lazy mapping (populate off:
  --expert-stream); a populated one gets WILLNEED only. mapped_file_release() also drops the
  range's page cache (posix_fadvise DONTNEED after the MADV_DONTNEED, Linux): open mappings are
  kept in a 64-slot table (base, size, fd) so the release finds the file range behind a pointer.
- Why: on Linux reclaim ignores the accessed bits of a VM_RAND_READ mapping (vma_has_recency()
  in mm_inline.h, used by folio_referenced() and the MGLRU walk), and MADV_DONTNEED unmaps a
  converted tensor's pages but leaves them in the page cache. Gemma 4 31B Q4_K_M x8 on a 30.8 GiB
  c7i: after the load 11.5 GB of the 355 repacked projections' pages sat in Inactive(file) while
  the 3.9 GiB the forward pass reads from the mapping aged like cold cache; master decoded at
  0.03 tok/s even at --ctx-size 2048 (KV 8 GB under the cap) in 3 of 5 runs, with MemAvailable
  10.3 GB. drop_caches after the load (a stand-in for the fadvise) made 3 of 3 runs at master's
  cap clean; no RANDOM alone still paged 2 of 2 at the cap.
- Checked: mapped_file_fault_check() turning the hints back on re-enables only
  mapped_file_willneed()'s WILLNEED; nothing re-applies RANDOM (test_mmap rand_read_child).
  Unchanged: Windows (no change), macOS, FreeBSD, illumos (the same posix_madvise calls).
- Tests: test_mmap rand_read_child (smaps VmFlags "rr": a populated mapping has none, a lazy
  one has it, and the hints coming on leave the populated one alone); test_startup_paths
  test_release_drops_rss (mincore: a released, written-back file leaves the page cache).

### 2026-12-10: the Qwen3-30B-A3B fixture leaves out its 2 largest-KL rows (wip/w9-cpufix, row 1-01)

- What: tests/eval/qwen3-30b-a3b-q4_k_m.json limits.outliers 2; the limits stay 0.028 / 1.41.
- Why: the "floki only" failure (0.0275 / 1.498 at 8fea55fe) is the old tree's gcc builds on any
  host (arnold gcc 16 is bit-identical to floki gcc 14); its clang builds pass (0.0195 / 0.681,
  the arnold row in eval-2026-11-29.md). Not VNNI, -march, FMA contraction, calibration or
  threads (floki, each bit-identical). The gcc and clang dumps first differ at layer 0's fused
  MoE output by 1e-7 relative; router near ties carry it to unicode positions 26 and 27, where
  llama.cpp's own A/A max is 0.469. Without those two rows every build measured sits at mean
  0.0076-0.0116 and max 0.14-0.37; a skipped top-k renormalization still fails (0.54 / 10.4).
- Known: a 5% RoPE base error passes this fixture with and without the change (short cases).

### 2026-12-11: DeepSeek-V3 / GLM nextn layers as a draft (wip/w9-mtp, row 5-200)

- What: `gguf_nextn_view()` reads a deepseek2 file that keeps its nextn layer
  (nextn_predict_layers 1, `blk.<N-1>.nextn.eh_proj`) as that layer's one-layer model: the
  trunk's layers hidden (names starting with '~'), the layer as layer 0, its
  `nextn.shared_head_norm`, `shared_head_head` and `embed_tokens` (when present) as
  `output_norm`, `output` and `token_embd`; the DeepSeek-2 loader reads `nextn.eh_proj`,
  `enorm` and `hnorm` into `TransformerWeights.nextn`. `nextn_rows()` (transformer/nextn.c)
  runs it as llama.cpp's deepseek2 graph_mtp does: eh_proj([enorm(e) | hnorm(h)]) into the
  layer and its head; h is the trunk's final-normed hidden of the row before, and the layer's
  own final-normed hidden is the next step's h. The batch core's MTP draft has two kinds
  (`MTP_QWEN4`, `MTP_NEXTN`); a nextn kind takes every row's final-normed hidden from the
  trunk's step (`row_hidden`/`hidden_out`, which pooled rows read back from it).
  `--draft-model` names the model's own file; it is mapped twice and shares the page cache.
- Why: row 5-200, P1 item 9: the MTP heads DeepSeek-V3/R1 and GLM-4.5/4.7 ship.
- Tests: test_gguf_loader_checks' `test_deepseek_nextn_view` (the trunk keeps its layers, the
  view loads the layer with its eh_proj and norms, its rows run); planting out the view or the
  eh_proj load fails it. e2e: GLM-4.7-Flash-MTP Q4_K_M with its own file as draft gives
  `--spec off`'s text and logprobs, 71 drafts, 61 kept; pairing the layer with zeros instead of
  the trunk's hidden keeps 0 of 22, which the leg fails.
- Measured (arnold, 8 threads pinned, --parallel 4, 64-token replies, 6 rounds rotated, paired
  to --spec off; GLM-4.7-Flash-MTP Q4_K_M, --spec-tokens 3; load 13-23): the nextn draft runs
  at 0.95x [0.87, 1.03] at 1 request (85% kept) and 0.87x [0.81, 0.95] at 4 (90% kept);
  prompt lookup 0.97x and 0.92x; A/A 1.08 and 0.82. It does not pay on the CPU; it is opt-in
  (--draft-model), so no default changes.
- Not covered: EAGLE-3 draft models (stage-3 handoff in /scratch/davros/w9-mtp/).

### 2026-12-11: Qwen4's MTP block as a draft (wip/w9-mtp, row 5-204 part 3)

- What: `gguf_qwen4_mtp_view()` reads ggml-org's MTP sidecar (`mtp-*.gguf`: arch qwen4exp,
  block_count N with nextn_predict_layers 1 and only `blk.<N-1>.*`) as a one-layer
  full-attention Qwen4, its `nextn.hc_head_*` as the head mixer; the Qwen4 loader also reads
  `nextn.eh_proj`, `enorm` and `hnorm` (`Qwen4Weights.mtp_*`). `load_gguf_model` applies the
  view to every non-primary load, so `--draft-model` takes the sidecar. `qwen4_mtp_rows()` runs
  the block (llama.cpp qwen4exp.cpp graph_mtp): eh_proj of [enorm(embedding) | hnorm(h)_s] per
  stream, hnorm one RMS over all hc * dim, the layer's hc mixers, attention and MoE, then the head
  mixer. `SpecBatchScratch.hc_res_out` hands out the trunk's streams before its head mixer. The
  batch core (`bc->mtp`): every CPU step runs the rows pass for the streams; `mtp_process` runs
  each session's kept rows through the block after consume (row j paired with the trunk's
  streams of row j - 1), and `mtp_propose` chains drafts at plan (the first from the slot's
  kept streams, the next from the block's own). `/v1/config` `spec` reports `mtp`.
- Why: P0 item 4, the MTP head Qwen4 ships for speculative decoding.
- Measured (arnold, i7-8850H, 8 threads pinned, Qwen4-35B-A3B Q4_K_M with the Q8_0 sidecar,
  `--parallel 4`, 64-token replies, 6 rounds rotated, paired to plain decode): c1 1.19x [1.10,
  1.28] with 85% of drafts kept, c4 0.99x [0.95, 1.04] with 90%; prompt lookup 1.09x and 0.85x.
  A/A 0.98 and 0.93. At 4 requests the CPU's verify rows cost what the drafts save.
- Tests: test_gguf_loader_checks' `test_qwen4_mtp_sidecar` (the view, the block's weights, its
  rows; planting out the view or the eh_proj load fails it); e2e_parallel's recurrent leg with
  Qwen4-35B-A3B Q4_K_M and its Q8_0 sidecar: `--spec off`'s text and logprobs with 42 of 47
  drafts kept; planting out `mtp_process` gives no drafts, and pairing the block with streams
  that are not the trunk's keeps 4 of 30, which the leg's floor (more than half kept) fails.

### 2026-12-10: Qwen4 takes drafts: the n-gram embedding steps back too (wip/w9-mtp, 5-204 part 2)

- What: the rollback record (`Q35Rollback`) gains Qwen4's n-gram embedding part
  (`qwen4_rollback_reserve`): the predecessor tokens and conv history before the draft rows,
  and each draft row's token and conv sample, recorded in `ple_apply`. `qwen35_rollback_settle`
  calls `qwen4_rollback_settle`, which rebuilds `q4_prev` and `q4_hist` as the kept rows leave
  them. `transformer_spec_rollback()` now allows Qwen4 and takes the MoEConfig only.
- Why: Qwen4's MTP draft needs the verifier to undo rejected rows in all of Qwen4's state, the
  n-gram embedding's history as well as the DeltaNet layers.
- Tests: test_gguf_loader_checks' live qwen4exp case settles 3 draft rows at 0-3 kept and
  compares the next row's logits with a state that ran only the kept rows (within 1e-5 of the
  largest logit); planting a no-op `qwen4_rollback_settle`, or dropping its `q4_prev` or its
  `q4_hist` restore, each fails it.

### 2026-12-10: speculative decoding on Qwen3.5/3.6 (wip/w9-mtp, row 5-204 part 1)

- What: a rollback record per RunState (`Q35Rollback`, `q35_rollback_reserve`/`_arm`,
  `qwen35_rollback_settle`). While armed for a sequence's draft rows, the linear-attention
  layers run those rows' recurrences out of place, so `q35_recur_state` keeps the state before
  the drafts, and they record each row's pre-conv sample (and for the replay form the normed
  conv output, decay and beta). A settle with the verifier's kept count rebuilds the conv
  history from a copy taken at the first draft row plus the kept samples, and makes the
  recurrence the one after the kept rows: none kept, nothing to do; all kept, a pointer swap;
  some, a replay of the kept rows with `q35_delta_head` (same inputs, same bits). The batch
  core arms each session's draft rows in `step_cpu` and settles in `consume_session`; a recurrent
  draft model arms its proposal rows and settles at the next `draft_propose` to the prefix the
  sequence kept. `transformer_spec_rollback()` replaces `!moe_is_recurrent()` for `spec_ok`,
  `draft_alloc` and `draft_model_load`; the CLI loop (`speculative_generate`) still refuses.
- Why: P0 item 4. Qwen4's MTP draft (5-204) needs the verifier to undo rejected rows over its
  30 DeltaNet layers; the same lets Qwen3.5/3.6 take prompt lookup and any draft.
- Replay, not snapshots: on Qwen3.5-0.8B (arnold, 4 threads, a 1 + 4 row verify step of
  235-254 ms) a replay settles in 5-15 ms for 1-3 kept rows and 0.2 ms otherwise; a copy of
  every draft row's recurrence settles in 0.2 ms always, but holds 151 MB a sequence against 19
  MB (0.8B) and about 500 MB against 63 MB on Qwen4. Served throughput did not tell them apart
  (paired ratio to master 1.19 and 1.21 at c1, 0.79 and 0.80 at c4).
- Not covered: Qwen4 (its n-gram embedding history, `q4_hist`/`q4_prev`; the next entry),
  Mamba, Nemotron-H, RWKV-7, and device parts (the GPU modules refuse recurrent models).
- Tests: test_forward_batch's `test_qwen35_rollback_matches_kept_rows` (bits for keep 0-3, both
  forms, rows call and one row at a time, with and without a pool; four plants each fail it);
  e2e_parallel.sh's recurrent leg (third and fourth arguments): Qwen3.5-2B Q4_K_M with
  `--spec ngram` and with Qwen3.5-0.8B as draft gives `--spec off`'s text and logprobs with
  drafts rejected and kept; the batch core's settle planted out fails both legs (0 of 4).

### 2026-12-11: the CLI's --prompt runs on a GPU --device (wip/w9-vkfix-cli2, row 5-11)

- What: with a GPU --device (vulkan, cuda, hip) and --prompt, main() starts the engine --server
  starts (cli_device_up: api_context_init, engine_config(), place_devices(), api_engine_setup()
  with one slot and no listener) before the blank line that ends the banner; cli_app_run runs
  that engine as its "engine" child (CliAppModel.dev) and one_shot_mode sends the prompt through
  its batch core (cli_prompt_run: a batched job). cli_device_down stops it after the run.
  api_engine_setup()/api_engine_teardown() are server_setup's and server_teardown's engine half,
  which the server still calls; engine_config() and place_devices() are main()'s --server
  blocks. args.c refuses what still needs --server with a GPU, naming it: the REPL, --embed,
  --perplexity, --imatrix-collect, --eval-vectors, --watermark-detect, --draft-model, --mcts,
  --best-of, --image, --memory-db, --remote-layers, --isolate-engine, and --device openvino.
  The DST link (Makefile DST_OBJS, CMake's dst_engine) leaves out cli_app.o and the four modes
  that call it (repl, eval_cmd, quantize_cmd, agent_loop): cli_app.o now calls the server's
  api_engine_set_loop(), the DST leaves http_server.o out, and only main.o calls the five.
- Why: row 5-11. The CLI on a GPU computes on the server's step path, so its text is the
  server's: tests/e2e_cli_device.sh compares --raw-prompt with /v1/completions (BOS + text) and a
  plain --prompt with /v1/chat/completions' one user turn at temperature 0. The REPL on a GPU
  needs its turns through the batch core's slot and the app's kvstore proc (proposed as a row).
- Affected: src/api/http_server.c, include/api/api_server.h, src/cli/main.c, src/cli/cli_app.c,
  include/cli/cli_app.h, src/cli/args.c, tests/e2e_cli_device.sh, Makefile, CMakeLists.txt.

### 2026-12-10: release packages and build-all.sh (wip/w9-rel, rows 4-38, 4-46)

- What: `packaging/` recipes (davros.spec, debian/, APKBUILD, PKGBUILD, Formula/davros.rb,
  README.md) and `tools/release/` (source-tarball.sh, build-all.sh, build-pkg.sh, check-all.sh,
  check-pkg.sh): every artefact of a tag built in a container of its distro from the source
  tarball, then installed, run and removed in a fresh one.  release.yml runs build-all.sh one job
  per format, then check-all.sh, and publishes only on a tag.  `make dist-src`, `make install`; the
  version comes from a VERSION file in a tarball, else `git describe --match 'v[0-9]*'
  --abbrev=12`.  `make dist` probes the static libstdc++ link first and names the package.
- Why: v1 ships distro packages, a static musl binary and a source tarball (owner's release
  rules); Codeberg has no CI, so the same build runs by hand on any Linux host.  4-46: arnold
  (Fedora 44) lacks libstdc++-static; chat_template.cpp puts libstdc++ in the binary, so the link
  needs libstdc++.a.  Default describe abbreviation differs per clone, which made the tarball's
  directory name (and bytes) differ between werk and arnold.
- Verified: see /scratch/davros/w9-rel/report.md.

### 2026-12-10: the store DST flips checkpoint headers; planted bug 23 (wip/w9-ollama, row 3-104)

- What: tests/dst/kvstore.c's on_synced, in a torn/corrupt I/O run, flips a bit of model_key
  (byte 16, ^0x40) in a seeded one in four written temp files before their rename, beside the
  payload flips it made (the same draw, so those stay on their seeds). Planted bug 23
  (DST_BUG_NO_HEADER_HASH, kv_disk.c header_ok skips the header hash) joins DST_KV_BUGS.
- Why: 3-100's header hash had no DST guard: the sim's corrupt reads never reached a header
  field at any rate tried (w9-xtc28). With the flips, a scan without the hash indexes the file
  as another model's and S6 sees the index disagree with the directory.
- Verified (arnold, gcc 16 and clang 22): check-dst 50 and 200 seeds pass with each compiler at
  0 warnings (64 header flips in 200 seeds); a 1000-seed store sweep passes S1-S6 (420 flips);
  check-dst-bugs catches 23 of 23, bug 23 on the pinned seed 0xea33f0ddc54b2ca4 (S6).

### 2026-12-10: Ollama's native API (wip/w9-ollama, row 3-98)

- What: `POST /api/chat`, `/api/generate`, `/api/embed`, `GET /api/tags`, `POST /api/show`,
  `GET /api/ps` and `GET /api/version`, following Ollama's docs/api.md and api/types.go at
  v0.40.21. `dialect_ollama_to_chat` (api_dialect.c) turns a chat or generate body into a
  /v1/chat/completions body (a raw generate into a /v1/completions one), and DialectOut writes
  the reply as NDJSON lines or one object, as it writes the Responses and Messages shapes;
  `Conn.ollama` makes every error `{"error": msg}`. The model routes (api/ollama_api.c) read the
  primary's and served models' GGUF headers (ApiContext.gguf_hdr, served_model_header) and list
  `--models-dir` files by name. Embed runs /v1/embeddings' job and converts its reply.
- Why: row 3-98 (owner, 2026-12-09, in v1): clients that speak only Ollama connect.
- Verified: test_api_dialect 90/90 under ASan/UBSan (three Ollama tests); seven unit plants each
  fail their check; tests/e2e_ollama_api.sh on arnold, 32/32 with the ollama 0.6.5 Python client
  (SmolLM2-1.7B wire and client checks, Qwen3-0.6B tools and think, Qwen3-Embedding-0.6B embed
  parity and --models-dir loading); /api/chat and /v1/chat/completions give the same text at
  temperature 0.

### 2026-12-10: greedy rows take their argmax on the CUDA device (wip/w9-cudainv, row 5-193)

- What: backend ABI 24 (DV_ABI_END_IDS) appends the `end_ids` op and DvStep.mask; DvStep.want 2
  asks a part for a row's greedy token id instead of its logits. The batch core sends 2 for a
  decode row whose session passes gen_session_greedy_ok() (temperature 0; no logprobs,
  logit_bias, penalties, grammar, JSON schema, watermark or pooled output), when the engine has
  one group, the last part has end_ids and the step carries no drafts; DAVROS_GREEDY_IDS=0 turns
  it off. Under ignore_eos, or below min_tokens, the row's DvStep.mask lists the ids the host's EOS
  masks set to -inf (eos_token_id, the EOG list, the chat-mode stops, and below min_tokens
  stop_token_ids), built once per session (gen_session_greedy_mask()). The CUDA head writes -inf at
  those ids (cu_mask_ids(), up to 4096 entries a step, copied in ahead of the graph, its count read
  on the device) and runs cu_argmax over every wanted row (the host's sample_argmax tie rule: the
  lowest index of the largest value, a NaN never chosen unless at index 0), copies the ids back,
  and skips the logits copy when every wanted row is greedy (graph key bits 61 to 63). A row whose
  mask does not fit gets its logits. end_ids is NULL in the CPU, isolate, Vulkan and OpenVINO
  tables and under tensor parallel, so those keep the host's sampler. gen_session's sampling moved
  into sample_logits() so consume and consume_id share the rest of the step.
- Why: row 5-193. Host sampling of a greedy row copies and scans the whole vocabulary (49k F32
  for SmolLM2) for one id. The mask rides in the step because it is not one per-model set: the
  chat-mode stops depend on the request's template and tools, and stop_token_ids on the request.
  Measured from the GGUFs (chat mode): 8 to 21 ids for SmolLM2, Qwen3, Qwen3.5, Phi-4-mini and
  Gemma 4; 253 for Llama 3.2; 6248 for Gemma 3 1B (its rows past 4096 take the host path);
  /v1/completions 1 to 3. Sending ids and logits for the host to check (a "want 3") lost: it keeps
  the logits copy (3 MB a step at c16) that the mask list (bytes) avoids.
- Verified: test_cu_ops argmax_parts (planted ties, NaNs, -inf, -0/+0, and each row's pick and
  index 0 masked) and test_cu_model part 9d (a want-2 step's ids equal sample_argmax of the same
  step's logits; with a mask holding each row's own argmax and the EOS id, the masked argmax) on
  the RTX 3070 Ti Laptop (floki, sm_86): test_cu_ops 650/650, test_cu_model 674/674 (Q8_0) and
  475/475 (F16); a tie plant (the higher index wins) and a mask plant (cu_mask_ids writes
  nothing) each fail their checks, and the restore passes. test_engine greedy_ids_test and
  greedy_eos_test with a fake end_ids op (arnold: want-2 rows 0 with DAVROS_GREEDY_IDS=0, 5 with
  the op; same text; an id+1 plant changes the text; logit_bias and logprobs rows keep want 1;
  under ignore_eos, and under min_tokens with a stop id, an EOS logit raised above the rest is
  masked to the host's text, and without the mask the text changes). TPOT A/B on floki against
  master c6bebec7d (an A/A arm
  beside it), 6 interleaved rounds, SmolLM2-1.7B Q8_0, 256 in, 128 out, 16 requests a level:
  ignore_eos true (bench_serve's default) c1 -1.6%, c4 +0.2%, c16 -2.8% [-3.6, -0.9] (A/A -0.6%
  [-1.1, +0.4]); ignore_eos false c1 -0.4%, c4 -1.3%, c16 -2.3% [-4.3, +0.5] (A/A 0.0%); host
  sampling (step trace) 79 to 14 us a step (true), 70 to 13 (false). The CUDA leg passed. CPU
  matrix on arnold (gcc, clang), its 1200 s timeouts rerun on floki, and the rebased tree's builds,
  test_backend_split, test_engine, golden and clang check-dst on floki: see the commit message.
  The rebase found two positional DvStep initializers master added past the tested base
  (test_backend_split.c, tools/kl_divergence.c) without the mask field.

### 2026-12-10: a Vulkan step's earlier submit fails when the kernel cancelled it (wip/w9-vkfix, row 5-143)

- What: vk.c's sync_status_failed() runs after every synchronous wait that saw the fence signal
  (vk_submit_wait, vk_wait_spin): on a context with SYNC_FD export it exports the fence as a
  sync_file and reads its status (SYNC_IOC_FILE_INFO), as fence_failed() does for a step's last
  submit; an error fails the wait. DAVROS_TEST_VK_SEG_FAIL_FILE fails the first such wait
  (tests). e2e_gpu_step_fail.sh runs TinyMixtral with --cpu-moe (a step in several submits, the
  host's experts between them) with the hook armed: 500, and 200 before and after.
- Why: row 5-143. The review's reproduction (no --kv-disk-dir) already fails correctly since
  5-159 (w8-vk8's r143-sf: 12 of 12 rounds 500). Reading Mesa 26.3.1's ANV (i915
  anv_device.c:338-357): a VkFence reports VK_ERROR_DEVICE_LOST only after a reset (the
  context's reset stats), so a submit that i915's request watchdog cancelled without a reset
  waits VK_SUCCESS; only its sync_file's status shows it. davros read that status for a step's
  last submit only, so a step cut into submits (forward_split with a host FFN, forward_groups,
  forward_streamed) went on after a cancelled earlier one and returned logits. The export resets
  the fence (copy transference), which submit() does before the next submit anyway. CUDA by
  reading: cu_model_end fails on cudaEventSynchronize's error, so no CUDA path returns logits
  after a failed launch. Not covered: vk_xfer_wait's timeline semaphore (the streamed experts'
  copies), proposed as a row.
- Affected: src/gpu/vk.c, tests/e2e_gpu_step_fail.sh.

### 2026-12-10: fuzz harnesses for the untrusted-input parsers, and nine fixes (wip/w9-fuzz, row 1-21)

- What: tests/fuzz/ holds ten libFuzzer harnesses (GGUF loader, HTTP head parser, request JSON,
  chat templates, messages into fixed templates, GBNF, regex/choice, JSON schema, tool-call
  streams, pre-tokenizer), each through the server's or loader's own entry point; `make fuzz
  CC=clang` builds them, and the same files link a replay main() that `make test` runs over the
  committed corpora (seed-* from the repo's tests, crash-* reproducers). http_parse() and the head
  scanner moved to api/http_request.c so the harness calls them. Fixes: GGUF meta count stored
  before its check (OOB read and free), NaN/inf LM-head weight to int (UB), block_count with no
  bound (multi-GB calloc), string copies leaked by a failed header, a request line without a
  space read past its end, and four tool-call stream results that depended on the piece split
  (Mistral whitespace after a call, a second [TOOL_CALLS], a second or a split Command-R
  "Action:", harmony's 256-byte header wait).
  tests/security_fuzzer.py removed (it checked nothing).
- Why: P0 for v1 (owner, 2026-12-09): every byte of a model file, a request and a model's reply
  is input someone else controls.
- Verified: see report.md (nuc FreeBSD clang 19 campaigns and plants; arnold Linux campaigns).

### 2026-12-10: a chat template that fails to render answers with its own error (wip/w9-tools4)

- What: chat_template_apply_err() and render_structured() hand the template's message back;
  gen_session puts it in GenerationStats.template_error and logs it; the chat reply's failure path
  answers 400 "The chat template failed to render the request: <message>" (llama-server: "Failed
  to format input: ...") instead of PROMPT_TOO_LONG, which it gave for any session with no prompt
  tokens.
- Why: a template error looked like a too-long prompt (aya-23's legacy tool_use template).
- Where: tokenizer/chat_template.cpp, transformer/gen_session.c, transformer/gen_params.h,
  api/http_server.c; tests test_chat_stops, test_server_procs.

### 2026-12-10: the GGUF's tool_use template for requests with tools (row 3-91, aya-23, wip/w9-tools4)

- What: Tokenizer.chat_template_tool_use from `tokenizer.chat_template.tool_use` (not `.rag`);
  chat_job_tools() renders a request that offers tools through it unless the request names its
  own template (tool_choice none keeps the default); `--chat-template-file` clears it. A template
  that reads `parameter_definitions` and never `function` (aya-23's legacy Cohere one) gets
  tools_cohere_legacy()'s conversion (Command-R+'s json_to_python_type types, required from the
  schema) in ChatJob.tmpl_tools; the stream keeps the OpenAI tools for typing.
- Why: aya-23 never saw the tools without `--chat-template-file` (llama.cpp picks tool_use itself).
- Where: tokenizer/tokenizer_gguf.c, tokenizer_load.c, cli/main.c, api/http_server.c,
  api/tool_calls.c, api/api_info.c; tests test_tokenizer_types, test_server_procs, test_tool_calls;
  e2e_tools cohere on aya-23-8B without a template file.

### 2026-12-10: Phi-4-mini tool calls (row 3-91 item 10, wip/w9-tools4)

- What: TOOL_FMT_PHI4 (`<|tool_call|>[{"name", "arguments"}...]<|/tool_call|>`, the format
  Phi-4-mini-instruct writes), detected by its template's `<|tool|>` and `<|/tool|>`. That template
  reads the tools only from the system message (`message['tools']`, a JSON string), so
  tool_messages_json() takes the tools for it and puts them on the first system message, adding an
  empty one when there is none, in the card's json.dumps spacing (json_value_dump_spaced()).
  `<|tool_call|>` and `<|/tool_call|>` are CONTROL tokens the template never writes: with tools
  offered they no longer end a chat turn (gen_session's tool markers).
- Why: the owner requires tool calls from every family davros runs (phi3 arch, Phi-4-mini).
- Where: api/tool_calls.c, api/json_value.c, api/http_server.c, transformer/gen_session.c; tests
  test_tool_calls, test_tool_replay; e2e_tools on Phi-4-mini-instruct Q4_K_M.

### 2026-12-10: DeepSeek V3.2 and V4 DSML tool calls (row 3-103, wip/w9-tools4)

- What: TOOL_FMT_DSML (`<｜DSML｜function_calls>`) and TOOL_FMT_DSML4 (`<｜DSML｜tool_calls>`, and
  V4's self-closed `<｜DSML｜invoke name="N"/>`) on xml_section_try(): a parameter's
  `string="true"` keeps its text, `string="false"` reads it as JSON, and an invoke may hold a JSON
  object instead. Detected before Hermes, which both were read as.
- Why: the owner requires tool calls from every family davros runs (deepseek2 arch).
- Where: api/tool_calls.c; tests test_tool_calls, test_tool_replay (both templates round-trip).

### 2026-12-10: GigaChat3 and GigaChat3.1 tool calls (row 3-91 item 9, wip/w9-tools4)

- What: TOOL_FMT_GIGACHAT (`<|message_sep|>\n\nfunction call<|role_sep|>\n` then one JSON call) and
  TOOL_FMT_GIGACHAT31 (`<|function_call|>` then that JSON), each reading either marker, one call
  per turn, with grammars in the template's own marker.
- Why: the owner requires tool calls from every family davros runs (deepseek2 arch, GigaChat3).
- Where: api/tool_calls.c; tests test_tool_calls, test_tool_replay; e2e_tools on
  GigaChat3.1-10B-A1.8B.

### 2026-12-10: MiniMax-M2 tool calls (row 3-91 item 8, wip/w9-tools4)

- What: TOOL_FMT_MINIMAX (`<minimax:tool_call>` with several `<invoke name=...>` `<parameter
  name=...>` calls per section). Qwen XML's call reader became xml_section_try(), driven by an
  XmlCallFmt of markers, and both formats use it; values typed by the schema as before.
- Why: the owner requires tool calls from every family davros runs (minimax-m2 arch).
- Where: api/tool_calls.c; tests test_tool_calls, test_tool_replay.

### 2026-12-10: LFM2 and Llama 4 pythonic tool calls (row 3-91 item 7, wip/w9-tools4)

- What: one Python call-list reader (py_list(), values as Python or JSON literals) for TOOL_FMT_LFM2
  (`<|tool_call_start|>[f(a=1)]<|tool_call_end|>`, detected by LFM2's `<|tool_list_start|>` or
  LFM2.5's `List of tools: [`) and TOOL_FMT_LLAMA4 (the list as the whole reply, maybe in
  `<|python_start|>`), with grammars in each form, and the Jinja `format` filter (printf-style %s,
  %d, %i, %%) that Llama 4's template writes. Llama 4's template writes every argument back as a
  string, so exact replay carries a numeric one.
- Why: the owner requires tool calls from every family davros runs (lfm2, llama4 archs).
- Where: api/tool_calls.c, tokenizer/chat_template.cpp; tests test_tool_calls, test_tool_replay,
  tests/assets/tool_templates (LFM2-1.2B, Llama-4-Scout).

### 2026-12-10: Granite 3.x tool calls (row 3-91 item 6, wip/w9-tools4)

- What: TOOL_FMT_GRANITE: `<|tool_call|>` then Mistral's JSON list of `name` and `arguments`, read
  by mistral_try() with Granite's tag; `required` / named grammars in that form. Granite 3.3's
  template writes an assistant's content only, never its tool_calls, so a call reaches the next
  prompt only through the exact-replay store (test_content_only_replay).
- Why: the owner requires tool calls from every family davros runs (granite, granitemoe archs).
- Where: api/tool_calls.c; tests test_tool_calls, test_tool_replay.

### 2026-12-10: Command-R and Command-R7B tool calls (row 3-91 item 5, wip/w9-tools4)

- What: TOOL_FMT_COMMAND_R (`Action:` then a ```` ```json ```` list of `tool_name` and
  `parameters`; the `directly-answer` pseudo-tool dropped unless offered) and TOOL_FMT_COMMAND_R7B
  (`<|START_ACTION|>` list `<|END_ACTION|>`, with its `tool_call_id`). R7B's stream runs for every
  chat reply, as harmony's does, and drops `<|START_RESPONSE|>` / `<|END_RESPONSE|>` (Cohere2:
  `<|START_TEXT|>` / `<|END_TEXT|>`); its `<|START_THINKING|>` block goes through the ReasonSplit
  (reason_split_template_tags). `required` / named grammars in each form; R7B turns are not replayed
  (its template wraps a content in the response markers).
- Why: the owner requires tool calls from every family davros runs (command-r, cohere2 archs).
- Where: api/tool_calls.c, api/reasoning_split.c, api/http_server.c; tests test_tool_calls,
  test_tool_replay (both templates round-trip), test_reasoning.

### 2026-12-10: a GPU and openvino in one --device list refused, with the measurement (wip/w9-npu, row 5-19)

- What: args.c's --device parse refuses a list naming a GPU (vulkan, cuda, hip) and openvino
  (device_spec_gpu_npu()) with its own reason and the report's path, ahead of the generic
  "--device must be" message. docs/reports/npu-arc-contention-wini-2026-12-10.md holds the
  measurement.
- Why: row 5-19's mix (the NPU runs whole prompts of requests admitted while the Arc is busy, the
  Arc decodes; parked on wip/w9-npu-mix519) served fewer tokens than the Arc alone on wini at
  c4 and c16 (1.7B 0.68-0.93 per round with default thresholds, 0.94-1.06 with strict ones), as the
  contention measured beside it predicts (Arc decode TPOT +18-46% with the NPU busy). Under the
  lead's rule (never a mix that loses to the best single device) it does not ship, and a spelling
  that is accepted but does nothing would be a phantom feature.
- Tests: test_args test_device_list (the predicate on 6 lists; parse_args refuses vulkan,openvino;
  device_spec_refusal() names the measurement and the report). The plant (no refusal) fails it.

### 2026-12-10: the CPU part's kv_read and kv_write in backend.h's order (wip/w9-npu, fix before 5-19)

- What: cpu_backend.c's kv_read/kv_write laid a position out as every layer's K, then every
  layer's V; backend.h's DvKvIo (and Vulkan, CUDA, kvio_run) is per layer, K then V. They now
  follow the documented order. parts_kv_key() adds "|kvio2" for a CPU part, so a --kv-disk-dir
  checkpoint a CPU part wrote in the old order (master from 67ba597f3, never released) is never
  matched; a CPU-only server (no parts) checkpoints its RunState through kv_disk.c, not kv_read,
  and keeps its key.
- Why: one backend's read and write agreed with each other, so test_kv_io (a round trip within
  one backend) passed; KV moved between a host RunState and a CPU part (kvio_run, row 5-19's
  prefill device beside a part) came out scrambled.
- Tests: test_backend_split test_kv_io_layout (the host's KV packed in the documented order,
  written into a CPU part and decoded there; fails on the old order).
### 2026-12-10: the agent-shaped benchmark (wip/w9-agent, row 1-22)

- What: `tools/bench_serve.py --prompt-set agent` and `tools/agent_sessions.py`: seeded multi-turn
  sessions (an editor agent's system prompt, four tools, a 10k-40k token history, returning turns
  that each want one tool call), sent streamed to /v1/chat/completions with the expected replies
  replayed, so every engine gets the same bytes; per level TTFT p50/p99 over returning turns,
  decode tok/s, the share of tool calls that parse to the expected call, prompt and cached tokens.
  Its own client (agent_turn()): vLLM's chat request function keeps only delta.content.
- Why: row 1-22, the agent-traffic benchmark for the rc (c7i, L4, T4).
- Verified: tools/test_agent_sessions.py 9/9 (werk and arnold), three plants (argument check,
  reply replay, delta merge) each fail their test; ruff clean; a trial on a loaded arnold against
  llama-server (02227e8) on Qwen2.5-1.5B-Instruct Q4_K_M, 2 sessions x 3 turns at 10-12k: both
  6/6 tool calls, 95% of returning prompts cached
  ([report](../reports/agent-bench-trial-2026-12-10.md); timings not a measurement). A smoke
  run found davros 0/2 against llama-server 2/2: no lazy tool grammar under tool_choice auto.

### 2026-12-10: the engines survey at each engine's latest tag (wip/w9-agent, row 1-25)

- What: docs/research/llm-engines-survey.md §0, §6.1-§6.3 and §11: thirteen engines at their
  2026-12-10 tags (adds ik_llama.cpp, KTransformers, mistral.rs, ExLlamaV3, MLX-LM), a matrix by
  ROADMAP area with davros's column from ROADMAP at 40bd0928, each cell cited file:line.
- Why: the survey was dated 2026-11-08; row 1-23 measures the field after v1.
- Verified: read from shallow clones at each tag (/scratch/davros/w9-agent/refs); no measurement.

### 2026-12-10: the planner turns the prefill device off under --placement auto (wip/w9-npu, row 5-48)

- What: with `--device openvino` and `--placement auto` (the default; BatchCoreOptions.
  prefill_may_off), pf_floor_note() turns the device off when its measured chunk takes over 1.1x
  the CPU's step over as many rows (prefill_dev_off(); back on at 1.0x). Off, a new job is the
  CPU's (GenSession.kv_cpu: gen_session_kv_key() gives KvKey.dev 0, dev_chunk()/dev_align() take
  the job and reuse block by block); running jobs' chunks run on the CPU as after a declined
  chunk. Every PREFILL_PROBE_CHUNKS (32) CPU prompt chunks one chunk runs on the device as a probe
  (bc->pf_probe: no logits, and the job does not take its rows; the CPU computes them later) in
  a step laid out as when it is on; a
  timed probe replaces the device's cost. `--placement single` is now accepted with openvino and
  never turns it off. /v1/config features.device.prefill.may_off/off, /metrics
  davros_prefill_chunks_total{by}, a start line and a log line on each change.
- Why: the lead's answer for 5-48: `--device openvino` keeps meaning the NPU prefills, and auto
  may decline it where it loses to the CPU, saying so; a probe keeps a device that got faster.
- Verified: arnold gcc+clang test_prefill_dev (case 12), plants: see the commit.
### 2026-12-10: CUDA MoE layers keep a row's bits whatever else is in its step (wip/w9-cudainv, row 5-181)

- What: record_moe runs the router on cu_gemv_wide (one launch, a block row per input row, the
  bits of cu_gemv at any row count) where it took cuBLAS past 16 rows, and the experts by row role
  as mm(): the step's decode rows (n_gr) on the kernel of their own count (cu_moe_gemv below
  CU_MOE_GEMM_ROWS = 8, cu_moe_gemm from it), its prompt rows on cu_moe_gemm (moe_rows() sorts
  and runs each class); a part whose steps never reach 8 rows runs them all by count. A MoE
  part's same_kernel_rows is 7. e2e_batch_invariance caps a MoE model's CUDA leg at 7 requests
  and takes E2E_BI_MBT, the device legs' step budget.
- Why: record_moe picked the router's and the experts' kernels by the step's row count, so a
  prompt chunk moved a decode row's experts to cu_moe_gemm and a prompt's chunks changed its KV.
  The e2e missed it: at --max-batched-tokens N no step crossed 16 rows.
- Verified: T4, Qwen3-0.9B-A0.6B Q4_K_M. test_cu_model now runs part 9b on the MoE model:
  master's record_moe fails it (decode 3/6, chunks 0/3), this passes 171/171. The e2e at N=7
  with E2E_BI_MBT=64: master 0/4 runs, this 4/4. test_cu_prefill gpu ms, 6 rounds against two
  master builds: decode 8 and 16 rows -5.0% and -20.6% (experts on the tensor cores from 8),
  1-7 and 24-32 rows, 64- and 512-row prompts and mixed steps within +0.2%. A first cut (decode
  experts on cu_moe_gemv through 16) cost +5.4% on a 16+256-row mixed step; the router on
  cu_gemv's 16-row passes cost +8% on a 512-row prompt (32 serial launches a layer).

### 2026-12-10: CUDA F16 decode on the GEMV through 8 rows (wip/w9-cudainv, row 5-183)

- What: gemv_f16_kernel (cu_kernels.cu) runs F16 weights' 8-row GEMV pass (steps of 5 to 8
  rows), issuing the next tile's weights and activations before its own FMAs; gemm_from keeps F16
  on the GEMV through CU_GEMV_F16_ROWS (8), so cu_model_same_kernel_rows says 8 for an F16 model
  (7 before). e2e_batch_invariance runs an F16 model's CUDA leg at 8 requests when E2E_BI_N asks
  for more, and says so.
- Why: row 5-183 said decode rows past the GEMV took cublasGemmEx. On master 40bd0928 they do
  not: every cuBLAS row runs 5-147's fixed cuBLASLt plan, and Q8_0 and Q4_K_M pass the CUDA leg
  at N=16 (5-187). F16 failed it (13 and 15 of 16) at the GEMV-to-plan switch at 8 rows, which
  same_kernel_rows reported truthfully (owner's 3-29 rule: invariant within one kernel choice).
  No single kernel holds 1 to 16 rows within 3%: the GEMV through 16 cost +31/+63/+75% at 8/12/16
  rows, the plan from 1 row +40% at 1, cu_kq_gemm for F16 +18-26% at 8-32, and the pipelined
  kernel at 16 rows +46% (4 warps a block and a 128-register cap were worse). At 8 rows it beats
  the plan, and at 5-7 rows the old R = 8 pass by a third.
- Verified: T4, SmolLM2-1.7B F16 decode gpu ms, 6 rounds interleaved with two master builds (A/A
  within 0.1%): 5-8 rows -31.2/-31.7/-32.2/-10.1%, 1-4 and 9-32 rows within 0.1% (Llama-3.2-1B
  F16 5/7/8 rows -34/-36/-13%; 1.7B Q4_K_M within 0.2%); slot 0 of an
  S-row step has its 1-row step's bits through 8 rows (master through 7). test_cu_model part 9
  checks same_kernel_rows 8 on an F16 model (fails with the gemm_from rule removed).

### 2026-12-10: GPT-OSS on Vulkan; a step cut into bounded submits, moe_mm into bounded dispatches (wip/w9-gpufam, rows 5-13, 5-205)

- What: GPT-OSS runs on vk_model: moe_route.comp's gating 2 (softmax of the k picks' raw
  logits) and the router's logit bias, moe_bias.comp (each pick's expert bias after gate, up and
  down), silu_mul.comp's act 3 (the clamped swiglu_oai), MXFP4 experts in moe_w.glsl's load_w8
  (shared by moe_mm and moe_mv), and a file-kept Q8_0 embedding table decoded through the
  host's dequant. MXFP4 experts are relaid at upload, not converted (vk_mxfp4_planes): every
  block's 16 code bytes, then every block's E8M0 byte, so 8 elements are one 8-byte read and a
  byte, the same 17 bytes per 32. moe_sort.comp also writes moe_mm's tile list (each expert's
  sorted entries cut at 32), so a moe_mm workgroup reads one expert's weights once (a 32-entry
  tile of any experts walked each of them), and a pair of entry columns past the tile's expert
  skips its multiply-adds by subgroup. vk_model.c's moe_mm splits a step's tiles over
  dispatches of at most 1e9 multiply-adds; record_step cuts a step into submits at layer halves
  and classifier passes when the step passes a budget (1e10 multiply-adds on host-memory
  devices, vk_model_set_submit_budget; none on a discrete GPU); a cut step skips the
  command-buffer cache. vk.c's profile report prints each pipe's longest dispatch and the
  longest submit.
- Why: on arnold's UHD 630 a GPT-OSS-20B prompt step of 64 rows lost the device: one moe_mm
  dispatch ran past i915's 640 ms preemption timeout (a 32-row step's 72 moe_mm dispatches took
  ~160 ms each, 11.5 of its 12.7 s). With the dispatches bounded, a 64-row step ran 16-20 s in
  one submit and i915 cancelled it at its 20 s request timeout
  (CONFIG_DRM_I915_REQUEST_TIMEOUT); 256 rows failed every time. Cutting at layer boundaries
  keeps every kernel and its order, so the bits; a smaller default step size would have hidden
  the limit for this model only.
- Measured (UHD 630, test_vk_prefill, DAVROS_VK_PROFILE=1): 256 rows, 49 submits a step, longest
  submit 4.6 s, longest dispatch 434 ms (matmul, once in 15 rounds; moe_mm 185 ms), median step
  32.8 s; 64 rows 13.5 s (was cancelled); 32 rows 8.6 s (was 13.3 s; the subgroup skip). No i915
  reset or cancel. Not yet A/B'd against master on the UHD or an RTX.
- Tests: test_vk_ops moe_mv (one dispatch against one a tile: same bits, per weight type at 8,
  16 and 80 entries), test_moe_sort_tiles, test_gpt_oss_moe; test_vk_model part 18 (256 rows cut
  at every unit against one submit, twice: same bits, more submits) and test_vk_prefill
  DAVROS_VK_BENCH_CUTS; GPT-OSS-20B greedy CPU against `--device vulkan`, default 256-row step, 3
  prompts x 32 tokens: identical.
- Affected: src/gpu/vk_model.c, src/gpu/vk.c, include/gpu/vk_model.h, src/gpu/shaders/moe_mm.comp,
  moe_sort.comp, moe_w.glsl, moe_route.comp, moe_bias.comp, silu_mul.comp, tests/test_vk_ops.c,
  tests/test_vk_model.c, tests/test_vk_prefill.c.

### 2026-12-09: --prefill-budget caps the steps that carry decode rows (wip/w9-serve, row 3-52)

- What: BatchCoreOptions.prefill_budget; plan()'s prompt pass gives a chunk at most what the budget
  leaves after the step's decode and draft rows (never cut), the first chunk at least one row, and
  stops there; a step with no decode rows still takes max_batch_rows. `--prefill-budget N` (args,
  `--help`, davros_config.c `prefill-budget`, `/v1/config` `features.parallel.prefill_budget`,
  WEBUI_GUIDE) reaches all three batch_core_create sites (engine 0, `--engines N`, served models);
  `args_prefill_budget()` gives 64 on the CPU and 0 with a GPU `--device`. `batch_core_last_decode_rows()`
  for tests. bench_serve.py `--long-len` (every 8th prompt long).
- Why: with chat prompts and one long paste in eight, ITL p99 was 2-3x TPOT p99 on a c7i and a T4
  (5-32 had raised the GPU default to 512 and ITL p99 40-65% with it). A 64-row budget on the CPU
  cuts ITL p99 36-46% (Qwen3-0.6B Q8_0, 12 rounds; SmolLM2-1.7B Q8_0, 6 rounds) for TTFT p99
  +0-21% (1.7B c32: +37%, throughput -5%). On a T4 a 256-row budget cost 6-8% throughput and
  equalled `--max-batched-tokens 256`, so the GPU default is none. Report:
  docs/reports/prefill-budget-2026-12-09.md.
- Tests: test_batch_core_preempt's budget block (12 rows on 32-row steps: no step with decode rows
  past max(12, decode rows + 1), a prompt-only step past 12, each request's text and sum of
  logprobs equal to the run without it) fails with plan() ignoring the budget (20 rows past it)
  and with a 1e-3 logit nudge on capped steps (text/logprobs); test_args (defaults by device,
  explicit, -1 refused); e2e_batch_invariance runs each CPU leg also at `--prefill-budget 12`;
  e2e_parallel reads it back from `/v1/config`. `--engines 2` and `--isolate-engine` (arnold UHD
  630) checked by davros_iteration_tokens: budget 16 leaves no step above 16 rows but
  prompt-only ones.
- Affected: include/engine/batch_core.h, src/engine/batch_core.c, include/cli/args.h,
  src/cli/args.c, src/cli/main.c, include/api/server_config.h, src/api/http_server.c,
  src/api/served_model.c, src/api/api_info.c, src/api/config_endpoint.c,
  src/config/davros_config.c, docs/WEBUI_GUIDE.md, docs/reports/prefill-budget-2026-12-09.md,
  tools/bench_serve.py, tests/test_batch_core_preempt.c, tests/test_args.c,
  tests/e2e_batch_invariance.sh, tests/e2e_parallel.sh.
### 2026-12-09: --spec auto re-tries no drafts and books draftless steps at depth 0 (wip/w9-serve, row 3-88)

- What: engine/spec_policy.c's explore step (every 32nd) tries in turn the depth below the best,
  the one above, and depth 0; a depth's rate is the plain mean of its first 10 steps, then the
  running average with weight 1/10. batch_core.c's spec_learn books a decode step that carried no
  draft row at depth 0, whatever depth it asked for. `batch_core_spec_policy()` exposes a group's
  policy to tests.
- Why: on a T4 at c8 (random prompts) `--spec auto` served 315 tok/s against 376 with `--spec off`
  (w9-xtc, 3-64). Depth 0's rate came from one sample, a bucket's slow first step, and the
  explore walk moves one depth from the best, so from a best of 3-5 it never got back to 0. Fixing
  only that (first version of this change) lost 9% at one request with code prompts on both hosts
  (c7i B/A 0.906, 14 of 14 rounds below 1): a request whose text has no match drafts nothing, so a
  depth-4 step without draft rows costs a depth-0 step but was booked at depth 4, and in a stretch
  without matches every depth's rate fell to depth 0's.
- Measured: A = master 9d3a6802, B = this branch, A/A first, 14 interleaved rounds (arm order
  alternated), mean B/A with a bootstrap 95% interval. T4 (g4dn.xlarge, SmolLM2-1.7B Q8_0, CUDA,
  server on 3 CPUs): random prompts c8 1.108 [1.065, 1.150] (353 against 316 tok/s, off 355); code
  prompts c1 0.981 [0.922, 1.035], c8 0.990 [0.976, 1.005], c32 0.999. c7i.4xlarge (SmolLM2-135M
  Q8_0, `--spec ngram`, 7 cores): code c1 1.037 [0.982, 1.099], c4 1.016, c16 1.006, random c8
  0.998. Evidence: /scratch/davros/w9-serve/{t4,c7i}/ (ab388v2.txt, ab388cv2.txt; traces in
  arnold trace-a/).
- Tests: test_spec_policy's test_slow_start (three slow first steps on a device where no draft
  pays: the policy must end at depth 0) fails with the old walk or the old first-sample rate, each
  alone; test_batch_core_preempt's test_spec_no_draft_rows (requests of 2 tokens, whose one decode
  step has no room for a draft) fails with the old booking (4 depths above 0 measured).
- Affected: src/engine/spec_policy.c, include/engine/spec_policy.h, src/engine/batch_core.c,
  include/engine/batch_core.h, tests/test_spec_policy.c, tests/test_batch_core_preempt.c.
### 2026-12-09: e2e_expert_stream sizes its caches from the model (wip/w9-serve, row 1-19)

- What: the script takes the model's top-k (the `[MoE]` line) and its routed experts (MoE layers
  x experts, from the expert summary) and sizes its caches from them: the small cache holds
  2 x top-k experts, the hotlist's half of the routed experts, the overflow server top-k + 1. Each
  run's stdout and stderr go to separate files; the text is compared on stdout and the run's
  stats are read from stderr.
- Why: on Qwen3-30B-A3B (top-8, 48 x 128 experts) 11 of 22 checks failed on master. None was an
  expert-stream bug. The fixed 4-expert cache is below the 9 slots a top-8 layer needs, so the
  small and ahead runs and the 4-slot server refused to start; the 24-expert hotlist cache missed
  every pick. And with `2>&1` the engine thread's `[gen]` line could land inside the text line
  (the auto run's text line was cut at "asking."), so a same-text check could fail by timing.
  Through a cache of 16 experts (2 x top-8) the mapped, auto, small and ahead runs give the same
  32 tokens.
- Checked: arnold clang release: TinyMixtral 22/22, Qwen3-30B-A3B Q4_K_M 22/22 (187 s). Planted
  bugs, both models: a streamed read 4 KiB past each matrix's offset fails 6 checks (the same-text
  checks, the reads, the preload, the server's text); a victim choice that ignores pins fails
  "ahead: same text". Restored: 22/22.
- Affected: tests/e2e_expert_stream.sh.

### 2026-12-10: the prefill device's wait off the device thread (wip/w9-win, row 2-09)

- What: ovb_prefill_begin hands the host the chunk's wait (`chunk_wait`, through the existing
  DvHost.wait_offload) instead of prefill_end blocking the device thread in
  ov_infer_request_wait_for. The host calls prefill_begin through dv_part_prefill_begin (the
  capture dv_part_begin sets for GPU steps). batch_core's CPU step splits at the chunk's end as a
  GPU stage does: with may_fence it leaves the step in flight once the CPU's rows are done
  (pf_flight), returns the wait, and the next run collects the chunk; batch_core_iterate (may_fence
  0) runs the wait itself. engine.c's fence_path is on for every CPU core with a loop (only a
  prefill chunk can fence there, and its wait is a module's, so accel support is not needed:
  Windows gets it); davros_gpu_fence_waits_total still counts GPU steps only. prefill_dev wraps the
  module's wait so 5-47's chunk timing reads the wait's own start and end.
- Why: ROADMAP 2.9 item 9 (fence-less runtimes complete through a waiter). wini A/B (Core Ultra
  7 258V NPU, SmolLM2-135M Q8_0, one 256-row chunk per request, A/A/B rotated, 6 rounds x 3):
  device thread busy per request A 31.3 ms, A2 30.9, B 5.1; NPU chunk 26.1-26.2 ms and prompt_ms
  31.2-31.7 in all three arms.
- ABI: none. No layout changes; a module of ABI 22 or older never calls wait_offload from
  prefill_begin (the host's prefill_end waits as before), and DvHost.wait_offload refuses a wait
  outside dv_part_begin/dv_part_prefill_begin, so the module's end waits there.
- Affected: src/ov/ov_backend.c, src/backend/backend.c, include/backend/backend.h,
  src/engine/batch_core.c, src/engine/engine.c, src/engine/prefill_dev.c,
  include/engine/prefill_dev.h, tests/test_prefill_dev.c (case 11), tests/test_engine.c (the
  prefill phase), docs/design/npu-openvino.md, CHANGELOG.md (the --device openvino entry).
### 2026-12-10: the Windows e2e failures left after 4-21 (wip/w9-win, row 4-45)

- What: e2e_server_io sends its long prompts with `--data-binary @file` (a 5.7k-id body passed
  Windows' 32 KB command line) and streams 2000 tokens for the /debug/procs label check (200 took
  0.4 s on wini, ending before Git Bash started the probe's curl; davros labelled the request
  proc when probed mid-stream). bind_addr's ipv4_loopback refuses a part with a leading zero:
  Winsock's lookup of `0127.0.0.1` gave no answer, so the text decided, sscanf read 127, and
  the server bound nothing and failed with no word of --api-key. e2e_kv_disk sets
  `MSYS=winsymlinks:nativestrict` before its symlinks (Git Bash's default ln -s copies the
  target and refuses a dangling link). e2e_otlp strips the CR a native curl.exe writes after
  `-w` output.
- Why: the five proposed rows P1-P5 of w9-win2 (report.md); on wini every one passed after:
  e2e_server_io 51/51 (was 48), e2e_kv_disk 33/33 (32), e2e_otlp 16/16 (15).
- Affected: src/api/bind_addr.c, tests/test_bind_addr.c, tests/e2e_server_io.sh,
  tests/e2e_kv_disk.sh, tests/e2e_otlp.sh, CHANGELOG.md (the --host entry).

### 2026-12-10: the agent's command tool on Windows (wip/w9-win, row 4-10)

- What: on Windows execute_command runs `ls`, `cat`, `id` and `uname` as `tree.com /F /A`,
  `more.com`, `whoami.exe` and `hostname.exe` from GetSystemDirectoryW (win_tools; ls's and
  cat's POSIX flags are dropped, their paths passed on, quoted), through cmd_exec_sandbox_run:
  CreateProcessAsUserW with a DISABLE_MAX_PRIVILEGE restricted token, suspended, put in a job
  object (kill on close, one active process, per-process CPU time of timeout + 2 s, 256 MiB
  committed memory, no fault dialog), CREATE_NO_WINDOW, stdout and stderr on one pipe and the
  only inherited handle (PROC_THREAD_ATTRIBUTE_HANDLE_LIST), output past the cap read and
  dropped, TerminateJobObject at the time limit. The path rule refuses what POSIX does plus a
  drive, a root or UNC path, ':' (alternate data streams), `* ? < > | "`, a segment ending in a
  space, a DOS device name in any segment, and a final path (GetFinalPathNameByHandleW) outside
  the working directory's. `echo`, `pwd` and `date` answer in davros on every platform
  (run_builtin): no shell builtin, no child; date's +FORMAT may use C99 strftime conversions only.
- Why: the tool refused every command on Windows (ROADMAP 4.3 item 3, the CreateProcess agent
  sandbox). Lead's ruling (2026-12-10): the POSIX names stay, mapped to System32 twins; the
  three trivial commands built in on both platforms rather than an ls of davros's own.
- Not done: network isolation (the POSIX sandbox has none either); an AppContainer token
  (it would also hide the working directory the commands read).
- Affected: src/agent/cmd_exec.c, include/agent/cmd_exec.h, tests/test_cmd_exec.c,
  tests/test_cmd_exec_rlimits.c.

### 2026-12-10: run_par's pool belongs to the device worker (wip/w9-xtc28, row 5-208)

- What: `DvHost.run_par`'s xtc_par pool (5-186) is a `DvParPool` in each `DeviceWorker`:
  device_main binds it (`dv_par_pool_bind`) before its first job and unbinds it before it
  returns, run_par makes it at its first call there (min(xtc_ncpus(), n) workers, as before;
  a failed create still means the caller runs the items itself), and
  `device_worker_stop_join` frees it after the join. Off a device thread run_par makes and
  frees a pool per call. The engine DST runs seed 0x3ba36bca995538ff, then
  0xb48152b0967f2953 twice, before its sweep.
- Why: 5-186 (74cadb59, with the DST probe 80e930b3) kept one pool for the process. Under the
  simulator its virtual workers carried their parked and late state from one seed's run to the
  next, so 0xb48152b0967f2953's replay dispatched its 4 items in another order whenever
  0x3ba36bca995538ff ran first: `engine_bug0 1000` and the default 151-seed run failed
  "replay differs". In production the pool outlived every engine incarnation.
- Tests: the old backend.c fails the pair at the start of the default run; the fix passes it,
  `engine_bug0 1000`, and check-dst at 200 seeds with gcc and clang. A libxtc question (should
  a virtual pool reset or refuse across activations?) is drafted for the lead.

### 2026-12-10: exact registry lookups in the store DST's checks (wip/w9-xtc28, row 3-105)

- What: the store DST's checks look names up with `xtc_reg_whereis_wait` (a `whereis()` helper)
  instead of `xtc_reg_get`: the drain's lookups of the server and the writer (waiting up to 2 s),
  `server_settled()`, and on_load's writer check (no wait). Seeds 0x99c0099aa6d6fdc8,
  0xbd04c34881f8320c and 0xadd5d62b210ee7 are pinned.
- Why: under buggify `xtc_reg_get` answers a simulated transient miss
  (`reg.whereis.transient_miss`, 1 in 4). In a drain run both lookups missed, so the coordinator
  sent no shutdown and skipped the drain wait; its snapshot read the bytes of a put the server
  was still writing as in flight, and S2 failed. `xtc_reg_whereis_wait` looks up exactly. The
  product releases every byte (the probe's trace releases them right after the snapshot).
- Not changed: the chaos procs' picks of a victim (store and engine DSTs) keep `xtc_reg_get`; a
  miss there skips one kill and decides nothing. The engine DST has no other registry lookup.
- Tests: the plant (`whereis()` on `xtc_reg_get`) fails all three seeds' S2; the fix passes them,
  the store DST's 50 seeds, and a 1000-seed buggify-on sweep (0 failing).
### 2026-12-10: the prefill device's floor from measured costs (wip/w9-npu, row 5-47)

- What: the batch core times the prefill device's chunks (prefill_dev_cost(); a chunk collected
  after the CPU's longer rows is only an upper bound) and the CPU's prompt steps (a start-up line
  at 16 and 64 rows on the server's pool, then served all-prompt passes), and sends a chunk to the
  device from prefill_dev_floor()'s rows, 1 to the chunk, 32 until both are timed.
  /v1/config features.device.prefill.floor.
- Why: a fixed 32 is wrong where the device or the CPU is much slower than wini's (row 5-47).
- Verified: arnold gcc+clang test_prefill_dev 87/87, three plants fail; wini serving A/B against
  master twice: no difference at c1/c4/c16 for SmolLM2-135M or 1.7B (floor 18-46 there).

### 2026-12-10: --device openvino's prompt chunk is 256 rows again (wip/w9-npu, row 5-206)

- What: args_batch_tokens() gives `--device openvino` its own default,
  DAVROS_PARALLEL_BATCH_PREFILL_DEFAULT (256), before the GPU's 512.
- Why: fee8d6e24 (2026-12-04) moved the GPU default to 512, and `--device openvino` took it
  (any device but cpu), so the NPU compiled 512-row graphs while the CHANGELOG, the design doc and
  the NPU report measured and documented 256.
- Verified: test_args (the openvino case fails on the old code).

### 2026-12-10: Qwen2 biases, Qwen3 QK-norm and YaRN in the OpenVINO graph (wip/w9-npu, row 5-49)

- What: ov_graph.c adds the Q, K, V and O biases after their projections, Qwen3's per-head RMSNorm
  of Q and K before RoPE (head width dim / heads), and YaRN's angles in the host's RoPE tables
  (rope_yarn_angle()/rope_yarn_corr() moved into math/rope.h, one copy). `ov_prefill` gains
  DAVROS_OV_TEST_YARN (YaRN on a model without it) and DAVROS_OV_LAYERS (the first n layers).
- Why: Qwen2.5 and Qwen3 were refused by `--device openvino`.
- Verified: wini (OpenVINO 2026.4.1): Qwen3-1.7B on the CPU plugin at f32, no dynamic
  quantization, cosine 1.000000 at every depth; NPU 0.998 at 28 layers (f16 drift, logits
  0.99999); Qwen2.5-0.5B and YaRN x4 match on the NPU.

### 2026-12-10: --device-cache-mb caps the OpenVINO graph cache (wip/w9-npu, row 5-50)

- What: after each graph it writes, the OpenVINO module removes the least recently used .ovblob
  files in `<cache>/openvino` until the rest fit the cap (ov/ov_cache.c); loading a graph marks
  its file used, the running part's graphs and non-graph files are never removed. The cap comes
  from `--device-cache-mb` (default 32768 MiB, 0 for no cap) through DvHost.device_cache_bytes
  (backend ABI 23; ABI_MIN stays 7, an older host gives the default). Config file key and
  /v1/config features.device.prefill.cache_mb.
- Why: nothing bounded the directory; one SmolLM2-1.7B model and context takes about 16 GB of
  compiled NPU graphs and each model, context or driver adds its own.
- Verified: see the commit (arnold gcc+clang, plants; wini MSVC eviction e2e).

### 2026-12-09: an AVX-VNNI form of the Q4_K x8 multi-token GEMM (wip/w9-prefill, row 3-95)

- What: gemm8_q4k_x8_q8k_tokens's body moved to src/math/matmul_q4k_x8_tokens.inc, which
  matmul_q4k_x8.c includes twice: the AVX2 form (maddubs + add_epi16 per step, one madd_epi16 by
  the i16 scales; the code as it was) and gemm8_q4k_x8_q8k_tokens_vex (vpdpbusd VEX per step,
  one mullo_epi32 by the int32 scales s0,s4,s1,s5,s2,s6,s3,s7) under a target attribute, so
  `make dist` and MSVC carry it (Q4X8_HAS_VNNI, the guard q8_0_act.c uses). tn_q4k_x8_vnni_ok()
  picks it from tn_cpu_features_detect()->avx_vnni, once per GEMM on the dispatching thread;
  DAVROS_Q4K_AVXVNNI=0 keeps the AVX2 form. gemm8_tokens_group() is the one call site for both
  the plain and the AMX/VNNI-unit tasks (their AVX2 tail of 8 rows).
- Why: on AVX2 CPUs without AVX-512 (wini's 258V, Alder Lake and later client cores) every
  Q4_K prompt GEMM ran the maddubs kernel; the AMX and AVX-512 VNNI units need AVX-512.
- Bits: same int32 per lane by construction (4-bit weights x int8 activations: eight steps of
  two products reach 30480, so the i16 sums never wrap; both i16 halves of a lane share one
  scale). test_q4k_batch_tokens prints the form and DAVROS_REQUIRE_AVXVNNI=1 asserts it ran;
  on the c7i with DAVROS_AMX=0 DAVROS_Q4K_VNNI=0 every shape runs the VEX form: 21/21. Plants
  (c7i/plant395.log): the scale lanes in order s0..s7, and vpdpbusd with the signed operand
  first, each fail 8 of 21 checks (x8 batched == per-token); restored 21/21. End to end (c7i
  bits395.txt): every prompt row's logits, 15 cells (SmolLM2-1.7B and Qwen2.5-7B Q4_K_M, chunk
  1/128/512 x 1/16 threads, batch 4/16), one hash across the parent (AVX2), the VEX form, the
  VEX form switched off, and AMX on.
- Measured: c7i.8xlarge, DAVROS_AMX=0 DAVROS_Q4K_VNNI=0 (so A runs the AVX2 kernel), 16
  threads pinned, A/A first (B/A 1.000-1.005), 6 interleaved rounds, A = the parent commit:
  SmolLM2-1.7B Q4_K_M pp512 chunk 512 449.6 -> 464.4 (+3.3%, 6/6), chunk 128 504.1 -> 531.9
  (+5.5%, 6/6), chunk 16 +2.9% (6/6), one-row chunks +1.4% (5/6; not this kernel), Qwen2.5-7B
  +3.6% (6/6), batched decode B=4 +1.0% (4/6), B=16 +2.7% (6/6)
  (/scratch/davros/w9-prefill/c7i/ab-p395.txt). The c7i stands in for an AVX-VNNI-only CPU.
  Client CPUs inconclusive: wini (258V, P-cores pinned, 12 rounds, cl / clang-cl / clang-cl
  -mavxvnni) pooled B/A 0.995 / 0.996 / 1.032, every 95% interval containing 1 (win/w395.sum);
  floki (i7-12800H) A/A 0.985-1.163 with the owner's desktop and sync running (floki/).
- Affected: src/math/matmul_q4k_x8.c, src/math/matmul_q4k_x8_tokens.inc (new),
  include/math/matmul_q4k_x8.h, include/math/kernel_copies.h, src/math/kernel_dispatch.c,
  tests/test_q4k_batch_tokens.c, CHANGELOG.md.

### 2026-12-10: CUDA prompt steps write F16 activations from the norm and act_mul; a KL tool (wip/w9-gpufill, row 5-197)

- What: `norm_rows()` runs the RMSNorm in front of Q/K/V and gate/up as `cu_rmsnorm_h()` when
  one of those projections reads F16 activations this step (cuBLAS or cu_kq_gemm): it writes
  `m->xh` with `cu_f32_to_f16()`'s bits (`half_sat()`, saturated at 65504) and F32 only for the
  decode rows a GEMV still reads, and marks `xh_of`, so `mm()` skips its conversion.
  `cu_act_mul_h()` does the same for the down projection's input. Logits are bit-identical to
  master (Llama-3.2-1B F16, SmolLM2-1.7B Q8_0 and Q4_K_M; prompt steps of 8 to 2048 rows, mixed
  and decode steps; T4 and L4). L4 2048-row prompt step: F16 115.6 to 106.2 ms, Q8_0 200.6 to
  183.0, Q4_K_M 198.4 to 180.5.
- Why: the w9-gpufill diagnosis (an L4 2048-row step 118.7 ms against vLLM's 75.9) found the
  casts and the F32 act_mul at 21.9 against vLLM's 6.4 ms of elementwise work a step.
- `tools/kl_divergence.c`: llama-perplexity's `--kl-divergence` on any DvBackendOps backend,
  reading and writing its base format; `tools/kl_bootstrap.py`, a paired chunk bootstrap of two
  runs' per-row KL. Llama-3.2-1B F16, 40 chunks of 512 against davros's CPU: CUDA KLD 8.6e-7,
  top-1 99.96% (master and the branch alike); llama.cpp CUDA 3.6e-4, top-1 98.77%.
- Not done: fused QKV/gate-up (gate-up measured slower on cuBLASLt, QKV 2% of a layer: proposed
  row); two cuBLASLt plans per shape (fix B: faster at 512-2048 rows, 11% slower at 64 and 37% on
  F16 mixed steps; kept off the prefix, proposed row).
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  tests/test_cu_ops.c (part 8), tests/test_cu_prefill.c (DAVROS_CU_BENCH_DUMP),
  tools/kl_divergence.c, tools/kl_bootstrap.py, Makefile, docs/EVAL.md, CHANGELOG.md.

### 2026-12-10: one thread per core by default on x86 without SMT (wip/w9-prefill-444, row 4-44)

- What: tn_threads_for_x86_avx2(logical, physical) (threading/cpu_probe.c): every logical CPU
  when it equals the physical cores (tn_cpu_physical_cores, from xtc_topology), else half.
  tn_get_optimal_thread_count() uses it on x86 without AVX-512 (Linux, BSDs) and on Windows x86,
  which before fell to the generic half-of-logical branch. Calibration and --threads still win
  (src/cli/main.c), and quantize and requant take the same default.
- Why: row 4-44 asked why wini's (Core Ultra 7 258V) prompt speed varies 13% run to run and
  50-165 tok/s unpinned. Found: the package clock (tok/s against the mean P-core clock, corr
  0.97-1.00 by placement; one run held 2.03 GHz at 12 W RAPL for its whole length while
  Performance Limit Flags read 0): a platform power clamp, outside davros. Also found: the
  default was 4 threads on this 8-core no-SMT chip, leaving the LP-E cores idle.
- Measured: wini unpinned, 4 vs 8 threads (the parent build; the change only picks the count),
  paired bootstrap 95%: clang-cl Q4_K_M prompt 1.295 [1.223, 1.378] 6/6; decode (10 rounds)
  Q4_K_M 1.282 [1.202, 1.361] 10/10, Q8_0 1.148 [1.065, 1.210] 9/10; cl Q8_0 decode 1.163
  [1.045, 1.281] 9/10, Q4_K_M 1.128 [0.987, 1.280] 7/10; cl prompt 1.115 [0.989, 1.228] 4/6
  (/scratch/davros/w9-prefill/var/wtab.sum, wtab2.log). c6a.2xlarge with --cpu-options
  CoreCount=4,ThreadsPerCore=1 (a hypervisor-presented non-SMT guest, Zen 3, not bare metal),
  2 vs 4 threads after an A/A (0.997-1.005), 6/6 every cell: prompt 1.965 (Q4_K_M) and 1.979
  (Q8_0), decode 1.344 and 1.407 (/scratch/davros/w9-prefill/ec2v/ab-c444.txt). There master's
  heuristic said 2 and the first-run calibration sweep picked 4.
- Caveat: the CLI's first run on new hardware sweeps 1..N threads and caches its pick, which wins
  over this default; so the change reaches users without a cache (a sanitizer build, a server
  started from another directory on Windows, where the cache sits in the cwd), quantize/requant,
  and the hardware report. Not changed: the AVX-512 branch, ARM.
- Affected: src/threading/cpu_probe.c, include/threading/cpu_probe.h, tests/test_threading.c,
  CHANGELOG.md.

### 2026-12-10: API_MAX_PARTS tied to the batch core's copy (wip/w9-xtc28, row 3-101)

- What: `API_MAX_PARTS_CORE` moves from batch_core.c to batch_core.h, and api_server.h fails the
  build (a negative-size typedef, as row 3-97's) when it differs from `API_MAX_PARTS`.
- Why: batch_core.c sized its per-part arrays (holders, KV I/O queues) by a literal 16 copied
  from api_server.h with nothing tying the two; raising one alone would index past the other.
- Tests: a plant (`API_MAX_PARTS 17`) fails the build at the typedef.

### 2026-12-10: a checksum over the disk KV checkpoint's header (wip/w9-xtc28, row 3-100)

- What: `--kv-disk-dir` checkpoints are file format 5 (KV_DISK_ABI 5), whatever their KV type.
  KvDiskHeader gains `header_hash` (104 bytes) over every field before the hit count, which a
  hit rewrites in place; `header_ok` checks it, `payload_offset` and `scan_one` take the header
  size from the format, and formats 3 (F32) and 4 (typed) still read with their 96-byte header
  and no hash. A hit now writes only the hit fields (the same offset in every format), so it
  neither writes 104 bytes over an old file's tokens nor writes a misread header back. The store
  DST's S6 exemption for a misread header (3-80's interim) is gone. No DST seed is pinned for it:
  the seeds that caught the old check (0xadc4fd6ac6b6347a, then 0xd5336963efd617b8) stopped
  reaching a header misread as the schedule moved, and no seed of a 1000-seed sweep (nor 600 at
  corrupt rates 300 and 600 per 1000) does. test_kv_disk's flips are the guard.
- Why: the sim's corrupt reads flipped a bit of model_key (d57d57 to d57d17); header_ok passed
  it, and the store indexed its own file as another model's, counted in bytes and never matched.
  Only the tokens and chunk table (meta_hash) were covered.
- Tests: test_kv_disk test_header_hash (a bit flipped in model_key, kv_key, n_tokens or
  payload_off is removed, not indexed; formats 3 and 4 written by the test load, and still match
  after a hit); test_kv_types and test_corrupt follow the new layout; e2e_kv_disk's device case
  expects format 5. The plant (no header_hash check) fails the model_key and kv_key flips
  (430/434); n_tokens and payload_off flips fail the size checks either way. A DST injection of
  a header flip, so a planted bug can join check-dst-bugs, is row 3-104.

### 2026-12-10: the store DST waits for the writer before its snapshot (wip/w9-xtc28, row 3-102)

- What: the store DST's coordinator calls a run quiet only when the writer is idle too: its
  mailbox empty and no write between `davros.kvstore.write` and a new injection point,
  `davros.kvstore.written`, at the end of `write_one()` (still masked). Then it makes one
  lookup of tokens no family holds, which the server takes after whatever it is handling, and
  resends it while buggify's spurious full mailbox refuses it. Seed 0xea33f0ddc54b2ca4 is pinned.
- Why: a write for a server killed from outside is the writer's alone, so the snapshot could
  come while the writer still held one; its file landed after the snapshot and S6 failed. With
  the writer idle, the successor could still be rescanning for the writer's 'S' (parked in file
  I/O), so the snapshot needs the barrier lookup behind it. The product was not affected: the
  'S' reaches the successor and its rescan indexes the file.
- Tests: the plant (the old quiet check, no barrier) fails the seed's S6 alone and in the pinned
  run. The new point costs one relaxed atomic load when nothing is attached, like
  `davros.kvstore.write`.

### 2026-12-09: Qwen4 and Qwen3.8-Flash-Next on the CPU (wip/w9-qwen4)

- What: `qwen4exp` loads on the Qwen3.5-MoE loader (weights_from_gguf_qwen35 calls
  weights_from_gguf_qwen4 for the hc mixers and the n-gram embedding, TransformerWeights.q4) and
  runs through transformer/qwen4.c (qwen4_forward_rows, one row through qwen4_forward_one): four
  residual streams per token, a mixer before each block and the head (grouped RMS norm, low-rank
  SiLU gate, mean; the down projection's injection rows weight each stream's share), and at layer
  1 the n-gram embedding (llama.cpp's hash of the token and its two predecessors, 16 IQ4_NL rows
  decoded with gguf_dequant, key/value, a per-stream gate, a dilated causal conv with a history in
  RunState.q4_hist). Under w->q4 the Qwen3.5 attention and MoE rows paths take their input
  unnormed and return their output (q35_block_in/out, moe_ffn_forward_rows_partial), and the
  DeltaNet's norm gate is sigmoid(z). The context is capped at attention.indexer.top_k (2048),
  where QSA's block selection keeps every block and the attention is dense; the indexer is not
  implemented. Refused by name: several PLE layers, an FP8 (scaled) n-gram table, separate hc down
  and inject tensors, injected embeddings, --remote-layers, Vulkan and CUDA. The qwen4 pretokenizer
  is Qwen3.5's.
- Why: owner requirement (w9 brief qwen4): Qwen4-35B-A3B (2026-12-03) and Qwen3.8-Flash-Next.
- Verified: real ggml-org Q4_K_M on a c7i.8xlarge against llama.cpp 279ba5e94, wikitext-2 40x512,
  no BOS, every arm scored against llama.cpp's F32-KV no-repack base (PPL 6.5120): davros PPL
  6.5499, KL 0.0287, same top 93.66%. llama.cpp's own configs: default 6.5512 / 0.0269, repack
  with F32 KV 6.5413 / 0.0263, -ub 128 6.5434 / 0.0268, F16 KV and FA 6.5355 / 0.0238 (the same
  config twice: KL 0). davros's KL sits 0.0018 above the highest (paired bootstrap over chunks,
  95% CI excludes 0) because llama.cpp's CPU BF16 dot rounds the activations to BF16 and davros
  keeps them F32 (Qwen4's BF16 tensors: the FFN and head mixers, ssm_beta_alpha, ple_conv1d).
  Rounding them the same way in a probe build gives 0.0268, PPL 6.5438, inside every arm but
  F16 KV + FA (davros minus default -0.0001, 95% CI -0.0014..+0.0013). Greedy chat (the GGUF's
  template, 48 tokens, 3 prompts), against llama-server in the base's config: prompt tokens
  equal, texts equal on 2 of 3 (the third parts at about token 30); llama-server's own default
  config matches its base config on 1 of 3. --parallel 4: concurrent replies equal sequential 4/4.
  Tiny random qwen4exp (real tokenizer, 8 layers) against llama.cpp: KL 8.9e-5, same top 99.2%.
  test_gguf_loader_checks: degenerate hc = qwen35moe with halved norms, rows = one row, reset at
  position 0, llama.cpp's n-gram hash, the context cap; plants of each part fail a check (C test or
  the tiny file's KL).
- Open: the QSA indexer past 2048 tokens; the MTP draft (separate MTP GGUF; row proposed in the
  w9-qwen4 report); vision; GPU paths.

### 2026-12-09: reasoning_format none keeps a prompt-opened <think> in content (wip/w9-tools3, row 3-91 I)

- What: chat_out_pieces' 'R' piece (the prompt opened the reply's thinking block) sends the
  template's open tag (ChatOut.think_open: `<think>`, or Gemma 4's `<|channel>thought`) and a
  newline as content when the choice has no ReasonSplit (reasoning_format none), and keeps it in
  the exact-replay text. e2e_tools reasoning gives its thinking requests reasoning_budget_tokens
  160, and asks for thinking in the budget-8 check.
- Why: Qwen3.5-0.8B's content started mid-block with no tag; llama.cpp's Qwen parser starts before
  the generation prompt's `<think>\n` (common/parsers/qwen3-coder.cpp:7,85). Qwen3.5-0.8B thinks
  past 300 tokens on "2+3" without a budget, and on its template a request without
  enable_thinking true does not think.
- Affected: src/api/http_server.c, tests/e2e_tools.py, CHANGELOG.md.

### 2026-12-09: DeepSeek, Kimi-K2 and GLM tool calls (wip/w9-tools3, row 3-91)

- What: api/tool_calls gains TOOL_FMT_DEEPSEEK (V3 / R1 / V3.1), TOOL_FMT_KIMI and TOOL_FMT_GLM.
  DeepSeek and Kimi share section_try(): a section marker, calls each from its marker to its end
  marker (ds_one, kimi_one), the section's end; one call that does not parse returns the whole
  section as content, undoing the calls it added. ds_one reads V3.1's `N<｜tool▁sep｜>{json}` and
  V3 / R1's `function<｜tool▁sep｜>N` + ```` ```json ```` fence (SGLang deepseekv31_detector.py,
  deepseekv3_detector.py, line 50 each); kimi_one keeps `functions.N:I` as the call's id
  (kimik2_detector.py:85). glm_try reads `<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>`
  with or without newlines (glm4_moe_detector.py:177-184) and types values with Qwen XML's
  qx_value. qwen_xml_args takes a ParamForm, so GLM's grammar reuses its any-order required
  parameters with GLM's tags (glm-text excludes `</arg_value>`). Detection puts GLM before Hermes,
  as its template names `<tool_call>` too.
- Why: these families' calls came back as content, and GLM's required forced Hermes JSON.
- Not done: DeepSeek V3.2 / V4's DSML form (`<｜DSML｜function_calls>`); no small model of these
  families exists, so they are tested through their templates only.
- Affected: include/api/tool_calls.h, src/api/tool_calls.c, tests/test_tool_calls.c,
  tests/test_tool_replay.c, README.md, CHANGELOG.md.

### 2026-12-09: GPT-OSS harmony: channels and tool calls (wip/w9-tools3, row 3-91)

- What: api/tool_calls gains TOOL_FMT_HARMONY, picked for a template that names `<|channel|>` and
  `<|message|>` (gpt-oss), following llama.cpp's common/parsers/gpt-oss.cpp:68-133. The stream
  reads one message at a time (harmony_head, harmony_body, harmony_call): analysis bodies go to a
  third side, ToolStream.reason (keep_reasoning), final and preamble bodies to content, and a
  `to=functions.N` message (recipient in the role or channel header, stray
  `<|channel|>commentary` prefix skipped) is held to the reply's end and becomes a call. With
  reasoning_format none the analysis message stays in content as written. A reply that is not
  harmony is all content. The required/named grammar is `hm-before tool-call`: analysis or
  preamble messages, whose text excludes `<|end|>` (excluding_rules), then the call's header and
  the schema's JSON; one call, since `<|call|>` ends the reply. http_server runs the harmony stream
  for every chat reply of a harmony template, tools or not (calls_off when none are offered), in
  place of the ReasonSplit; chat_out_reasoning is split out of chat_out_reason_flush so both
  splitters send reasoning the same way. tool_messages_json adds `thinking` (the gpt-oss
  template's name) beside an assistant's reasoning_content. Harmony turns are not kept for exact
  replay: the template refuses channel text in content and needs the turn's tool_calls.
- Why: after the EOG fix, gpt-oss-20b's replies came back as raw channel text in content, and
  required forced the Hermes JSON grammar.
- Affected: include/api/tool_calls.h, src/api/tool_calls.c, src/api/http_server.c,
  tests/test_tool_calls.c, tests/test_tool_replay.c, tests/e2e_tools.py, tests/e2e_tools.sh,
  README.md, docs/WEBUI_GUIDE.md, CHANGELOG.md.

### 2026-12-09: GPT-OSS replies end at <|return|> or <|call|>, not <|end|> (wip/w9-tools3, row 3-91)

- What: tokenizer_collect_eog adds `<|return|>` and `<|call|>` to the end-of-generation names and,
  when both are in the set, takes `<|end|>` out (llama.cpp src/llama-vocab.cpp:3345-3390).
  tokenizer_chat_stops_new no longer stops on `<|constrain|>`, a control token harmony writes
  before a call's JSON arguments but its template never does (llama.cpp's preserved_tokens,
  common/parsers/gpt-oss.cpp:47).
- Why: gpt-oss-20b on master stopped at the `<|end|>` of its analysis message, so CLI and server
  replies held only the reasoning; with `<|end|>` gone, an auto tool reply stopped at
  `<|constrain|>` before the arguments.
- Affected: src/tokenizer/tokenizer_load.c, tests/test_startup_paths.c, tests/test_chat_stops.c,
  CHANGELOG.md.

### 2026-12-09: sliding windows, sinks, output bias, partial and LongRoPE on Vulkan and CUDA (wip/w9-gpufam, row 5-09)

- What: the GPU attention kernels take a layer's sliding window and sink logits (Vulkan: attn,
  attn_gqa with and without split-K, attn_rows with and without split-K; CUDA: attn_kernel with
  attn_reduce, attn_rows_kernel). The window is in PAttn's head-width slot (the shaders read the
  width as the HD constant) so the push block stays 128 bytes. rope.comp and CUDA's rope_kernel
  rotate the first rot dims (Phi-3's partial rotary); both modules upload the LongRoPE long
  factors when the part's context passes the original one, as qwen3moe_run_state.c does. CUDA's
  rope_kernel gains YaRN (Vulkan had it). Both add the attention output bias after wo.
  vk_model_supported and cu_model_supported stop refusing these; Gemma's soft-caps and its
  sliding layers' own RoPE base (rope_freq_swa) stay refused.
- Why: GPT-OSS (5-26, 5-13), Phi-3/4 and Mistral v0.1 were refused on every GPU for these alone.
- Batch invariance: a split's or a prompt block's tiles stay at their multiples of the tile from
  position 0 and start at the one holding the first visible position; a tile a row sees none of
  adds nothing (weights 0, correction 1), so a row's bits do not depend on its block. A sink rides
  on chunk 0 of a split (attn_reduce adds it once). Every sink load reads a valid address and then
  selects (llvmpipe faulted on a skipped load of address 0, as with attn.comp's rowmap).
- Tests: test_vk_ops test_attn_window_sinks (all five kernel forms against an f64 softmax, window
  100 at positions 260..299, 1e-5 relative L2) and test_rope_partial; test_cu_ops attn_parts's
  window-90 run and rope_parts (plain, YaRN, partial); test_vk_model / test_cu_model part 17 (a
  window of 20 on alternate layers, an output bias, and sinks on the wide-head path, planted into
  the test model) against the CPU; supported_refusals in both. Each change planted out fails its
  own check (arnold UHD 630 and a T4).
- Found on the way: CUDA's YaRN blend contracted to an FMA moved the outputs 4e-4 at 40000
  positions; it rounds as the CPU's now. test_cu_model's cpu_kv_to_f16 did not round the
  wide-head cache (Qwen3), so its CPU reference kept F32 KV.
- Affected: src/gpu/shaders/{attn,attn_gqa,attn_rows,rope}.comp, src/gpu/vk_model.c,
  src/cuda/cu_kernels.cu, src/cuda/cu_model.c, include/cuda/cu_kernels.h, tests/test_vk_ops.c,
  tests/test_vk_model.c, tests/test_cu_ops.c, tests/test_cu_model.c.

### 2026-12-09: a killed disk store gives back its queued checkpoints (wip/w9-xtc28, row 3-83)

- What: kvstore's 'P' (a checkpoint for the server) and 'D' (the writer's word on a write) are now
  `xtc_svr_cast_dtor` casts (libxtc a3d44713, report 42). A 'P' the server never saw goes to
  `put_lost`: its bytes leave `inflight`, the checkpoint is freed, and it counts as a `server`
  drop. A 'D' the server never saw goes to `done_lost`, which orphans its write as a refused 'D'
  does (`write_orphaned`: free the record, ask the next server to settle). Before, libxtc freed
  both unread with the dead mailbox, so their bytes stayed in `inflight` for good and the cap bound
  early. `KvDoneMsg` carries the write's record for `done_lost`; a 'D' built elsewhere (the tests'
  forged ones) carries NULL and is skipped.
- The writer now resends an 'S' that a full mailbox refused: with buggify on, a successor whose
  init scan ran before a dead server's write landed learned of the file only from that 'S', and a
  lost one left S6 off (seed 0x6d2c57ac7a228d56). A destructor tries once (it must not block): its
  'D' was queued after the file landed, so the successor's scan sees the file anyway.
- Tests: the store DST kills the server from outside in 1 of 7 chaos turns, whatever its mailbox
  holds, and S2 (inflight 0 at quiescence) must hold; planted bug 22 (casts without the
  destructor) fails S2 (seed 0x4e115049ed00080c) and joins check-dst-bugs.
- Affected: src/kv_cache/kvstore.c, tests/dst/kvstore.c, tests/test_kv_disk.c, Makefile,
  CHANGELOG.md.

### 2026-12-09: the store DST runs with libxtc's buggify on (wip/w9-xtc28, row 3-80)

- What: `kvstore_bug0` turns libxtc's buggify on by default (`DST_KV_BUGGIFY=0` turns it off),
  so `make check-dst` and check-dst-bugs run the store under every site, `proc.mbox.spurious_full`
  among them. In half the runs 1 to all of the clients have a 4-message mailbox kept full by a
  filler proc, so the store's replies meet a full caller mailbox. kvstore's two
  `xtc_svr_call(..., -1)` calls (held_prefix, kvstore_fetch) keep timeout -1: since libxtc
  a3d44713 a live server's reply passes the caller's cap (report 41) and a dead server ends the
  call with its DOWN.
- Interim: S6 is exempted in a corrupt-I/O run when the bytes agree and every file the index
  misses carries the run's model key on disk: a corrupt read of a header field no hash covers
  (seed 0xadc4fd6ac6b6347a) indexes our checkpoint as another model's. Row 3-100 removes it.
- Verified: with libxtc's planted bug 229 (REPLYCAP: a reply obeys the cap again) forced on,
  `kvstore_bug0 50` fails on its first seed, 0xda75c0 (liveness, 4 of 8 clients; 2 of 8 with
  buggify off); without it 50 seeds pass and the 200-seed per-seed sweep has no failure.
- Affected: tests/dst/kvstore.c, src/kv_cache/kvstore.c (comment).

### 2026-12-09: the disk store's drain stops once its mailbox is empty (wip/w9-xtc28, row 3-99)

- What: on the app's drain the kvstore server stayed for the engine's shutdown checkpoints and then
  cast itself a one-byte 'Z' to stop behind them. A full mailbox (or the sim's spurious_full)
  refused the cast, and the server returned XTC_SVR_STOP at once: a write still pending kept its
  bytes in `inflight`, and the puts queued ahead were never read. Now `draining` is set when the
  engine is gone (the shutdown message with no engine, or the engine's DOWN), and every handler
  returns through `pending_settled`, which stops once no write is pending and
  `xtc_proc_mailbox_stats()` shows the mailbox empty. No marker, so nothing to refuse.
- Found by the store DST with libxtc's buggify on after the a3d44713 bump (report 41 had hidden it:
  on master 19 of 50 buggify-on seeds hang first): seed 0x93517228625d4d47, S2 with 32 KiB left
  in flight.
- Tests: test_kv_disk's full_drain_driver (the engine's DOWN reaches an 8-message mailbox that is
  full behind a put; the put must be written and released before the server stops), and the store
  DST runs that seed with buggify on before its sweep.
- Affected: src/kv_cache/kvstore.c, include/kv_cache/kvstore.h, tests/test_kv_disk.c,
  tests/dst/kvstore.c.

### 2026-12-09: libxtc main a3d44713, the XTC_2.8 symbols (wip/w9-xtc28, row 2-35)

- What: the submodule moves from main `66f7e02c` (ABI 2.7.0) to main `a3d44713`
  (v2026.12.04-19). `dist/version.in` still reads 2.7.0, so `davros --version` and
  `/debug/runtime` print `2.7.0`, while `dist/libxtc.map` has the new `XTC_2.8` node
  (`xtc_send_owned_dtor`, `xtc_svr_cast_dtor`, report 42). `xtc_svr_reply`, `xtc_fsm_reply`
  and the supervisor's add_child reply to a waiting in-process caller are no longer refused
  for a full mailbox (report 41). No davros code has to change for the bump.
- Affected: third_party/libxtc, CHANGELOG.md.

### 2026-12-09: Q8_0's VNNI kernels on MSVC builds (wip/w9-prefill, row 4-41)

- What: q8_0_act.c's Q8A_HAS_VNNI guard accepts _M_X64 with MSVC as well as __x86_64__, and
  Q8A_TARGET(isa) is the target attribute under gcc and clang and nothing under MSVC.
- Why: the w9-prefill probe found MSVC never built the AVX-VNNI / AVX-512 VNNI forms of the Q8_0,
  Q5_0 and Q5_1 kernels (__x86_64__ undefined; no target attributes), so MSVC release binaries ran
  AVX2 maddubs on the 258V where clang-cl builds ran VNNI.
- Evidence: MSVC 19.52 /arch:AVX2, dumpbin /disasm of q8_0_act.c.obj: 72 vpdpbusd, VEX (C4) in the
  6 _vex kernels and EVEX (62) in the 6 _evex ones; 0 without the change
  (/scratch/davros/w9-prefill/win/dis1-evidence.txt). Bits: SmolLM2-1.7B Q8_0, 256-token prompt,
  every row's logits hash equal with DAVROS_Q8A_VNNI=1 and 0 and to the build without the change.
- Measured: wini, 6 interleaved rounds, 4 threads pinned to the P-cores, benchlock held with no
  other worker's process at any round's start or end: c/b 0.92-1.13 by cell, inside the host's
  7-18% run-to-run CV (master's arm too): ships on correctness (/scratch/davros/w9-prefill/wini/).
- Affected: src/math/q8_0_act.c, CHANGELOG.md.

### 2026-12-09: a prompt step's norms, RoPE and KV stores over the pool (wip/w9-prefill, row 3-93)

- What: transformer_norm_rows() (forward.c) for the attention and FFN pre-norms; in
  attention_forward_rows, rows_qk_task (q/k/v bias, QK-norm, RoPE) and rows_kv_store_task (the KV
  stores, F32 and quantized) over the pool past tn_act_rows_pooled()'s gate. The KV stores pool
  only when rows_kv_disjoint() holds (one state, rising positions inside its window); a step of
  several sequences keeps the serial store (states can share cache blocks). sw_advance() stays
  serial. No norm fused into a quantize: sb->xb's floats feed Q/K/V, their LoRA, gate/up and a
  parallel FFN unchanged. bench_pp gained --kv-type.
- Why: after row 3-92, ~50 of the 66 ms left serial in a 512-row SmolLM2-1.7B pass on a c7i were
  these loops (TN_STEP_TIMING: KV write 19, RoPE 13, norms 15).
- Bits: test_forward_batch test_pooled_rows_match_one_row (136 rows, dim 512, kv_dim 256, 1/2/5
  threads, F32 and i8 KV, logits and every KV byte against one row a step); plants: norm or RoPE
  on the chunk's first row fail the existing batch tests, a KV-store or q/k dispatch one row short
  fails the new one. c7i every-row logits hash equal to master's, 23 of 23 cells.
- Measured: c7i.8xlarge, 16 threads, A = row 3-92, 6 rounds after an A/A (1.001-1.006): 1.7B
  pp512 Q4_K_M 1199.0 -> 1364.6 (+13.8%; 128-row passes +10.3%), Q8_0 1350.0 -> 1587.2 (+17.6%;
  +14.0%), pp2048 +13.5%; 7B Q4_K_M +4.2%, Q8_0 +6.6%; one-row and batched decode level.
  Evidence /scratch/davros/w9-prefill/c7i/ab-p393.txt, ab-aa393.txt.
- KV-matched long prompts (c7i, 8192 tokens, one round, 16 threads; master with both rows not yet
  merged: davros = master ea80cffc1 + the bench_pp tools): davros F32 KV against llama.cpp F16 KV
  (fa on): SmolLM2-1.7B Q8_0 482.0 / 465.8, Q4_K_M 454.4 / 456.9, Qwen2.5-7B Q8_0 222.3 / 191.6,
  Q4_K_M 202.6 / 182.8 tok/s; 8-bit KV, davros i8 against llama.cpp q8_0: 285.8 / 113.0, 279.4 /
  107.9, 124.4 / 65.2, 117.9 / 63.6. Both engines' 8-bit caches cost them prompt speed at
  8192 (davros 0.56-0.61x of its F32, llama.cpp 0.24-0.35x of its F16). With F32 against F16
  davros reads twice the KV bytes and still leads on the 7B.
- Affected: include/transformer/forward.h, src/transformer/{forward,attention,ffn}.c,
  tests/test_forward_batch.c, tools/bench_pp.c.

### 2026-12-09: config saves on Windows replace the file beside a reader (wip/w9-win, row 4-12)

- What: davros_config_load reads through davros_file_read (xtc_fs_open, which shares
  FILE_SHARE_DELETE on Windows) instead of fopen, and davros_mkdir_parents makes each missing
  parent with xtc_fs_mkdir_mode(0700) instead of mkdir(2) or _mkdir, which on Windows gives the
  directory a protected owner, SYSTEM and Administrators DACL.
- Why: the change trace of 2026-11-18 left config saves off on Windows; 93c69e7d turned them on
  but a save still failed with 500 "cannot write" whenever another reader of the file held it:
  libxtc's POSIX-semantics rename replaces a file only its xtc_fs_open readers hold, and the CRT's
  fopen opens without FILE_SHARE_DELETE (test_config_writer, which said so in a Windows-only
  branch, saw 13 of 40 saves succeed). The directory that may hold an API key took the parent's
  inherited ACL on Windows (POSIX: 0700).
- Verified: wini MSVC, files touched and each build log naming the planted file:
  test_config_writer 20/20 three times; with the old fopen loader planted, "40 saves of one key
  from two procs succeed" fails three times. test_davros_config 47/47; with _mkdir planted, "its
  new directory has an owner-only DACL" fails. A probe (rename_probe.c, 400 renames over a file a
  thread opens and reads in a loop): 0 failures with an xtc_fs_open reader, 182-187 with fopen.
- Affected: src/config/davros_config.c, src/runtime/file_io.c, tests/test_config_writer.c,
  tests/test_davros_config.c.

### 2026-12-09: the SIGTERM e2e checks run under Git Bash (wip/w9-win, row 4-21)

- What: tests/windows/e2e_env.sh replaces kill for the scripts it is sourced into: kill -TERM
  (or a bare kill) of a davros process, or of the timeout wrapping one, runs Git's
  getprocaddr64.exe, which injects kernel32's CtrlRoutine with CTRL_BREAK_EVENT into that one
  process. Every other process and signal goes to the real kill.
- Why: Git Bash's kill -TERM on a native process is TerminateProcess: no handler runs, the
  server exits 143 and drains nothing, so every check of a drain, a shutdown checkpoint or a
  trace spill failed on Windows. A Windows service manager (NSSM, WinSW) stops a console program
  with a console control event and kills it only when that fails, so the harness sends what a
  service manager sends and davros needs no change. Ctrl-Break, because a process Git starts in a
  process group of its own has Ctrl-C turned off. Git's own kill -INT injects the same thread,
  but its wait then reports 130 whatever davros returned. The first wrapper (2026-11-27, gone in
  1cc8aa0c) sent kill -INT and waited in Python, and hung when the pid was timeout's.
- Verified: wini, MSVC build, Git Bash: e2e_server_io 43 -> 48 of 51, e2e_kv_disk 28 -> 32 of
  33, e2e_otlp 10 -> 15 of 16; every SIGTERM, drain, shutdown checkpoint and trace-spill check
  passes. The five left fail for reasons of their own (proposed rows in the w9-win report).
- Affected: tests/windows/e2e_env.sh.

### 2026-12-09: the Windows server drains through libxtc, on main's thread (wip/w9-win, row 2-06)

- What: on Windows `--server` runs api_server_run, as on POSIX: one xtc_app on main's thread,
  drained by xtc_app_drain_on_signal, which libxtc 2.7 implements there (Ctrl-C, Ctrl-Break, a
  console close, and raise(SIGTERM) from any thread). main.c's console handler, its event and
  wait_for_shutdown are gone, and the server no longer runs its app on a second thread there;
  api_server_start keeps the app thread for `davros batch` and the tests. A second server on a
  port in use fails on Windows too (the listener passes reuseaddr = 0 there; libxtc report 46).
- Why: ROADMAP 2.8's app-thread row, and one shutdown path on every platform.
- Verified: wini, a 96-token request in flight: Ctrl-Break, Ctrl-C and a console close each
  answer it (200, 96 tokens) and the server exits 0 in 0.2-1.0 s, MSVC and clang-cl.
- Affected: src/cli/main.c, src/api/http_server.c, include/api/api_server.h.

### 2026-12-09: MSVC builds placement.c without C4723 (wip/w9-win, row 4-25)

- What: placement_pick_fit and placement_mix_tps take a device's rows per second from rate_at()
  (rows over the line's cost) instead of dividing by cost_at(), whose 0.0 arm for no layers MSVC
  read as a possible divisor after inlining (C4723 twice at the cost_at line, on every MSVC
  build since the planner came in). Every caller passes rows >= 1, so the value is the same.
- Why: the zero-warning rule holds on MSVC too (w8-plat8 found it on wini).
- Affected: src/engine/placement.c.
### 2026-12-09: the Windows test tree builds and passes ctest (wip/w9-win, rows 4-39 and its test fixes)

- What: the CMake test build works with MSVC and clang-cl on Windows (it failed with both on
  master): locals named near/far (Windows macros) renamed, a VLA gone, cu_nccl.c's <strings.h> in
  its POSIX branch, test options keyed on the MSVC variable (clang-cl's compiler id is Clang),
  POSIX-only statics guarded. Then four ctest failures, all in the tests: the ABI 12 fake module
  was not built on Windows; the RWKV references' RW() comma macro shared one name buffer between
  two arguments (MSVC evaluates both names first, so the reference read the bias as the weight);
  the loopback port pickers asked for SO_REUSEADDR, which on Windows binds a port another socket
  listens on (two fake workers, one port, a hang).
- Why: the zero-warning rule and the definition of done hold on Windows; no Windows ctest had run
  since these landed. test_expert_cache still hangs on Windows: libxtc's xtc_aio_preadn parks
  after IOCP finishes its reads inline (a libxtc report).
- Affected: CMakeLists.txt, src/cuda/cu_nccl.c, src/memory/mapped_file.c, tests/.

### 2026-12-09: a tensor-parallel step launches its ranks at once (wip/w9-xtc3, row 5-186)

- What: DvHost.run_par (backend ABI 22, DV_ABI_RUN_PAR) runs fn(arg, i) for each of n items at
  once on one libxtc xtc_par pool (min(xtc_ncpus(), n) workers named dv-par, the calling device
  thread as worker 0), one dispatch at a time. cu_tp_begin hands each rank's start event and
  graph launch to it, so the ranks' graphs are launched together instead of rank 3 first and
  rank 0 last. DAVROS_CU_TP_SERIAL=1 (tests, A/B) and a host without run_par launch rank by rank
  as before; a step without a graph for every rank is unchanged.
- Why: 5-139 measured 0.69 ms of host time per cudaGraphLaunch at 72B on a T4, so the four
  launches staggered the ranks by up to 2.1 ms and the early ranks waited in every all-reduce.
- Caveats: DV_BACKEND_ABI_MIN stays 7; only the host's g_host initializer grows. The CUDA module
  keeps linking no libxtc: the pool is the host's. --isolate-engine refuses tensor parallel, so a
  child never runs a TP step. Under the simulator xtc_par steps virtual workers on the caller.
- Tests: test_backend_load test_run_par (4 x 30 ms in about 33 ms on distinct threads, each item
  once, a nested call and n out of range refused); tests/dst/engine.c runs run_par over 2 to 4
  items under the simulator before each seed (each once, the order in the fingerprint).
- Measured (g4dn.12xlarge, 4 x T4 on PHB, NCCL 2.28.9, graph-level nsys at c1): the ranks'
  start spread per step 0.73 -> 0.01 ms at 7B Q4_K_M and 2.17 -> 0.01 ms at 72B Q4_K_M; device
  0's idle between its graphs 0.97 -> 0.26 ms (7B) and 2.84 -> 0.67 ms (72B). 7B server tok/s, 6
  interleaved rounds against master with an A/A: c1 +2.2%, c4 +1.4%, c16 +1.1%; the branch with
  DAVROS_CU_TP_SERIAL=1 equals master. 72B, 3 rounds: c1 +1.1%, c4 +0.7%, c16 +0.1% (A/A within
  0.1%); davros_gpu_step_gap_seconds 3.3 -> 2.3 ms a step. Greedy texts sent one at a time are
  byte-identical.
- Files: include/backend/backend.h, src/backend/backend.c, src/cuda/cu_model.c,
  tests/test_backend_load.c, tests/dst/engine.c, CHANGELOG.md.

### 2026-12-09: the Vulkan and OpenVINO modules build on Windows again (wip/w9-npu, rows 4-42, 4-43)

- What (4-42): `vk_model.c` probe_step()'s sync_file wait (`poll()`) sits under `!_WIN32`, as
  vk_model_forward()'s already did; on Windows the fence is never exported.
- What (4-43): gguf_block_size(), gguf_block_elems() and gguf_row_bytes() moved from
  `gguf_reader.c` into `core/gguf_reader.h` as static inline functions, so the OpenVINO module
  (`ov_graph.c` row_bytes()) uses the binary's own tables without linking the binary. The
  Makefile links `davros-vulkan.so` and `davros-cuda.so` with `-z defs` (MOD_DEFS: not with
  sanitizers, not on macOS), and links `ov_graph.c` + `ov_ir.c` alone with `-z defs`
  (`build/ov/ov_graph_defs.so`) before test_ov_graph; CMake adds `-z defs` to the three module
  targets outside Debug on Linux and the BSDs.
- Why: master 6f94e549 failed to build on wini with either module (MSVC C2079 on `pollfd`, from
  8e7be6a65; LNK2019 `gguf_row_bytes` in `davros-openvino.dll`, from bea7591e8). Linux hid the
  second: dlopen resolved the call from the binary's exported symbols. The tables went into the
  header rather than a DvHost op: they are two switches and a division, a DvHost op needs an ABI
  bump, and one copy cannot drift. A module-local table (the first fix) was a second copy.
- Verified: arnold gcc 16 and clang 22, `make release VULKAN=1` 0 warnings with `-z defs` on the
  module link; test_ov_graph 34/34; planted: master's `ov_graph.c` fails `ov_graph_defs.so`
  (undefined `gguf_row_bytes`), a `tn_get_free_ram()` call planted in `vk_backend.c` fails
  `davros-vulkan.so`; restored, both link. The Vulkan module has no undefined symbol but libc's
  and libvulkan's (nm -uD). The CUDA module was not linked (no CUDA host in this step); by source
  it calls davros only through `g_host->`. wini MSVC and clang-cl: in the READY line.

### 2026-12-09: the disk store's drop counters have one slot per cause (wip/w9-xtc28, row 3-97)

- What: `KvStore.drops` was `atomic_llong drops[4]` for the five `KV_DROP_*` causes, so a put
  refused by a full server mailbox (`KV_DROP_BUSY`, index 4) added 1 past the array, onto
  `no_writer_warned` and its padding, and /metrics read `cause="busy"` from there. The array
  is now `drops[KV_DROP_N]`, the enum moves above the struct, and a negative-size typedef fails
  the build if the two ever differ again. Sanitizers cannot see it: the write stays inside the
  struct. From 678d5ec5 (2026-12-07), unreleased, so no CHANGELOG entry of its own.
- Test: test_kv_disk's busy put checks that `no_writer_warned` stays 0 after the busy drop
  (it reads 1 with `drops[4]`).
- Affected: include/kv_cache/kvstore.h, tests/test_kv_disk.c.

### 2026-12-09: a prompt GEMM's activation rows quantized over the pool (wip/w9-prefill-392, row 3-92)

- What: tn_quantize_q8k_rows() and tn_quantize_q8_0_act_rows() (math/act_rows.c, new) run the
  one-row quantizers for each of a step's rows, the rows split over the SIMD pool from 32k floats
  (ACT_ROWS_POOL_FLOATS; tn_act_rows_pooled()). Every multi-token GEMM that quantized its rows in
  a loop on the dispatching thread calls them instead: Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL
  (parallel_matmul_q8a_tokens), Q4_K, Q4_K_X8, Q6_K, the K-quant and IQ kernels
  (parallel_matmul_kq_tokens), NVFP4, and the Q8_0 16-row form (its own task, which also takes
  each row's block offsets). tools/bench_pp gained a pool line (time inside dispatches, the join,
  the rest), a batched-decode logits hash and --all-logits (a hash of every prompt row's logits);
  CMake gained a bench_pp target with the release's flags.
- Why: the diagnosis (/scratch/davros/w9-prefill/diagnosis.md) found a third of each 512-row pass
  on a c7i.8xlarge (16 threads) with 15 of 16 workers parked, mostly in quantize_to_q8k and
  tn_quantize_q8_0_act on the calling thread: serial time 182 of 562 ms (Q4_K_M), 66 after.
- Bits: unchanged. Each row goes through the same one-row quantizer as before; the split only
  decides which thread runs it. test_q8a_tokens test_act_rows_pooled_match_one_row (2 and 37 rows
  of 2048, 1/2/5 threads, memcmp against the one-row calls); plants: a wrong row, a short
  dispatch, the pool never used, each fails it. test_prefill_chunked
  test_row_logits_match_across_passes: every row's logits of a 600-token prompt equal across
  passes of 1, 128 and 512 rows on 4 threads; a plant that hands a GEMM the previous GEMM's
  quantized rows (K and V fed Q's, up fed gate's) passes every unit test and fails this one. End
  to end (c7i, bench_pp --all-logits, 600-token prompts): every row's logits hash equal to
  master's at chunk 1, 128 and 512, 1 and 16 threads, on SmolLM2-1.7B Q8_0 and Q4_K_M and
  Qwen2.5-7B Q4_K_M, and the batched decode at 4 and 16 rows (23 of 23 cells).
- Measured: c7i.8xlarge (taco), cpus 0-15, 16 threads, A = master + the tools, 6 interleaved
  rounds after an A/A (B/A 0.994-1.001): SmolLM2-1.7B pp512 Q4_K_M chunk 512 931.9 -> 1195.3
  (+28.3%), chunk 128 840.9 -> 1073.2; Q8_0 chunk 512 1053.8 -> 1356.2, chunk 128 977.7 ->
  1250.0; pp2048 Q8_0 849.8 -> 1050.5; Qwen2.5-7B Q4_K_M 303.6 -> 365.4 (+20.3%), Q8_0 344.5 ->
  415.1; chunk 1 89.5 -> 89.1 (level); batched decode 4 rows 228.9 -> 232.0, 16 rows 493.9 ->
  534.5 (+8.2%). Every cell won 6 of 6 but chunk 1 (3 of 6). Evidence /scratch/davros/w9-prefill/
  ab-p1.txt, ab-aa2.txt.
- Not done: P-2 (row 3-93, the norms, RoPE and KV stores over the pool) is the next commit on the
  stream; quantizing once per distinct input (Q/K/V share one input) was not needed once the
  quantize runs on every thread, and stays unbuilt.
- Affected: include/math/act_rows.h, src/math/act_rows.c, src/math/{matmul_q4k,matmul_q6k,
  matmul_kq,matmul_nvfp4,q8_0_act,q8_0_r16}.c, include/transformer/dense_matmul_dispatch.h,
  CMakeLists.txt, tests/test_q8a_tokens.c, tests/test_prefill_chunked.c, tools/bench_pp.c.

### 2026-12-09: 8-bit KV tensor parallel bounded by the cache's own error (wip/w9-gemv2, row 5-189)

- What: test_cu_model's tensor parallel check on the 8-bit KV cache runs the main part (F16
  cache) beside the 8-bit one on the same prefill and 16 decode steps; TP's largest diff from the
  8-bit part must stay within `KV8_TP_OWN` (1.5) times the 8-bit part's largest diff from the F16
  one, plus `KV16_MAX_DIFF`. The fixed `KV8_TP_MAX_DIFF` (2e-2) is gone.
- Why: on SmolLM2-1.7B Q3_K_M TP x2 reached 2.00e-2 against the fixed 2e-2, with TP right (argmax
  same, ranks' x bitwise equal, F16-cache TP 4.6e-4). The probe showed the 8-bit cache's own error
  on the same steps is 1.98e-2: the all-reduce's rounding flips codes and moves the logits by about
  that much. T4 pair: TP against own error at most 1.19x on three models; 2x passed a rank with its
  attention scale 10% off (3.78e-2 against 3.91e-2), 1.5x fails it.
- Affected: tests/test_cu_model.c (parts 13 and 16).


### 2026-12-09: Qwen XML tool calls (wip/w9-tools2, row 3-91)

- What: api/tool_calls gains TOOL_FMT_QWEN_XML, picked for a template that names `<tool_call>`,
  `<function=` and `<parameter=` (Qwen3.5/3.6, Qwen3-Coder, Qwen4, Nemotron 3 Nano, StepFun 3.5).
  The parser reads a call as SGLang's qwen4_detector.py and vLLM's qwen_coder.rs do (a value runs
  to the first `</parameter>` and loses one newline at each end) and types each value by the
  tool's parameter schema, trying the schema's types in order (tool_stream_set_tools). The
  required/named grammar writes that form: required parameters in any order (up to 6), optional
  ones after, text values that cannot hold `</parameter>` (a KMP exclusion), calls with or without
  a newline between them. gen_session moves a tool grammar past the `<think>` the prompt opened
  (GenerationParams.grammar_think), as llama.cpp feeds the generation prompt to its grammar.
- Why: on master Qwen3.5-0.8B's calls came back as content (auto), and required forced Hermes JSON,
  which the model repeated 7 times to max_tokens. With thinking on, the grammar without the prefill
  left `<think>` in reasoning_content.
- Affected: include/api/tool_calls.h, src/api/tool_calls.c, src/api/http_server.c,
  include/transformer/gen_params.h, src/transformer/gen_session.c, tests/test_tool_calls.c,
  tests/test_tool_replay.c, tests/e2e_tools.py, tests/assets/tool_templates/, CHANGELOG.md.


### 2026-12-09: --expert-stream reads a split GGUF's experts from their own split (row 5-175)

- What: `ExpertCacheOpts` takes the model's files (`paths`, `n_paths`) and `ExpertSrc.file[3]`
  names each matrix's file; the cache opens one fd per file (`open_files`: direct I/O only when
  every fd reads past the page cache, the largest alignment) and a read job reads each matrix
  from its own fd. `moe_stream_attach` takes the `SrcModel` instead of a path and a data offset
  and places each MoE layer's expert tensors in the file whose mapping holds them
  (`place_layer`, `src_model_gguf_file`, which replaces `src_model_data_offset`); `SrcModel`
  keeps each file's path. main.c's one-file refusal is gone.
- Why: a 671B ships as gguf-split shards; --expert-stream refused them ("needs a GGUF in one
  file").
- Affected: expert_cache.c/.h, moe_stream.c/.h, src_model.c, src_tensor.h, src_model_build.h,
  main.c, tests/test_expert_cache.c (test_split_model), test_backend_split.c,
  tests/e2e_expert_stream.sh (E2E_SPLIT_MODEL).
- Checked: arnold gcc test_expert_cache 130/130; every matrix read from file 0 (the one-file
  reads) planted fails the split model's logits, direct and buffered; e2e_expert_stream on
  TinyMixtral with its 4-way llama-gguf-split 22/22 (master refuses the split file); Qwen3-30B-A3B
  Q4_K_M split in 3 (--split-max-size 7G), 4 GiB cache: the one file's text and counters (14267
  asked, 56.7% hits, 0 from the mapping), the same as the mapped run's text (1-19 does not show
  in this 32-token CLI run).

### 2026-12-09: legacy DeepSeek files with a query LoRA split attn_kv_b at load (row 5-171)

- What: `moe_config_from_gguf` sets `mla_absorbed` for the split layout (`key_length_mla`) and for
  a legacy file (unsplit `attn_kv_b`, no `_mla` keys) with a query LoRA (`attn_q_a`); the legacy
  query-LoRA refusal in `gguf_arch_check` is gone. `load_mla_split_layer` builds such a file's
  `attn_k_b`/`attn_v_b` stacks from `attn_kv_b` (`mla_split_kv_b`, after llama.cpp's
  conversion/deepseek.py): head h's nope key rows transposed into a k_b stack (F16 from a
  quantized file's values; F32/F16/BF16 files element by element), its v value rows copied in the
  file's type. The pages of `attn_kv_b` are released once split.
- Why: unsloth's DeepSeek-V3-0324 (and other V3/R1 files converted before the split) were refused.
- Gate: a legacy file without a query LoRA (DeepSeek-V2-Lite) keeps the fused MLA. An ungated
  build ran V2-Lite Q4_K_M absorbed on a c7i (8 threads): decode +22% at 128 positions and 2.8x
  at 4096, KV 62208 B a position against 470016, but a 4096-token prompt 36% slower (38.4 against
  60 tok/s); row 5-190 (decompressed prefill, absorbed decode) lifts the gate.
- Why F16 for a quantized k_b: a Q8_0 copy re-rounds values the file already rounded and flipped
  near-tied greedy picks the converted file and the file's values agree on (V2-Lite, ungated).
- Affected: gguf_loader.c, tests/test_gguf_loader_checks.c (test_deepseek2_legacy_kv_b_split,
  test_deepseek2_legacy_kv_b_split_q8_0, the V2-Lite header stays fused).
- Checked: arnold gcc 483/483; master's loader and four planted split bugs each fail; V2-Lite
  greedy text equals master's on 3 prompts; dsv3-tiny-f32 rewritten legacy (to_legacy.py)
  refused on master, the split file's 16 greedy ids on the branch.

### 2026-12-09: CUDA Q, K and V decode GEMVs in one launch (wip/w9-gemv2, row 5-188)

- What: `gemv_kq8_kernel`'s body moves into `gemv_kq8_body` (forceinline), which
  `gemv_kq8_kernel` and the new `gemv_kq8_segs_kernel` call. `cu_gemv_kq8_segs` runs up to
  CU_KQ8_SEGS (3) Q4_K/Q6_K weights on one 8-bit input in one launch: segment s owns a range of
  blocks and runs as its own launch would (same block shape, same reduction), so each output keeps
  `cu_gemv_kq8`'s bits. `record_attn` calls `qkv_segs`, which takes it when `mm()` would run wq,
  wk and wv each on `cu_gemv_kq8` (`on_kq8`); otherwise the three `mm()` calls as before. A
  DAVROS_CU_KQ8_WR of 4 for the step's rows makes `cu_gemv_kq8_segs` return 1 and the three
  launches run.
- Why: on models with few KV heads K and V are a fraction of Q's rows (a 7B's 512 of 3584): on a
  T4 their one-row launches ran 64 blocks for 8.7 us each, about 124 GB/s, two a layer. T4, 6
  rounds with an A/A (medians within 0.3%): Qwen2.5-7B Q4_K_M and Q6_K -0.4..-1.2% at 1 to 16
  rows, SmolLM2-1.7B Q4_K_M -1.9..-2.7% at 4 to 16 rows (its one-row cell is noise).
- Note that the first form indexed the kernel's parameter struct by a runtime segment number,
  which put the struct in a 96-byte stack frame: SmolLM2-1.7B's fused launch took 125 us against
  the three launches' 56. Selecting each field by constant indices removed the frame (38 us).
- Checked: test_cu_ops part 5 (Q4_K, Q6_K and Q4_K weights of 201, 137 and 33 rows, 1 to 16
  rows: 48/48 outputs bit-identical to their own launches).
- Affected: src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h, src/cuda/cu_model.c,
  tests/test_cu_ops.c.

### 2026-12-09: CUDA K-quant integer GEMV through 16 rows (wip/w9-gemv2, row 5-187)

- What: `gemm_from` returns CU_GEMV_MAX_ROWS + 1 for Q4_K and Q6_K weights on 8-bit activations,
  as for Q8_0, Q4_0 and Q5_0, so decode steps of 8 to 16 rows run `gemv_kq8_kernel` instead of
  `cu_kq_gemm` or cuBLAS. `gemv_kq8_kernel` stages its activation rows KQ8_STAGE (8) at a time,
  loading each weight quarter once for all R rows. A part whose projections are all on the 8-bit
  integer GEMVs now keeps a 1-row step's kernels to 16 rows (`cu_model_same_kernel_rows`), so a
  K-quant decode step may draft to 16 rows with each row's bits kept; a part with an F16 or
  BF16 classifier on cuBLAS still stops at 7.
- Why: at 8 rows a T4 ran a 7B Q4_K_M step in 37 ms on the integer GEMV against 78 on
  `cu_kq_gemm` + cuBLAS. The R = 16 kernel staged all 16 rows (33 KB of shared memory a block),
  which left a T4's 64 KB per SM one block; staging 8 rows at a time (17 KB) took 12-17% off its
  12- and 16-row steps on a T4 and changed nothing on an L4 (100 KB per SM; registers already
  hold it to 2 blocks). Staging 4 at a time lost 6-18%. WR 1 and 4 lost to WR 2 at R 8 and 16.
  The crossover is past 16 rows on both devices, so no per-device table: L4 (6 rounds, A/A
  within 0.3%) 8 rows -28..-41%, 12 rows -4.5..-36%, 16 rows -1.8..-32%, 1, 4 and 24 rows and a
  64-row chunk within 0.2%; T4 (6 rounds, A/A within 0.8%) 8 rows -34..-61%, 12 rows -7..-39%,
  16 rows -2.6..-34%, 1, 4 and 24 rows and the chunk within 1.2%.
- Checked: test_cu_model part 9c (layers without the classifier, 16 slots): same_kernel_rows(1)
  is 16 and 16-row steps give each hidden row the bits of 1-row steps, on SmolLM2-1.7B Q4_K_M,
  Q3_K_M and SmolLM2-135M Q8_0 (T4).
- Open: at 20 rows the integer GEMV's two passes still beat `cu_kq_gemm` on a T4 (7B Q4_K_M
  89.8 against 99.8 ms, one round); moving past CU_GEMV_MAX_ROWS is a row of its own.
- Affected: src/cuda/cu_kernels.cu, src/cuda/cu_model.c, tests/test_cu_model.c (part 9c).
### 2026-12-09: a demote the cache overruns is finished at eviction (wip/w9-demote, row 3-87)

- What: the block cache's eviction callback (kv_pool_on_evict, called before the block is reused,
  with the chain still intact) now finishes the demote under way when the evicted block is in its
  chain and the rest takes at most DEMOTE_PIECE_MAX_S (demote_rescue), so the chain is written
  instead of lost. demote_step's copy moved into demote_copy, which both call.
- Why: probes on master 9d3a6802 (c7i, SmolLM2-1.7B, returning conversations): every copy lost
  at c4 (5 a run) and 6 of 7 at c16 were taken by one admission loading a conversation back from
  disk (slot_load_disk, 22-33 blocks), 1-3 boundaries after the copy began. The row's idea
  (reserve an admitting step's blocks before demote_step looks) does not reach those: admit()
  already runs before demote_step, and the killing admission comes later. c7i, 6 rotated rounds
  after an A/A: ret c4 copies 8.5 -> 13.5, lost 5 -> 1, later-turn TTFT p50 777 -> 681 ms (5/6),
  p99 1286 -> 1051 (5/6); ret c16 lost 8 -> 1.5, p99 2088 -> 1913; cost c4 longest gap 337 ->
  310 ms (5/6). Dropping 3-76's whole-copy rule with the rescue in place measured no better
  (cost c4 gap p99 +4.5 ms in 6/6), so it stays. Row 3-85's gate on top lost the gap gain (337 ->
  335) and kept more losses at c16 (6 a run): not shipped.
- Affected: src/engine/batch_core.c, tests/test_batch_core_demote.c, CHANGELOG.md (3-62's entry),
  docs/WEBUI_GUIDE.md.

### 2026-12-09: CUDA Q4_K and Q6_K GEMV on 8-bit activations (wip/w9-cuda-gemv, row 5-184)

- What: cu_kernels.cu gains `cu_quant_q8k` (activations to 8-bit blocks of 256, the codes and
  scales of the CPU's `tn_quantize_q8k`) and `gemv_kq8_kernel` (`cu_gemv_kq8`): a warp's lane takes
  a quarter (64 elements) of a super-block, multiplies its codes by the 8-bit activations with
  dp4a per sub-block (Q4_K 32, Q6_K 16), applies the integer scales and the min term in integers,
  and adds `d * isum - dmin * imin` times the activation scale to its partial; the partials meet in
  `q8_reduce_write`, now shared with `gemv_q8_kernel`. `mm_by_rows` takes it for Q4_K and Q6_K
  weights below `gemm_from` when `q8_act` is set; `xq_k` records which form `m->xq` holds, so a
  layer that mixes Q8_0 and K-quant weights requantizes when the form changes.
- Why: on a T4 (ECC on, a 278 GB/s streaming-read ceiling measured with a probe),
  `gemv_kernel<1,1>` ran Q4_K at 97-99 GB/s of weight on SmolLM2-1.7B shapes and Q6_K at 173-196,
  read 1.57x its Q4_K weight bytes from DRAM, and issued about ten instructions per weight byte
  converting codes to floats. Wider weight-row tiles (WR 2, 4), 4 or 16 warps a block, int-to-float
  conversions by byte permutes, and 2 to 8 tiles a pass each gained nothing or lost (8 tiles: 2.7x
  slower). The integer form reaches 240 GB/s on the 7B's ffn_gate (159 us against 250) and 198
  GB/s on the 1.7B's (48 us against 97). Its logits are closer to the CPU's (40 x 512 wikitext-2,
  SmolLM2-1.7B pure files, paired bootstrap over chunks): Q4_K mean KL 2.81e-2 to 1.27e-2 (95%
  [-2.06e-2, -1.08e-2]), Q6_K 1.71e-2 to 1.17e-2 ([-6.4e-3, -4.3e-3]).
- Open: K-quant steps of 8 to 16 rows still take `cu_kq_gemm`; the integer GEMV runs a 7B Q4_K_M
  8-row step in 37 ms against its 78 (`DAVROS_CU_GEMM_ROWS=17`), so its range could grow as
  Q8_0's did, after a separate A/B.
- Affected: src/cuda/cu_kernels.cu, src/cuda/cu_model.c, include/cuda/cu_kernels.h,
  tests/test_cu_ops.c (part 5).
### 2026-12-09: the load-or-compute line leaves out the first prompt step (wip/w9-small, row 3-86)

- What: `prompt_cost_note` (batch_core.c) puts a prompt step on the steps' line
  (`prompt_cost`) only once a step has been noted since the start or since
  `batch_core_kvio_set_rates` (`prompt_k` > 0). The first step still becomes the newest point,
  from which `batch_core_kvio_pays` bounds a recompute while no slope is read.
- Why: the first prompt step runs cold. On a T4 (CUDA, SmolLM2-1.7B Q8_0, 744 tokens) a
  restarted server's first 512-row step took 83-86 ms against 77-79 warm. With that step as the
  far end of the slope against the next 231-row step, the line read 0.128 ms a row against a
  warm 0.101 ms, and priced the 744-token recompute at 0.131-0.136 s against about 0.128. On
  floki's RTX 3070 Ti the same line read 0.176 s against a 0.163 s load, so it loaded in 189 ms
  where computing took about 157 (w9-kv). With the cold step left out, one new prompt gives
  bounds (0.097-0.168 s on the T4) and the probe rule decides; two new prompts give a warm slope.
- Rejected: a fit over all held points (least squares) still leans on the cold point while the
  ring holds it; treating the first point's intercept as unknown is what the bounds already do
  with the newest point, so leaving the cold step off reuses them.
- Measured: floki (RTX 3070 Ti, CUDA), the break-even case, 6 rounds interleaved against master
  under benchlock: a restarted server answers a new 746-token prompt, then a held one (loads,
  measuring the rates), then the held 744-token A. Master's line priced A's recompute at
  0.156-0.164 s against loads of 0.158-0.192 s, so A sat on the edge; in round 3 the line (0.163 s)
  was over the load (0.158 s) and master loaded A in 197 ms. The branch's bounds (0.118-0.193 s)
  computed A in all 6 rounds, 163-168 ms; a server with no store computed A warm in 162-171 ms.
  Master's other 5 rounds computed (166-171 ms). The cold first 512-row step: 98-104 ms. T4 (load
  0.29-0.31 s, far from the recompute): both compute, TTFT 157-163 ms against master's 159-163.
- Tests: test_engine's kvio_fit_steps feeds a cold 64-row step, then 40 and 16: master's code
  fits a slope through the cold step and loads (the check fails), the branch computes.
- Affected: src/engine/batch_core.c, include/engine/batch_core.h, tests/test_engine.c.

### 2026-12-08: test_cu_nccl finds its fakes from argv[0] (wip/w9-small, row 4-37)

- What: test_cu_nccl's `self_dir` takes the binary's directory from argv[0] instead of
  /proc/self/exe; a bare name keeps make's build/tests.
- Why: FreeBSD has no /proc/self/exe, so the CMake build on nuc looked in build/tests for fakes
  CMake writes to the build root (its one ctest failure, 162/163). make's loop and ctest both run
  the test by a path, so argv[0] holds the directory on every platform without a sysctl
  (FreeBSD), getexecname (illumos) or /proc lookup per system.
- Checked: nuc (FreeBSD 15.1, clang) CMake Release from an empty directory: 0 warnings, ctest
  163/163, golden Paris; master's test file planted in the same tree: test_cu_nccl fails, restored:
  passes.
- Affected: tests/test_cu_nccl.c.

### 2026-12-08: the MoE expert summary on stderr (wip/w9-small, row 5-176)

- What: `moe_expert_tracking_print` (moe_ffn.c) writes the expert utilisation summary to
  stderr, beside the `[gen]` rate, instead of stdout.
- Why: `gen_session_end` prints the summary on the engine thread, while the CLI thread prints
  the text from ENGINE_PIECES messages; the last message can still be in flight, so on
  DeepSeek-V3.1 the summary came before the last text piece on 2 of 3 prompts (w9-big). Keeping
  the text first would need the engine to wait until the CLI had printed the last piece (a
  handshake per job for a diagnostic). On stderr, stdout carries only the text in any order of
  the threads, as for the `[gen]` line; the server's stdout also loses a summary per request.
- Tests: e2e_expert_stream checks that the summary is on stderr and not on stdout (arnold,
  TinyMixtral, gcc: 22/22; master's moe_ffn.c planted: the check fails, restored: passes).
- Affected: src/transformer/moe_ffn.c, include/transformer/moe_ffn.h, tests/e2e_expert_stream.sh.
### 2026-12-08: CUDA rows by role, prompt rows on a fixed cuBLASLt algorithm (wip/w9-cuda, row 5-147)

- What: cu_model.c's `stage_meta` orders a step's rows on the device in three classes, each in
  step order: decode rows (want logits; `n_gr`), the last rows of prompt chunks (want logits,
  right after a row of the slot's previous position that wants none; `row_class`), then prompt
  rows (`n_dec` counts the first two). `mm()` runs decode rows by their own count (`mm_by_rows`:
  the GEMV, `cu_kq_gemm` or cuBLAS, the old table) and the rest on cuBLAS wherever the part's
  steps take cuBLAS for that weight at all (`gemm_from <= max_rows`), else the GEMV with the
  others. Each weight shape that can GEMM gets one cuBLASLt plan (`lt_plans`, `lt_pick`: the
  heuristic's first algorithm at 128 rows that `cublasLtMatmulAlgoCheck` accepts at 1 and
  max_rows, alignments from the row strides); `gemm_rows` calls it at any row offset. The head
  runs its wanted rows by their count, as before. The graph key takes `n_gr` and `n_dec`;
  `plan_attn_rows` takes the wanted count (they lead); a part without the head gathers its
  hidden rows back to step order (`cu_gather_rows` by `idx`). A step whose chunk-last row comes
  before a decode row in step order runs all its wanted rows as decode rows (`merge`), since
  the head's logits must stay in step order; batch_core plans decode rows first, so it does not
  happen there.
- batch_core.c `plan`: on device parts (`n_parts > 0`) a prompt chunk that would leave the
  prompt's last row alone for the next step stops one row short, so the last chunk has 2 rows: a
  lone last row would be a decode row (the GEMV) and get other bits than in a chunk (the GEMM).
  The prompt takes as many steps either way. A CPU-only core (`n_parts` 0) keeps its cut: the
  CPU's batched pass gives a row the same bits at any row count.
- Rejected (a): the chunk's last row as a decode row cost every prompt step one 1-row GEMV pass
  (T4, 1.7B: 64-row prompt +36% Q8_0 / +44% Q4_K_M, 512-row +8.3% / +10.6%). (c) a DvStep flag
  for a prompt's last row needs an ABI bump that (b) avoids.
- Why: `mm()` picked a weight's kernel by the step's whole row count, so a prompt chunk in a
  step moved decode rows off the GEMV, and `cublasGemmEx` picks an algorithm per m, and a row's
  bits change with m (T4 probe: row 0 differs between m=1 and every m>=2). A fixed algorithm
  gives every row the same bits at every m 1..512 and every offset (probe4, 27-37 per shape).
- Pick rows: over m 1..512 and ten shapes on a T4 (probe5), the summed time against GemmEx's own
  pick was 1.19x at a 64 pick, 1.089x at 128, 1.14x at 256 and 1.16x at 512.
- Cost (T4, 1.7B, 6 rounds vs master and an A/A): 64-row prompt step +4.2% (22.8 vs 21.9 ms,
  Q8_0 and Q4_K_M), 512-row +1.0-1.6%, decode at 1-32 rows within A/A. nsys: +0.73 of +0.82 ms
  in the GEMMs (GemmEx 64-row tiles, the plan's 128-row ones). Pick 64: p64 = master, p512 +18%;
  pick 256: +9% both. probe4: no bit-identical group is faster over 64-512 rows than one
  algorithm, so a choice by m within a group would not recover it. Shipped at 128 (lead).
- Not changed: MoE layers (router and experts still by n; a proposed row). HIP is not batch
  invariant yet: hipblasGemmEx for prompt rows (no hipBLASLt in the container; a proposed row).
- Tests: test_cu_model part 9b (`mixed_invariance`): fails on master (decode 3/6, prompt chunks
  0/2); planting mm() by count fails both, GemmEx for the prompt rows fails the chunk check;
  a 40-row prompt cut 38 + 2 alone and behind decode rows, bit-identical. test_engine
  `last_row_test`: fails with the batch_core cut planted out (a 37-token prompt in 36-row steps
  ran 36 + 1).
- Affected: src/cuda/cu_model.c, include/cuda/cu_compat.h, src/engine/batch_core.c, Makefile
  and CMakeLists.txt (cublasLt), tests/test_cu_model.c, tests/test_engine.c.

### 2026-12-08: CMake builds on FreeBSD (wip/w9-tests, row 4-36)

- What: CMakeLists.txt links librt on FreeBSD (`DAVROS_LIBRT`, on the imported libxtc targets'
  interface and on dst_engine), as the Makefile does, and runs libxtc's `libxtc.a` and `install`
  steps with gmake on the BSDs (`DAVROS_XTC_MAKE`; make elsewhere).
- Why: on nuc (FreeBSD 15.1, clang) master's CMake build failed twice. `cmake --build -j8` failed
  at xtc_build because the ExternalProject's `make` (BSD make) rejects the jobserver option gmake
  passes down ("argument 'observer-auth=fifo:...' to option '-j' must be a positive number"). With
  libxtc built first, davros failed to link: timer_create, timer_settime and timer_delete (libxtc
  preempt.c) live in librt there.
- Checked: nuc, one `cmake --build -j8` from an empty build directory: 0 warnings, ctest 162/163,
  golden Paris. The one failure, test_cu_nccl, looks for its fakes through /proc/self/exe, which
  FreeBSD lacks (proposed row); with the fakes in build/tests it passes 11/11. Master's
  CMakeLists.txt on the same tree: the jobserver error, then 3 undefined timer_ symbols. Linux:
  the c7i CMake configure is unchanged (make libxtc.a, no librt).
- Affected: CMakeLists.txt.

### 2026-12-08: the reasoning budget holds before a required tool call (wip/w9-tests, row 3-89)

- What: `reasoning_budget_prepare` sets the budget up under a grammar too (still not under
  json_mode's FSM). Under a grammar, once the budget is spent, `budget_forced_grammar_token` takes
  the next `</think>` token in place of the sample and feeds its text to the grammar
  (`gbnf_state_accept`), as llama.cpp replays its forced end tag into the grammar
  (common/sampling.cpp, 882eca0e00). `reasoning_budget_step` leaves a grammar's own sample in
  place and still tracks the block.
- Why: `reasoning_budget_tokens` did nothing under a grammar. On Qwen3-0.6B with thinking on,
  tool_choice required with a 16-token budget thought 115 tokens (437 characters), the same as
  with no budget; tool_choice auto with the same budget stopped at 39 tokens (65 characters). A
  forced token after the grammar's sample would leave the grammar holding the sampled token, so
  the forced one goes in first. A grammar that refuses the tag (a json_schema grammar has no
  think rule) keeps sampling, so the budget stays off there.
- Checked: e2e_tools.py's new check, "reasoning budget 16 with tool_choice required": Qwen3-0.6B
  `reasoning` 7/0 (master's gen_session.c fails it, 423 against 423 characters); tools 18/0 on
  Qwen3-0.6B and Llama-3.2-1B; required with budget 16 now 39 tokens, 65 characters, one call.
- Affected: src/transformer/gen_session.c, tests/e2e_tools.py, docs/WEBUI_GUIDE.md.

### 2026-12-08: CMake compiles C as c99, not gnu99 (wip/w9-tests, row 4-33)

- What: CMakeLists.txt sets `CMAKE_C_EXTENSIONS OFF`, so CMake passes `-std=c99` as the Makefile
  does. DAVROS_NO_FMA_CONTRACT_SRCS stays, for clang (it contracts within one expression in C99
  mode too) and for kquant.c's llama.cpp rounding.
- Why: gcc's GNU modes default to `-ffp-contract=fast`. On a c7i (AVX-512) master's CMake gcc
  Release build failed test_i4_batch_matches_single and test_one_row_f16_matches_batch (18/20):
  parallel_matmul.c and matmul_f16.c were not in the list (review w8-batch2-8 F5). Turning
  extensions off fixes every file at once; adding the two files fixes only those two, and the
  next new batch-invariant kernel would have to remember to join the list as well. davros
  already defines `_GNU_SOURCE` on POSIX in CMake, so the libc headers keep their declarations.
- Checked: c7i CMake Release, test_batched_matmul built at -O3 -march=native: gcc 20/20, clang
  20/20, davros 0 warnings each; CMake gcc Debug, every target, 0 warnings, ctest 163/163. nuc
  (FreeBSD, clang) test_batched_matmul 20/20; its davros link fails without `-lrt`
  (timer_create), on master's gnu99 CMakeLists.txt as well: proposed row.
- Affected: CMakeLists.txt, Makefile (comment).

### 2026-12-08: e2e_server_io sizes its long prefill from a measured rate (wip/w9-tests, row 1-15)

- What: the "long prefill under --step-timeout 3" case first sends a 1024-id echo request, reads
  its prompt_ms, and sizes the real prompt for twice the limit at that rate (1024 to 8000 ids,
  the 8192-position context's cap). The probe starts at another id, so the prompt shares no
  cached prefix with it.
- Why: a fixed 4096 ids prefilled in 2.95 s on a c7i.8xlarge, under the 3 s limit, so the case
  failed there and checked nothing. The rate falls as the context grows, so sizing by the
  short probe's rate only overshoots.
- Checked: c7i.4xlarge 52/0 three times (1024 ids in 449-467 ms, then 8000 ids in 10.2-10.7 s);
  meh, an AVX-only Xeon, 52/0 twice (1024 ids in 6.1-7.3 s, then 1024 ids in 6.8-7.1 s; the old
  4096 ids took about 60 s there).
- Affected: tests/e2e_server_io.sh.

### 2026-12-08: e2e_models' draft charge check loads its reference under a budget it fits (wip/w9-tests, row 1-16)

- What: e2e_models.sh section 1c' starts its server with `--models-memory-mb 100000000`, and the
  draft-charge failure names the reference load's status and body.
- Why: the check failed on a c7i.4xlarge (SmolLM2-135M + SmolLM2-1.7B Q8_0) because the "alone"
  reference load answered 409. The default budget is the free RAM at start (30484 MiB there).
  The served model with itself as draft is charged 29410633664 bytes, which leaves no room for a
  14705316832-byte second copy (4 slots of 8192 F32 positions, 14.0 GB of KV each). The charge is
  right: with a large budget the load answers 200 and 29410633664 = 2 x 14705316832. The check
  passed on arnold (62 GB). The KV is reserved, not touched: loading the second copy raised the
  host's used RAM by 2.1 GB (`free`), against its 14.7 GB charge.
- Checked: e2e_models 32/0 on the c7i. Without the flag the same check fails with the load's
  409 "not enough room in the model memory budget (30056 MiB) for alone".
- Affected: tests/e2e_models.sh.

### 2026-12-08: e2e_tools forces calls without thinking; e2e_dialects and e2e_tools take a tool-calling model (wip/w9-tests, row 1-17)

- What: e2e_tools.py's `required` and named `get_time` checks send `enable_thinking: false`, as the
  tool checks around them already do. The matrix should run e2e_dialects and e2e_tools on
  Qwen3-0.6B Q8_0 and Llama-3.2-1B-Instruct Q8_0, not on SmolLM2-135M (matrix.sh lines sent to the
  lead).
- Why: on master 53186a79 (c7i.4xlarge) with SmolLM2-135M, e2e_dialects passed 12/4 and e2e_tools
  12/1. The 135M model does not follow these prompts: it hits max_output_tokens (so the stream
  ends `response.incomplete`), writes three calls into 200 tokens, answers `auto` in text, and
  returns an empty follow-up. On Qwen3-0.6B e2e_dialects passed 16/0 and e2e_tools 17/1: with
  thinking on, `required` spent all 200 tokens in `<think>` before the forced call. Llama-3.2-1B
  passed 16/0 and 18/0. llama.cpp (882eca0e00) and vLLM (4b4f92cb99) do the same by default: the
  forced-call grammar starts after the reasoning block, and only a reasoning budget bounds it
  (llama.cpp `--reasoning-budget`, vLLM `thinking_token_budget`), so davros's behaviour stays. One
  difference is row 3-89: llama.cpp applies its budget under the forced-call grammar, while davros
  drops `reasoning_budget_tokens` whenever a grammar is set (gen_session.c
  `reasoning_budget_prepare`).
- Checked: Qwen3-0.6B e2e_tools 18/0 and e2e_dialects 16/0; Llama-3.2-1B 18/0 and 16/0 (c7i).
- Affected: tests/e2e_tools.py.

### 2026-12-08: a write that lands after its server died settles the directory (wip/w9-xtc2, row 3-81)

- What: when the writer's 'D' finds its server dead (`XTC_E_INVAL`), it casts the server now
  registered a one-byte 'S'; the server's `on_cast` answers with `kv_disk_settle(d, 1, now)`: a
  rescan and an eviction to the budget (put_finish's loop, now `evict_to_budget`). Every `on_init`
  settles once on `kv_disk_open`'s own scan (`kv_disk_settle(d, 0, now)`: no second scan), so a
  write that landed before the next server registered, or a directory over a lowered
  `--kv-disk-mb`, is evicted to the budget at startup, oldest and least hit first, never below it.
- Why: such a write's 'D' went to the dead pid, and no put_finish rescanned: the directory stayed
  over the budget, holding a file the index lacked, until the next write (the store DST's strict
  seeds 0xca4d61d2d20e732a and 0x6311d7c3c19ada6b). Not chosen: re-addressing the 'D' (the new
  server never issued its seq) or a settle in the writer (it holds no index, 3-68).
- Two processes on one directory: the settle removes only the index's checkpoints, never a temp
  file (another store's write in flight counts as temp bytes), the same victims put_finish's loop
  already takes; no new hazard.
- The store DST checks S5 and S6 in every run (the orphaned-write skip and `DST_KV_STRICT` are
  gone); its summary still counts the runs where a server died with writes pending.
- Affected: src/kv_cache/kvstore.c, kv_disk.c, include/kv_cache/kv_disk.h, tests/test_kv_disk.c
  (`late_landing_driver`, `test_settle_over_budget`), tests/dst/kvstore.c.
### 2026-12-08: mv_rows_q8 by device, the T4 48 and the RTX 3070 Ti Laptop 56 (wip/w9-place, row 5-167)

- What: VkDevTune gains mv_rows_q8 (0: MVQ_ROWS_CM, 64), applied only with cooperative matrices;
  DAVROS_VK_MV_Q8_ROWS still wins. Tesla T4 (0x10DE:0x1EB8) 48, RTX 3070 Ti Laptop (0x10DE:0x24A0) 56,
  every other device 64.
- Why: review w8-vk8-7 lesson 5 (a 64-row prompt step on a T4 ran 33% faster on the GEMM). The row
  proposed separate prompt and decode bounds, but mm_kernel picks the kernel by the step's row count
  alone, so the measured question (lead, 2026-12-08) was whether the row count predicts the faster
  kernel: on the T4 every step kind (decode rows, one slot's prompt rows, the two mixed) crosses within
  4% of the others, so yes; on the RTX decode and mixed steps cross at 32-40 rows and prompt rows at
  48-56. One bound per device, where no kind or weight type loses past it (T4 48: Q8_0 ties there;
  RTX 56: prompt rows tie at 48). Two bounds by step kind are a proposed row.
- A/B (A = master f7e1cb6b, A/A x2, 6 ABBA, SmolLM2-1.7B, GPU ms): T4 64-row chunk B/A 0.585-0.784,
  RTX 0.725-0.776, for Q8_0, the Q5_K copy, Q4_K_M and Q6_K; decode c1/c4/c16/c32 inside the A/A
  spread on both. Drafting (--spec auto, code prompts, --parallel 32, T4) ties at c1-c32.
- Caveat: a step past the bound runs another kernel, so it gives its rows other last bits and caps
  how far a decode step drafts with bits kept (vk_model_same_kernel_rows): 8 (RTX) and 16 (T4) fewer
  draft rows, binding only from 8 decode rows, where the 8-deep policy already exceeded master's room.
- Tests: dev_tune_table asserts the T4 48, the RTX 56, and unlisted devices 0.
- Affected: src/gpu/vk_model.c, include/gpu/vk_model.h, tests/test_vk_model.c, CHANGELOG.

### 2026-12-08: the Vulkan prompt-shape probe finds a type in any projection (wip/w9-place, row 5-166)

- What: kq_shape_probe times a K-quant type on the part's first projection of it in q, k, v, o,
  gate, down, up order (dense layers; q, k, v, o in a MoE layer), where it looked at q and gate
  only. vk_model_kq_probed() says which projection it timed.
- Why: review w8-vk8-7 F4. llama.cpp's Q4_K_S and Q4_K_M keep Q5_K or Q6_K only in attn_v and
  ffn_down, so a native Q5_K part of those files kept KQCM_SHAPE[0] untimed (the T4 prefers
  4,2,2,2,2 there: 0.27 ms against 0.35 for SmolLM2's Q5_K_M). Speed only: every shape gives the
  same bits.
- Tests: test_vk_model's part_kq_probe (a 512-row part, native Q5_K forced) asserts the probe
  timed first_proj()'s projection for Q4_K and, where native, Q5_K; skipped without int8
  cooperative matrices. The old search planted back fails on the T4 with SmolLM2-1.7B Q4_K_S
  ("Q5_K on -1 (want 2)", 566/567).
- Affected: src/gpu/vk_model.c, include/gpu/vk_model.h, tests/test_vk_model.c, CHANGELOG.

### 2026-12-08: each Vulkan part says which form holds its Q5_K weights (wip/w9-place, row 5-165)

- What: vk_model_create_split counts a part's Q5_K projections (the routed experts excluded) and
  prints "[GPU] <device>, layers a-b: N Q5_K projections as a Q8_0 copy | in their own format
  (native Q5_K)"; vk_model_q5k_form() returns the count and the form.
- Why: review w8-vk8-7 F3. Nothing showed or tested which form a device took: with the PCI IDs
  read wrong, a T4 meant to keep Q5_K native would pass every test on the copy.
- Tests: test_vk_model's q5k_form_run asserts every forced-form part reports the form its
  context answered; the main part's form must equal the one the reference follows (ref_q5k).
  The form inverted (plant) fails both on the T4.
- Affected: src/gpu/vk_model.c, include/gpu/vk_model.h, tests/test_vk_model.c, CHANGELOG.

### 2026-12-08: the disk store scans its directory in name order (wip/w9-xtc, rows 2-33, 2-34)

- What: kv_disk.c's `refresh` collects the directory's names (`dir_names`), sorts them, and reads
  each file's header in that order; the index is then in name order too.
- Why: the scan read files and built the index in readdir order. On FreeBSD's ZFS that order
  changes from one listing of a directory to the next, so the store DST did not replay on nuc
  (seed 0xda75c0: 12 fingerprints in 13 runs): the sim's seeded I/O faults, drawn per read, hit a
  different file, and an eviction tie picked a different victim. Outside the sim the second part
  holds: which of several equally old, unused checkpoints was evicted followed the listing order.
- Affected: src/kv_cache/kv_disk.c, tests/test_kv_disk.c (`test_index_order`).

### 2026-12-08: the CPU 8-bit KV cache keeps a scale per 32 values (wip/w9-cpuk, row 5-150)

- What: kvq_row_layout gives an i8 row a scale per TN_KV_I8_GROUP (32) values where head_dim is a
  multiple (one per row otherwise); kvq_store quantises each block on its own; kvq_dot_row and
  kvq_axpy_row call tn_kvq8g_dot / tn_kvq8g_axpy, block kernels (AVX-512, AVX2, NEON, scalar
  reference kvq8g_*_scalar) that sum a block's products in its own vector and fold its scale in
  with one FMA.
- Why: one scale a row let one outlier coarsen the whole row. Qwen2.5-0.5B Q8_0, 40 x 512
  wikitext, KL against F32 KV: 0.0440 per row, 0.0312 per 32 (paired, chunk CI [-0.0188,
  -0.0073]), close to the GPU's per-32 cache (0.0319).
- Trade against the kernels on the per-row layout (K): c7i AVX-512, 8 threads, decode at 16k
  -4.3% (every round below), equal at 4k, prompt 609 vs 568 at 4k; wixa NEON decode equal,
  prompt -1.5%. KV bytes +5.9% at head_dim 64, +9.1% at 128: an i8 context holds that much less
  in the same RAM.
- Also: device_note_kv_types names an --isolate-engine CPU part ("cpu-isolated") from
  kv_strategy_kv_type() like the in-process CPU part. It guessed i8 from the GPU's byte ratio
  (34 B per 32), which master's per-row rows matched only by chance at head_dim 64 (68/64);
  per-32 rows (72/64) named None (e2e_isolate_engine's /v1/config kv check).
- Unchanged: kvstore refuses a non-F32 host cache, and 3-66's format-4 kv_type is the GPU
  parts' DvKvType, so no disk format changes. The sizer prices the rows from kvq_row_layout
  (head_dim 64: 68 -> 72 bytes, 128: 132 -> 144).
- Tests: test_kv_quant test_i8_scale_per_32, test_i8_block_kernels; test_kv_cache's i8 price.

### 2026-12-08: SIMD kernels for the CPU 8-bit KV cache (wip/w9-cpuk, row 5-150)

- What: tn_kvq8_dot / tn_kvq8_axpy (math/kvq4_kernels.h), picked at tn_simd_init: AVX-512
  (kvq8_avx512.c), AVX2 (kvq8_avx2.c), NEON (kvq8_neon.c), kvq_dot / kvq_axpy otherwise.
  kvq_dot_row and kvq_axpy_row use them; the row layout is unchanged.
- Why: kvq_dot was compiler-vectorised C. c7i.4xlarge, Qwen2.5-0.5B Q8_0, i8 KV, 8 threads, pp
  4096 + tg 64, 6 rounds: decode 77.15 -> 94.5 tok/s, prompt 337.8 -> 567.8.
- Unchanged: the codes and scales stored; the dot's sum order changes (the logits' bits, not the
  next token in the bench).
- Tests: test_kv_quant test_i8_simd_kernels (each tier against kvq_dot / kvq_axpy, widths with a
  tail).

### 2026-12-08: the disk store's server and writer under deterministic simulation (wip/w9-xtc, row 2-33)

- What: tests/dst/kvstore.c runs the real kvstore.c server and writer (TRANSIENT app children)
  over the real kv_disk.c under the sim libxtc, with seeded clients (whole, pieced, aborted and
  shutdown puts; lookups), a slow disk, I/O faults, torn/corrupt I/O and on-disk payload flips,
  writer kills, server kills and forged 'D's. Invariants S1-S6 (no write counted twice,
  reservations released, loads only whole checkpoints of their tokens, a dead writer's writes
  dropped and counted, the budget at quiescence and while writes are pending, the index matches
  the directory) and a sampled replay. Planted bugs 16-21 in kvstore.c and kv_disk.c join
  `make check-dst-bugs`; `make check-dst` runs kvstore_bug0. `KvDiskStats.replaced` (the bytes of
  entries a pending write replaces) serves S5.
- Out of the gate, named and counted: a server death with a 'P' or 'D' queued (the server dies
  only from its own lookup handler, mailboxes empty; libxtc report 42, row 3-83); S5/S6 after a
  server died with a write pending (row 3-81; `DST_KV_STRICT=1` checks them); libxtc's buggify
  (report 41; `DST_KV_BUGGIFY=1`).
- Affected: tests/dst/kvstore.c (new), Makefile, src/kv_cache/kvstore.c, kv_disk.c,
  include/kv_cache/kv_disk.h.

### 2026-12-07: a killed writer frees a dead server's write (wip/w9-xtc, row 3-82)

- What: kvstore.c's `write_one` frees a write whose server has died (its `'D'` cast fails
  with `XTC_E_INVAL`) before `xtc_mask_leave`, not after.
- Why: a kill that reached the writer during that write is latched by the mask and acted on at
  the leave, which unwinds the writer; the free after it never ran, and the write's
  `KvPending` and checkpoint leaked (9600 bytes for a 64-position test checkpoint). It needs a
  server death and a writer kill in the same write; the store DST found it.
- Affected: src/kv_cache/kvstore.c, tests/test_kv_disk.c (`restart_pending_kill_driver`).

### 2026-12-07: a server restart frees the deferred asks (wip/w9-xtc, row 3-84)

- What: kvstore.c's `on_init` replies 0 to each of a dead predecessor's saved asks (the
  `KV_DISK_SHUTDOWN` put's `'C'` call, deferred behind pending writes) and frees it, instead of
  dropping the list. It reads no ask's tokens: they belonged to a caller whose call has ended.
- Why: each saved ask leaked its `KvAsk` and libxtc's saved call (88 bytes) per server restart
  with a shutdown put waiting (the store DST under LeakSanitizer). The caller is not affected:
  its call ended with the server's DOWN, and libxtc drops the late reply at its next call
  (xtc_svr(3)).
- Affected: src/kv_cache/kvstore.c, tests/test_kv_disk.c (`restart_ask_driver`).

### 2026-12-07: the disk store's in-flight count survives a server restart (wip/w9-xtc, row 3-78)

- What: kvstore.c's server keeps `held_bytes`, the bytes of the puts ('P' casts) this incarnation
  has taken and not yet released (`put_cast` adds, `server_release` subtracts, along with
  `inflight`). `on_init` gives back the dead predecessor's `held_bytes` (one `fetch_sub`) instead
  of zeroing `inflight`.
- Why: the zeroing forgot every live reservation too: a put between `kvstore_put_begin` and
  `kvstore_put_end` (the 3-62 demote holds one across steps), and a put begun before the server's
  first init (the store DST, seed 0x11a25cd6ee6b0fe2). Their later release left `inflight`
  negative for good, so the 1 GiB in-flight cap stopped binding (`cap_take` admits anything at
  or below 0) and the demote's idle-disk gate saw an idle disk while puts waited. Not the row's
  "restore a counter of bytes begun": `on_init` would store a value other threads change at once
  (a lost update).
- Gap: puts still queued in a dead server's mailbox are released by no one (libxtc frees them
  unread and tells no one, libxtc report 42): their bytes stay in `inflight` and their
  checkpoints leak. That errs closed (the cap binds early).
- Affected: src/kv_cache/kvstore.c, include/kv_cache/kvstore.h, tests/test_kv_disk.c
  (`restart_open_put_driver`, `restart_pending_driver`).

### 2026-12-07: the disk store reads one clock, virtual under the simulation (wip/w9-xtc, row 2-33)

- What: `kv_disk_now_ns()` (kv_disk.h) is the store's clock: `xtc_clock_real()` outside a
  simulation, `xtc_clock_mono()` with no offset under libxtc's virtual clock
  (`xtc_sim_clock_active()`). kv_disk.c's temp-file age and racy-mtime check and kvstore.c's
  `now_s()` read it instead of `xtc_clock_real()`.
- Why: the DST of the store and its writer (row 2-33) runs kvstore.c and kv_disk.c under the sim,
  whose determinism guard aborts on a wall-clock read. Not monotonic plus an epoch: that drifts
  from the file system's wall-time mtimes across a suspend or an NTP step, and under the virtual
  clock an offset sampled from real time breaks replay (xtc_sim.h, `xtc_sim_clock_active`).
  Under the sim no real mtime is ever two ticks old, so every refresh rescans.
- Affected: src/kv_cache/kv_disk.c, kvstore.c, include/kv_cache/kv_disk.h,
  tests/test_kv_disk.c (`test_temp_files` pins the wall clock).

### 2026-12-07: e2e scripts pay a first run's calibration before their timed waits (wip/w9-tools, row 1-14)

- What: tests/e2e_warm.sh, sourced by the 35 e2e scripts that wait for a server or for text: one
  untimed one-token run (models/smollm2-q8_0.gguf, else the script's MODEL) before any timed wait.
  e2e_cli_cancel's own warm-up line (row 1-10) is replaced by it.
- Why: a first run on a host, or with a fresh HOME, calibrates for 51-72 s before it loads the
  model, inside 60-240 s readiness waits. On a c7i at load 16 with a fresh HOME master's
  e2e_api_concurrency never saw its server ready (0/1, twice); with the helper 7/0 twice.
- Affected: tests/e2e_warm.sh, tests/e2e_*.sh.

### 2026-12-07: the MoE split's stream probe stops once the host is slow and streaming won (wip/w9-tools, row 5-169)

- What: vk_model.c stream_probe stops doubling the row count at a count where the host's layer
  took over 0.5 s and streaming already won there (STREAM_PROBE_STOP_S).
- Why: with the unfused host path (DAVROS_MOE_FUSED=0) the probe timed 8..512 rows, 133-147 s of
  start on arnold (512 rows alone 18 s of host time); now 3 row counts and a 6 s start, with the
  same answer (streaming from 8 rows). The fused path never meets the stop (streaming loses at
  every count on arnold's UHD 630), so its probe is unchanged.
- Affected: src/gpu/vk_model.c, tests/e2e_moe_split.sh.

### 2026-12-07: the disk store frees kept put buffers once idle (wip/w9-tools, row 3-77)

- What: the writer child waits for work with a timeout (stage_idle_ns, KVSTORE_STAGE_IDLE_S 5 s)
  and frees the kept put buffers (stage_drop) when nothing waits for the disk.
- Why: 3-62 keeps up to inflight_cap (1 GiB) of written puts' buffers for reuse; after a burst an
  idle server held them (review w8-batch2-6 F7). c7i, 4 returning-conversation clients, with the
  idle-core fix: RSS 4.11-4.14 -> 3.31 GB within 8-10 s of the last write in 4 of 4 runs, against
  4.11-4.14 GB for 30 s without.
- Affected: src/kv_cache/kvstore.c, include/kv_cache/kvstore.h, tests/test_kv_disk.c.

### 2026-12-08: an idle core finishes the demote under way (wip/w9-tools, rows 3-62, 3-77)

- What: batch_core_run's and batch_core_iterate's CPU path run demote_step once more after
  finish_done when the core holds no job and a demote is under way (copied whole, as idle).
- Why: the last jobs of a burst end after the step's boundary, and with nothing busy the engine
  calls no further one, so a demote half copied kept its put open: 232 MB of inflight and its
  buffer until the next request, the conversation not on disk. Found through 3-77's idle drop,
  which never fired in 3 of 6 c7i runs because inflight stayed above 0.
- Affected: src/engine/batch_core.c, tests/test_batch_core_demote.c.

### 2026-12-07: demotes lost mid-copy counted; a late copy made whole when quick (wip/w9-tools, row 3-76)

- What: batch_core counts a demote the allocator wins mid-copy (davros_kv_disk_demote_lost_total);
  a near chain whose pieces would end after one admitting step (dm.burst, the largest step's
  allocations of late) plus decode growth is copied whole at once when that takes at most 50 ms
  (DEMOTE_PIECE_MAX_S), else in pieces as before. KvPool counts its allocations.
- Why: probes on the 48-conversation c16 workload: 26 of 44 copies lost, each begun 16-28 blocks
  from eviction and taken by one 28-34-block admission step. c7i, 4 rotated rounds against 3-75
  on 678d5ec5: copies written at c16 20 -> 26, write drops 4 -> 1, later-turn TTFT p99 2234 ->
  1998 ms; the worst gap at c4 305 -> 318 ms. Not beginning such copies instead was worse (c16
  copies 19 -> 4, c4 later-turn TTFT p50 755 -> 870 ms), so it was dropped.
- Affected: src/engine/batch_core.c, include/engine/batch_core.h, src/kv_cache/kv_pool.c,
  include/kv_cache/kv_pool.h, src/api/http_server.c, tests/test_batch_core_demote.c.

### 2026-12-07: demotes start beside waiting checkpoints, within half of inflight_cap (wip/w9-tools, row 3-75)

- What: a demote begins while the waiting checkpoints and its own bytes fit in inflight_cap / 2
  (KVSTORE_DEMOTE_SHARE), not only onto an idle disk; refusals are counted once a chain
  (davros_kv_disk_demote_refused_total).
- Why: the idle-disk gate starved demotes under steady request checkpoints (review w8-batch2-6 F5).
  c7i, SmolLM2-1.7B, 4 rotated rounds against master 678d5ec5: a quarter changed nothing (two
  waiting prompt checkpoints fill it); a half: returning turns at 4 clients start sooner in every
  round (TTFT p50 954 -> 775, p99 2551 -> 1489 ms; A/A spread 744-989, 1494-2685), demotes at 16
  clients 13 -> 20, new-prompt TTFT within the A/A spread.
- Affected: src/engine/batch_core.c, include/engine/batch_core.h, include/kv_cache/kvstore.h,
  src/api/http_server.c, tests/test_batch_core_demote.c, CHANGELOG.md, docs/WEBUI_GUIDE.md.

### 2026-12-08: a CPU served-model load waits for unloaded models' memory (wip/w9-cpuk, row 5-164)

- What: served_model_load runs served_wait_devices(ctx, NULL) before load_gguf_model: with no
  device it waits (on 3-22's models_note, at most 30 s, then 503 with a retry) until no retired
  model is left. served_models_collect frees the whole model and runs malloc_trim before it takes
  the model off models_retired, so the wait ends with the heap back. The log line "a load waited
  N ms for unloaded model X's memory" names a wait.
- Why: api8c #12. The Q8_0 16-row and Q4_K x8 repacks decide from free RAM (80% room test), and
  an unloaded copy's heap is held until the collector frees it: a reload right after an unload
  could keep GGUF rows for its life. A kernel choice should not depend on a race with a free.
- Tests: e2e_models.sh section 3b (DAVROS_TEST_RETIRE_MS=1500: the reload waits, and repacks as
  many projections as the first load).

### 2026-12-08: the KV context cap is bounded by the true room (wip/w9-cpuk, row 5-161)

- What: kv_strategy keeps a process-wide count of the file bytes the loaded models' forward
  passes read each token from a mapping (kv_strategy_add_mapped, kv_strategy_mapped). The tier
  and the --kv-ram-fraction cap are master's; the cap is then at most the true room, free RAM
  less that count (select_kv_strategy_w; kv_strategy_budget_tokens alike). The GGUF loader
  counts, per tensor, the bytes release_converted dropped (and whole-tensor F32 decodes), and at
  the end of the load publishes the used, unreleased file tensors (routed `_exps` at top-k / n,
  token tables at 0 unless the pass reads one whole as the classifier); weights_free_gguf takes
  them back. The 16-row and x8 realize tests are master's.
- Why: MemAvailable (and a cgroup's room) counts a mapping's resident pages as free. Gemma 4 31B
  Q4_K_M on a 30 GB c7i with GGUF rows: master 8886 tokens (4058 in w8, 0.0077 tok/s, 171k major
  faults); bounded 4572-4643, a 4180-token prompt decodes at 2.57 tok/s, majflt +707.
- Unchanged: on the c7i, SmolLM2-135M and 1.7B (8192), Qwen2.5-7B (32768), Qwen3-30B-A3B (40960)
  and Gemma 4 31B x8 (4148 vs 4154, start-to-start drift) keep master's context. Loads the count
  leaves out keep master's sizing: --device (deferred: the GPU layers' pages are not read per
  token), a paging mapping (--expert-stream, a model past the room), and every platform but
  Linux (KV_FREE_COUNTS_MAPPED: no other free count has been measured). The forward pass's
  bytes beyond the KV measured 42-203 MiB (Gemma, 512 to 4145 positions) and are not counted.
- Known: Gemma x8 at master's cap (about 4150) pages in some runs on master and branch alike
  (0.09 to 2.95 tok/s over three runs): MemAvailable over-states what stays resident. Not fixed
  here (a margin would cut x8 below master's choice).
- Tests: test_kv_cache test_strategy_mapped_weights (rows cut to the room, x8 at master's cap);
  test_gguf_loader_checks x8_kv_count_child (published bytes, unpublished on free).

### 2026-12-07: device disk checkpoints keep the parts' KV type (wip/w9-kv, ROADMAP 3.15, row 3-66)

- What: KvDiskModel.kv_type (KvDiskKvType, numbered as DvKvType) is the payload's element type;
  kv_disk_bytes_per_pos follows it, and the header's former pad field carries it. A typed
  payload is file format 4 (KV_DISK_ABI); an F32 one is still written as format 3
  (KV_DISK_ABI_F32), so the CPU's files are byte-for-byte what they were and an older build keeps
  reading them; a header whose format and type disagree is removed as invalid.
  kv_disk_model_kv_type folds a type other than F32 into the model key. kv_store_setup gives a
  --device parts' store the parts' common type (parts_kv_type: F16 or Q8 when every part keeps
  it, else F32), and kvio_run moves each K or V row as bytes when the part's type is the store's,
  else through F32 (a CPU part beside a GPU part). kvstore_put_state, kvstore_load and
  gen_session's kv_disk_fits refuse a typed store on the host-RunState paths.
- Why: the F32 payload doubled what an F16 device checkpoint wrote, held and loaded (Qwen2.5-7B
  115 KB a token against 57 KB), so a load lost to recomputing more often (3-56's F8 timing).
  The load-or-compute line (kvio_pays) takes measured seconds per position, which now cover the
  smaller rows: it needs no byte count of its own.
- Format: an older build sees a format 4 file as another ABI and removes it at its scan (the
  directory is a cache; the 3-15 rule). Keying the type, rather than matching F32 files from an
  F16 store and converting, keeps a CPU-built (F32) store and a device store from treating each
  other's files as corrupt; a device's F32 checkpoints from before this change (3-56, not yet
  released) are another model's to an F16 store: never loaded, evicted by the budget.
- Tests: test_kv_disk test_kv_types (sizes and keys per type, an F16 round trip as the same
  bytes, the format-4 header, an F32 store leaves the F16 file alone and still writes format 3, a
  format 4 header claiming F32 is removed; four plants, each failing alone). e2e_kv_disk section
  10 checks the written header: whole on the GPU format 4 with the parts' type (F16, and with
  --kv-type i8 the 8-bit form), split with the CPU format 3 F32.

### 2026-12-07: a store without its writer drops before evicting, warns once, counts by cause (wip/w8-kvstore-rows, ROADMAP 3.9, row 3-74)

- What: `put_cast` asks `writer_find` before `kv_disk_put_prepare`, so a put with no writer
  evicts nothing; the first such drop since a writer was last found logs a warning
  (`KvStore.no_writer_warned`). `KvStore.drops[KV_DROP_*]` splits `put_drops` by cause (cap,
  write, writer, server, busy: put_ckpt's cast refused with XTC_E_AGAIN, a full server mailbox,
  apart from a gone server), mirrored to `/metrics` `davros_kv_disk_write_drops_total{cause}`
  (metrics.c `MX_KV_DISK_WRITE_DROPS`). `kvstore_child_specs()` returns the server and writer
  specs; http_server.c, cli_app.c, test_engine, test_kv_disk and test_batch_core_demote use it.
- Why: recheck w8-api8c-5 F3: a harness that started only the server (test_engine at 3-56b's
  pick) dropped every put with no log line, `put_drops` reached only `/v1/prompt_cache`, mixed
  with cap drops and failed writes, and each dropped put had already evicted checkpoints.
- Test: test_kv_disk `no_writer_driver` (the server alone, a full two-file budget, a put:
  dropped, cause writer, both files still there, inflight 0); fails with prepare moved back
  ahead of `writer_find` (a file evicted). `busy_put_driver` (an 8-message mailbox filled during
  a 500 ms lookup, then a put: busy 1, server 0; review w8-batch2-9 F4). e2e_kv_disk 11d checks
  the 5 cause series.

### 2026-12-07: the checkpoint writer waits out a full server mailbox (wip/w8-kvstore-rows, ROADMAP 3.9, row 3-73)

- What: `write_one` retries its 'D' cast every 1 ms while it returns `XTC_E_AGAIN`, still
  masked; any other failure still ends the writer.
- Why: review w8-batch2-5 F7 (traced in code): a full server mailbox (4096 messages by default)
  made the writer exit, its DOWN turned the write just renamed into place into a drop, and each
  restart spent the app's budget (5 a minute). Reproduced in test_kv_disk before the fix: the
  writer exited with -5 (`XTC_E_AGAIN`), 1 write dropped.
- Test: test_kv_disk `full_mailbox_driver` (an 8-message server mailbox filled while the server
  sits in a 500 ms lookup and a write finishes: written 1, dropped 0, writer restarts 0); fails
  before (written 0, dropped 1, restarted 1).
- Why a retry and not `xtc_send_wait`: a raw send arrives in the server's `on_info`, not
  `on_cast`, so the 'D' would need a second handler; the server drains one message at a time
  and never waits on the writer, so room comes.

### 2026-12-07: a lookup's held counts pending writes (wip/w8-kvstore-rows, ROADMAP 3.9, row 3-72)

- What: the server's 'L' reply sets `held` from `held_now` (the index and the pending writes),
  as `worth_writing` does; `m` (what loads) still comes from the disk alone.
- Why: review w8-batch2-5 F4: the engine's `prompt_checkpoint` (and the device-part put)
  skips a put by the read's `held`; with only the index counted, a second cold request for a
  prompt being written copied its KV, took an `inflight_cap` reserve and cast it, for the
  server to free it.
- Test: test_kv_disk `pending_lookup_driver` (a fetch while A's write is pending: m 0, held 64,
  not worth a put); fails with the old reply (held 0).
- Caveat: when that pending write then fails, the second request does not write it either; the
  next request of the prompt does, as for a checkpoint evicted after the read (gen_session.c's
  shortcut in `prompt_checkpoint`).

### 2026-12-07: queued checkpoint writes make room for each other (wip/w8-kvstore-rows, ROADMAP 3.9, row 3-71)

- What: `KvDisk.pend` lists the writes `kv_disk_put_prepare` named and `kv_disk_put_finish` has
  not finished: the borrowed checkpoint, its bytes and its temp file's name (`KvDiskWrite.tmp`,
  `.tmp-` and a random 64-bit hex, opened O_EXCL in place of mkstemp). `make_room` counts the
  index, the other temp files, every pending write and the new one, less the entries that the new
  one or a pending write replaces when it lands (`replaced_soon`, each entry once), and
  `eviction_victim` skips those entries. A rescan leaves a pending write's own temp file out of
  `tmp_bytes`. When even an empty index could not hold it, make_room returns -1 having evicted
  nothing.
- Why: review w8-batch2-5 F3: since 3-68 the writer writes after the server prepares, so N puts
  queued behind one write each found room for themselves only; the directory reached 1.48x a
  two-file budget (the reviewer's P5), up to `inflight_cap` (1 GiB) over the budget in a burst.
- Test: test_kv_disk `pending_room_driver` (two files written, three queued at once into a
  three-file budget under a 300 ms write: the directory never exceeds the budget, the three are
  written, the oldest made room); fails without the pending term (peak 34304 over 26112). After
  review w8-batch2-9 (F1-F3, the reviewer's P1-P3 and P5): `temp_once_driver` (a put while the
  write before it has its temp file whole on disk: no drop, nothing evicted), `extension_once_driver`
  and `extension_kept_driver` (an extension pending: the entry it replaces counts once, is no
  victim, and loads meanwhile), `no_evict_for_drop_driver` (a put that cannot fit beside the
  pending ones is dropped and evicts nothing). The tests' slow disk sleeps at the new
  `davros.kv_disk.synced` point, after the temp file's fdatasync, where a real write spends its
  time (`davros.kvstore.write` stays for the store DST).

### 2026-12-07: the INT8 and INT4 classifier give a row the same logits alone and batched (wip/w8-batch2-365, ROADMAP 3.18, row 3-65)

- What: parallel_matmul.c's i8_block_dots / i4_block_dots hold matmul_i8_task's and
  matmul_i4_task's steps for one block (the AVX-512 16-lane, AVX2 8-lane or NEON two 4-lane
  fused chains and their horizontal add, then the scalar tail) for a tile of tokens
  (CLS_TOK_TILE: 4, 8 on NEON); i8_tile / i4_tile run one tile, and matmul_i8_tokens_task /
  i4_tokens_task run whole tiles, then the rest as one tile of its own count (a switch, so each
  count is a constant). parallel_matmul_i8_tokens / i4_tokens (KCOPY-wrapped) dispatch them. The
  one-row tasks gain a NEON branch per block (cls_u8x8_f32, cls_i4x8: exact widening) and
  otherwise stay master's code (sharing an always_inline helper with them cost the one-row head
  1.5-4%). tn_matmul_i8_batch and tn_matmul_i4_batch run the one-row kernel for one token; for
  more, i4 always calls the tokens kernel and i8 calls it below AVX-512; with AVX-512
  parallel_matmul_i8_tokens returns 0 and the widen + tn_vec_dot task runs (any form in the
  block order was 3-6% slower there). The old INT4 widen task is gone.
- Why: review w8-batch2-4 F3: with --classifier int8 or int4, 8 of 8 replies' logprobs differed
  alone against mixed. Review w8-batch2-8: on NEON the first form copied the scalar one-row
  order and was 2.2-4.9x slower batched than master's NEON tn_vec_dot (F1); a one-token call ran
  a whole tile, 1.2-1.7x slower on x86 below AVX-512 (F2); the bit tests' 16-bit activations made
  every product exact and could not see an FMA change (F3); the e2e mark keyed on the host CPU
  (F4).
- Test: test_i8/i4_batch_matches_single compare bits wherever the tokens kernel runs (INT8 within
  a tolerance with AVX-512), at 2, 5 and 11 tokens, n 85, with full-mantissa activations
  (fill_floats_full), and a one-token INT8 call against the one-row bits on every ISA. Planted:
  mul + add for the FMA in i8_block_dots' AVX2 chain (haswell) or matmul_i4_task's AVX-512 chain
  (native) fails them; so does the one-token route removed (native). e2e_batch_invariance's
  known_row marks the int8 legs [KNOWN] 3-65 only when the binary's model kernels have AVX-512
  (`--version`: "Model kernels: AVX-512", or native with AVX512F built).
- Measured: c7i (Xeon 8488C), bench365 at SmolLM2-135M's head (n 576, d 49152), gcc, cpus 0-7,
  A built from master 416357b6, A/A then 6 interleaved rounds, ms per call, t1 (t8 within the
  same ratios). Every batched cell at or below master: AVX-512 i4 b1/b4/b8 23.6/26.7/30.9 ->
  3.3/8.8/17.5, i8 b1 4.10 -> 2.48, b2-b8 master's kernel (0.995-1.000); AVX2 i8 b1/b4/b8
  5.35/11.19/18.57 -> 2.45/6.24/12.32, i4 27.6/33.2/40.6 -> 3.6/8.4/16.7; x86-64 i8
  18.3/57.9/110.8 -> 16.2/28.9/61.2, i4 39.2/78.8/131.7 -> 24.6/38.4/77.0. One row: the tasks'
  instructions equal master's in every build (objdump md5); the default build read 0.999-1.027,
  and with -falign-functions=64 -falign-loops=64 0.999-1.005, so the difference is code
  placement. wixa (Cortex-X1C, NEON + dotprod, gcc 14, cpus 0-3): one row i8 21.5 -> 5.4, i4 30.2
  -> 7.1 (t1); batched i8 B/A1 0.73-0.79 (t1) and 0.84-0.95 (t4), i4 0.21-0.47. Evidence:
  /scratch/davros/w9-batch/evidence/c7i-365/ (speed365-summary.txt, align-summary.txt,
  objcmp.out), wixa-speed-92b1c870-summary.txt.
- Affected: src/math/parallel_matmul.c, src/math/batched_matmul_classifier.c,
  src/math/kernel_dispatch.c, include/math/parallel_matmul.h, include/math/kernel_copies.h,
  tests/test_batched_matmul.c, tests/e2e_batch_invariance.sh.

### 2026-12-07: on RVV, batched F16 rows run the one-row vector kernel (wip/w8-batch2-361, ROADMAP 3.18, row 3-61)

- What: matmul_rvv.c's `tn_rvv_f16_rows` becomes `tn_rvv_f16_dot` (one row, the same body: one
  LMUL=4 widening fused multiply-add chain and an unordered reduction), and `tn_f16_row_dot()`
  returns it on RVV with Zvfhmin when matmul_rvv.c's compiler has the f16 vector intrinsics
  (clang 17+, gcc 14+), not forced scalar. MatmulF16Args.rvv is gone: parallel_matmul_f16 and
  the batched task both run tn_f16_row_dot()'s kernel. test_one_row_f16_matches_batch now asserts
  on every build; e2e_batch_invariance's 3-61 known mark (and its F16 tensor scan) is removed.
- Why: the last ISA where one row (RVV kernel) and a batched step (widen + scalar tn_vec_dot)
  differed; batched F16 rows were also 4x slower than the one-row kernel (rv: 0.70 tok/s at one
  row vs 5.7).
- Measured: rv (Ky X1, clang 20, shared host, load 3-9), cpus 4-7, SmolLM2-135M F16, A/A then 6
  interleaved rounds against master: --batch 4 t4 4.6 -> 18.4 tok/s; one row t1 at tg128 5.3
  (A/A 5.3) -> 5.3.
- Affected: include/math/matmul_rvv.h, src/math/matmul_rvv.c, include/math/matmul_f16.h,
  src/math/matmul_f16.c, src/math/batched_matmul_f16.c, src/backend/cpu_backend.c,
  tests/test_batched_matmul.c, tests/e2e_batch_invariance.sh.

### 2026-12-07: below AVX2, batched F16 rows run the one-row AVX+F16C kernel (wip/w8-batch2-361, ROADMAP 3.18, row 3-61)

- What: f16_rows_avx's per-row body is `f16_dot_avx` (matmul_f16.c, target avx,f16c);
  `tn_f16_row_dot()` (KCOPY-wrapped, kernel_dispatch.c) returns it where the CPU has AVX and F16C,
  the copy has no AVX2, and scalar is not forced. parallel_matmul_f16 (MatmulF16Args.dot) and
  matmul_f16_batch_task (F16BatchArgs.f16_dot) both take their kernel from that one call, so one
  row and a batched step cannot disagree on it. BF16 needs nothing below AVX2: both paths are the
  scalar loop in tn_vec_dot's order (cpuk #9's meh table).
- Why: the batched path widened each row and ran tn_vec_dot (scalar below AVX2), while a lone row
  ran the AVX loop: different bits, and batched rows 5-6x slower than they need be.
- Measured (review w8-batch2-7): c7i 8488C, both trees MARCH_NATIVE=-march=x86-64, gcc 13,
  SmolLM2-135M F16, bench_pp tg128, taskset cpu 0 (t1) and 0-7 (t8), A/A then 6 interleaved
  rounds against master 3bc828be: one row t1 27.8 [A/A 27.8] -> 27.6 (-0.7%, every B round below
  every A round), t8 167.1 [167.4] -> 166.4 (-0.4%); --batch 4 t1 11.2 -> 64.1, t8 81.2 -> 382.1
  tok/s. The one-row cost is inside 3-31's bar (3% at tg128 on SmolLM2-135M); the lead accepted
  it. Its cause is not found: a variant calling f16_dot_avx directly measured the same.
  AVX-512 native: one row and --batch 4 within A/A.
- Affected: include/math/matmul_f16.h, include/math/kernel_copies.h, src/math/kernel_dispatch.c,
  src/math/matmul_f16.c, src/math/batched_matmul_f16.c, src/backend/cpu_backend.c,
  tests/test_batched_matmul.c, tests/e2e_batch_invariance.sh.

### 2026-12-07: --simd scalar gives a lone F16/BF16 row the batched bits (wip/w8-batch2-361, ROADMAP 3.18, row 3-61)

- What: `tn_cpu_force_scalar()` (math/cpu_features.c) reports whether the last `tn_simd_init()`
  ran with TN_FORCE_BACKEND=scalar: simd_dispatch records it there, because the --isolate-engine
  device process and a calibrated pick unset the variable right after that call.
  `tn_cpu_use_rvv()` and parallel_matmul_f16's AVX+F16C rows use it. Where no one-row tile runs
  and the scalar backend is forced, `tn_dense_matmul_dispatch` runs `tn_matmul_f16_batch` /
  `tn_matmul_bf16w_batch` at one token (widen, then tn_vec_dot), the batched kernel.
- Why: under --simd scalar one row ran parallel_matmul_f16/bf16 (four chains, or the build's
  vector branch) and a batched step tn_vec_dot: c7i e2e 8/8 replies' logprobs differed for F16
  and BF16. f16_rows_avx and the RVV F16 rows ignored TN_FORCE_BACKEND. A flag read lazily from
  the variable missed the device process (review w8-batch2-7 F1: its scalar replies were the
  AVX+F16C ones on an x86-64 build).
- Scope: the F16/BF16 projections. The classifier head and the quantized direct-call kernels
  follow the CPU, not --simd (kernel_dispatch.c), as before.
- Cost (accepted by the lead, a debugging setting): c7i native, TN_FORCE_BACKEND=scalar, tg128,
  6 interleaved rounds: SmolLM2-135M F16 t1 39.1 -> 12.6, t8 223.0 -> 81.6; BF16 t1 36.7 -> 13.4,
  t8 210.8 -> 86.5 tok/s.
- Affected: include/math/cpu_features.h, src/math/cpu_features.c, src/math/simd_dispatch.c,
  src/math/matmul_f16.c, include/transformer/dense_matmul_dispatch.h, include/math/gemm_tiled.h,
  src/backend/cpu_backend.c, tests/test_batched_matmul.c, tests/e2e_batch_invariance.sh.

### 2026-12-07: libxtc main 66f7e02c, ABI 2.7.0 (wip/w9-xtcbump)

- What: the submodule moves from v2026.12.03 (`39e010bb`, ABI 2.6.0) to main `66f7e02c`
  (v2026.12.04-13, ABI 2.7.0), the owner's rule of staying on libxtc's development line. No
  davros code has to change. `davros --version` and `/debug/runtime` print `2.7.0`: main names
  itself by its ABI level between releases. `tests/e2e_crash_dump.sh`'s pool-segv case faults
  every SIMD pool worker (2.7 keeps the dump whole, report 37) and checks the dump's "N more
  thread(s) faulted" line.
- Measured, A = master (2.6), B = the bump, A/A first, rounds interleaved: c7i decode and pp512
  (SmolLM2-1.7B Q8_0, Qwen2.5-7B Q4_K_M, 1 and 8 threads), bench_serve c1/c4/c16, a c4 serve
  with --kv-disk-dir, e2e_kv_disk and e2e_isolate_engine wall times, wixa and meh decode, and
  arnold's UHD 630 with --isolate-engine: every figure within the A/A spread, logits hashes
  equal. The exception is decode on a pool that shares a core with a busy loop: -0.5%
  (median of 46 rounds; a third lose 1-2.7%), from libxtc 7eb08b80's per-thread lease at
  davros's 1 s length (libxtc report 43 draft); not worked around.
- Contended window (thread_pool.c's comment has 2.7's numbers): with a loop on CPU 3,
  TP_CONTENDED_MS 1000 still beats 2.7's 50 ms default lease (+2.6%) and off (+4.0%); quiet
  and with stray bursts every arm reads the same. Kept.
- Not changed: on Windows `xtc_app_drain_on_signal` now works (report 36; row 2-06), but
  davros keeps its own console handler there until wini can test the change.
- Affected: third_party/libxtc, src/threading/thread_pool.c (comment), src/api/http_server.c
  and tests/e2e_crash_dump.sh (the pool-segv case), CHANGELOG.md.

### 2026-12-07: the `deepseek-v3` and `kimi-k2` pre-tokenizers (wip/w9-big, row 5-66)

- What: pretokenize.c gains PRETOK_DEEPSEEK_V3 (llama-vocab.cpp DEEPSEEK3_LLM's three regexes,
  also named by `hunyuan-dense`, `joyai-llm`, `hy_v4`) and PRETOK_KIMI_K2 (a port of
  unicode.cpp's unicode_regex_split_custom_kimi_k2).
- Why: ROADMAP "Models davros cannot run yet", DeepSeek-V3/R1 and Kimi-K2 row: both names fell
  back to `default` with a warning, so prompts got other ids than llama.cpp's.
- Affected: tokenizer/pretokenize.c, include/tokenizer/pretokenize.h, tests/test_pretokenize.c,
  tests/test_tokenizer_vocab.c (two optional fixtures: the vocabularies of unsloth's
  DeepSeek-V3-0324 and Kimi-K2-Instruct-0905 GGUFs, ids from llama-tokenize 7d7f028).
- Checked: test_tokenizer_vocab 66/66 encode and decode for each against llama-tokenize;
  six planted bugs each fail a check.
- Left: a tokenizer.json mapping for DeepSeek-V3's pipeline (hf_config.c reads no DeepSeek arch).

### 2026-12-07: Q5_K's own device format, built, taken by no device yet (wip/w8-vk8-q5kt, row 5-07)

- What: the Vulkan module can keep Q5_K as GGUF stores it (shader weight type 7) instead of
  converting it to Q8_0: matmul_kq_cm reads it as Q4_K with the quants 32 bytes on and the fifth
  bit ORed in, and matvec_kq.comp built with KQ_Q5K (matvec_kq5.spv) does the same at 1-64 rows.
  VkDevTune.q5k_native picks it per device, and no entry sets it. vk_q5k_native(vk) answers for
  every upload and count path: native only where the context has integer dots, int8 cooperative
  matrices and subgroup size control (the only kernels built for it), then the table or
  DAVROS_VK_Q5K=native|q8, which vk_open reads once so a part's count and upload agree. A forced
  native without those kernels takes the copy with one warning. The encoder's vk_weight_upload
  always takes the copy (it runs the f32 kernels, which read no Q5_K). The default modules
  (matvec, matmul, matmul_cm, matvec_kq, moe_mm, moe_mv) compile to master's SPIR-V.
- Why no device: on the T4 (SmolLM2-1.7B Q5_K_M, GPU ms, review w8-vk8-7) native wins at 1-2
  rows and 128+ (c1 8.35 -> 7.54, p512 183.25 -> 169.31) but loses 6-29% at 4-64 rows, where Q5_K
  runs matvec_kq and the copy matvec_q8 (c4 10.99 -> 12.01, c16 21.94 -> 26.88, c32 42.70 ->
  51.40, a 64-row chunk 52.97 -> 68.51). On the RTX 3070 Ti the Q5_K prompt kernel takes
  59.5-60.9 ms against the copy's 49.2-50.2 (its high-bit plane about 3 ms, its min term about 6,
  eve41). Open: a matvec_kq5 as fast as matvec_q8 at 4-64 rows; then the T4 entry.
- Caveat: fit.c prices Q5_K as Q8_0 on Vulkan, right while no device keeps it native.
- Tests: test_vk_model's forms part forces each form. On a T4 (forced native, the 8-bit
  kernels, SmolLM2-1.7B Q5_K_M, the test's prompt) native reads mean KL 1.1e-3 against the
  CPU on the Q5_K weights dequantized and the Q8_0 copy 2.0e-3; a wrong high-bit or scale index
  in matvec_kq5 reads 13.5 and 8.2 (on ids 1 + 97 i, junk as text, both forms read 8e-3 to
  1.1e-2, the first rows 2-4e-2, so the part takes real text).
- Affected: src/gpu/shaders/{matmul_kq_cm.comp,matvec_kq.comp,kquant.glsl (comment)},
  src/gpu/vk.c, src/gpu/vk_model.c, include/gpu/{vk.h,vk_model.h}, Makefile, CMakeLists.txt,
  src/quant/fit.c, tests/test_vk_ops.c, tests/test_vk_model.c.

### 2026-12-07: Gemma 4 31B against llama.cpp measured on 40 chunks: rounding only (wip/w9-models, row 1-09)

- What: no code change. davros's KL to llama.cpp on Gemma 4 31B, which looked like 2x
  llama.cpp's own spread on 4 chunks (0.028-0.033 vs 0.016-0.018), sits inside that spread on
  40 chunks of 512 (wikitext-2, 10200 rows) against llama.cpp 7258196bf3's F32-KV `-fa off`
  base: davros 0.318, llama.cpp repack 0.348, llama.cpp F16 KV + FA 0.326 (paired bootstrap
  over chunks: davros minus either arm has a 95% interval spanning 0). Medians 0.021-0.023,
  same top 86%. The top 1% of rows carry 38% of the sum; they are near ties where the base's
  top token loses (worst: chunk 40 position 497, KL 30.8; llama.cpp's own arms reach 37.9).
- Checked: per-layer dumps on one near-tie case (llama.cpp's eval callback against davros's
  batched layers, each half fed llama.cpp's input): attention within 2.8e-5 relative L2 on
  average over 60 layers, a whole layer within 3.9e-4, the head KL 0 from llama.cpp's last
  hidden state; llama.cpp's own builds already differ by 6e-4 to 9e-4 at layer 0.

### 2026-12-07: NeoBERT and EuroBERT encoders on the CPU (wip/w9-models, row 5-88)

- What: `neo-bert` and `eurobert` GGUFs (llama.cpp's converter) load as encoders
  (`ENC_KIND_RMS`, `enc_rms_layers`): RMSNorm before attention and the FFN, RoPE, a SwiGLU FFN,
  a final RMSNorm, no embedding norm and no biases; `--embed` and `/v1/embeddings` serve them
  (NeoBERT CLS, EuroBERT mean). NeoBERT's fused QKV rows are per head, `[q_h | k_h | v_h]`;
  `enc_qkv_per_head` reorders them to Q, K and V at load. NeoBERT rotates `(v[2i], v[2i+1])`
  pairs (`EncoderWeights.rope_norm`), EuroBERT halves. `embed_tokenize` ends an encoder's input
  with EOS when it has no separator (EuroBERT's `<|end_of_text|>`). The Vulkan and CUDA encoders
  refuse `EncoderWeights.rms`.
- Why: ROADMAP 5.13's open encoders (Jina not planned).
- Checked: arnold, `/v1/embeddings` on the F32 GGUFs against transformers 5.5 float32: NeoBERT
  1.8e-7, EuroBERT 2.0e-7, ids and usage equal (tests/assets/encoder_ref/README.md says how the
  reference was made; transformers 5.x needs the checkpoint reloaded). llama.cpp 7d7f028 agrees
  on EuroBERT (2e-7) and not on NeoBERT (0.76: it splits the per-head QKV rows as blocks).
  test_neobert_matches_reference against NeoBERT's forward; plants (QKV as blocks, NEOX RoPE,
  LayerNorm) each fail it.
- Open: llama.cpp's NeoBERT QKV split is an upstream bug (proposed row); GPU encoders for
  RMSNorm models.

### 2026-12-07: Gemma 4's KV cache sized by each layer's own heads and width (wip/w9-models, row 5-148)

- What: the Qwen3 wide-head cache keeps each layer's own KV heads (`config_layer_kv_heads()`) at
  its own head width (`config_layer_head_dim()`: Gemma 4's sliding layers `attn_head_dim_swa`).
  The contiguous state sizes each layer's buffers that way; the batch core's pool lays a block
  out by layer with a per-layer offset table (`KvPool.layer_off`, `RunState.kv_layer_off`, read
  by `q3_pool_row()`), from `kv_pool_shape_for()`'s new `KvPoolShape.head_dim_swa`; and
  `kv_bytes_per_token()` sums the same per layer, so `select_kv_strategy()`, the admission
  estimate and `--fit` see what is allocated. F32 pool blocks now take their size from the offset
  table for every model (uniform rows give the same bytes).
- Why: every layer held `n_kv_heads` rows of the widest head, 2.2x what Gemma 4's layers use:
  31B 3840 KiB a token against 1760, so a host with 64 GB free got 10.5k tokens of context and
  arnold about 6k.
- Checked: kvbytes probe over 36 GGUFs on arnold (every family on master: Llama, Mistral, Qwen2.5,
  Qwen3, Qwen3-MoE, Qwen3.5, DeepSeek-V2 MLA, GigaChat3, Llama 4, Mamba, Mamba-2, Falcon-H1,
  Granite-4.0-H, Jamba, OLMo2, SmolLM3, Aya, Phi-2, PhiMoE, StarCoder2, Gemma 1/2/3/3n,
  bge-small, Qwen3-Embedding): bytes per token, pool bytes per position and the context at 64 GB
  identical to master on 32, changed only on the four Gemma 4 files (E2B 60 -> 36 KiB, E4B 192 ->
  112, 26B-A4B 960 -> 440, 31B 3840 -> 1760; 31B context at 64 GB 10485 -> 22878).
  test_gguf_loader_checks' Gemma 4 fixture pins the per-layer bytes and decodes on the pool from
  `kv_pool_shape_for()`; plants: the old budget 6 FAIL, uniform pool rows 3 FAIL, contiguous
  readers at the global stride an ASan overflow.
- Open: a sliding layer holding only its window (row 5-168): about 160 KiB a token past the
  window on the 31B.

### 2026-12-07: --engines 2 measured on a two-socket host (wip/w9-tools, ROADMAP 3.9, row 3-19)

- What: docs/reports/engines-numa-2026-12-07.md (c7i.metal-48xl, SmolLM2-1.7B and Qwen2.5-7B
  Q8_0, c1/c4/c16/c32, 2 rounds, A/A arm); tools/bench_host_setup.sh SETUP_ONLY=1 stops after
  the builds and models so a run of its own follows. No code change, default unchanged.
- Why: the owner's 2026-12-07 ruling (one run, a report, done whatever the result). Two engines
  serve 1.8-2.1x at c16/c32 on 1.7B and 1.2-1.5x on 7B, but lose 17% at c4 on 7B; each
  server's weights sit on one node (numastat), so one engine reads remotely. Per-node weights
  (row 3-18) first, then rerun with an `--engines 1 --max-batched-tokens 256` arm.
- Affected: docs/reports/, tools/bench_host_setup.sh.

### 2026-12-07: e2e_gpu_split's draft-beside-the-CPU-part check fits a 2-core host (wip/w9-place, row 5-142)

- What: the check runs --threads 1 --draft-threads 1 (was 2 and 2), and skips with the server's
  own reason when the host has no core to spare (one physical core).
- Why: a g4dn.xlarge has 2 physical cores, so --threads 2 left none for the draft pool, the
  server turned the draft off ("ngram 0"), and the check failed 5/5 on master.
- Affected: tests/e2e_gpu_split.sh.

### 2026-12-07: a Vulkan GQA part makes no attn_rows partials (wip/w9-place, row 5-162)

- What: vk_model_create_split makes rows_part (attn_rows' split-K partials) only for a part
  that takes head attention at create (attn_at_create), and vk_model_fixed_bytes counts it the
  same way. A GQA part later switched to head runs its prompt blocks unsplit (plan_attn_rows
  already checks rows_part).
- Why: review w8-place-7 N1: plan_attn_rows returns at once for any kernel but head, so a GQA
  part held R x nq x 16 x (hd + 2) x 4 bytes it never read (about 68 MB for Qwen3-0.6B at 512
  rows), and the context fit counted them.
- Affected: src/gpu/vk_model.c, tests/test_vk_model.c (part_count_check).

### 2026-12-07: a GPU part's context fit steps by 256 positions, not halves (wip/w9-place, row 5-163)

- What: device_part_ctx (cli/device_setup.c) bisects over the multiples of 256 below the asked
  context for the largest at which the part (counted at that context) and the KV of every
  request fit; placement_fit_positions (engine/placement.c, the MoE split's fit) walks down by
  multiples of 256 as placement_fit_ctx does.
- Why: review w8-place-7 N3: halving made a part a little over its room lose half its context
  (GQA's 138 MB of partials took the GTX 1050 Ti from 61440 positions to 30720).
- Affected: src/cli/device_setup.c, src/engine/placement.c, tests/test_placement.c.

### 2026-12-06: the block cache demotes a conversation to the disk store before it drops it (wip/w8-kv-demote, ROADMAP 3.15, row 3-62)

- What: with `--kv-disk-dir`, `kv_demote_setup` (http_server.c) gives each paged batch core the
  store (`batch_core_demote_to`). At each step boundary `demote_step` picks the cached chain the
  pool evicts next (`kv_pool_demote_next`) once it is near (its distance under the blocks the
  next steps may take), opens a put (master's `kvstore_put_begin`, within `inflight_cap`), copies
  about 20 ms of positions a step into it (`kvstore_put_gather`, added to master's put API; the
  rate measured per position), and hands it to the store when whole (`kvstore_put_end`); the
  writer (3-68) writes it. A request that takes the chain's last block back mid-copy abandons the
  copy (`demote_abandoned`); one whose blocks were reused meanwhile is cancelled
  (`kv_pool_chain_live`, `kvstore_put_abort`). A chain evicted before its copy is done is counted
  in the store's `demote_missed` (`kv_pool_on_evict`; `/metrics`
  `davros_kv_disk_demote_missed_total`, `/v1/prompt_cache` `demote_missed`), not in `put_drops`,
  which keeps meaning a checkpoint the store failed to write (review w8-batch2-6 F4). A written
  chain is marked so it is not demoted twice (`kv_pool_set_demoted`; `demote_wasted` counts those
  taken back from memory anyway). Put payload buffers are kept for reuse within `inflight_cap`
  (`stage_take` in `kvstore_put_begin`, `stage_give` through `ckpt_done`, also on
  `kvstore_put_abort`; `KvDiskCkpt.kv_bytes` carries a reused buffer's size), for every put,
  master's device-part puts (3-56) included. The four demote counters print in a `/metrics`
  block of their own, shown with `--kv-disk-dir` only (the main format string had reached C99's
  4095 characters).
- Why: shutdown checkpoints covered only the block cache, which `--prompt-cache-mb` bounds (256
  MB default: one or two 544-position SmolLM2-1.7B conversations), so 6 of 8 conversations came
  back after a restart without their replies (worker 5, `evidence/3-62-c7i.txt`). Lead ruling
  (c), 2026-12-06 12:40Z: the disk is the tier below the RAM cache (13:10Z: the writes in a
  writer proc; 16:30Z: the copy split across steps).
- The gate (a demote starts only while `inflight` is 0): measured on 3-68 (c7i.4xlarge, 1.7B
  Q8_0, ctx 1024, new conversations, 6 rounds, `/scratch/davros/w8-batch2/evidence/3-62-cost4-*`):
  without it only 18-20 of 28 (c4) and 33-34 of 40 (c16) request checkpoints were written, the
  rest dropped for room; with it every one was. So the gate stays.
- Measured, review w8-batch2-6 (c7i, 1.7B Q8_0, 4 rotated rounds after an A/A; K = 3-68 alone,
  S = this commit with the demote refused, D = this commit). New conversations: D against K, TTFT
  p50 c4 1232 vs 1321 ms and c16 1804 vs 1896, but S gets 1254 and 1810 with no demote: the gain
  is the reused put buffers (no page faults on a fresh buffer for each request's own checkpoint),
  and the demote adds nothing measurable (D against S within the A/A spread); at c16 no demote
  ran (the gate). Returning conversations (8 conversations on 4 clients, 3 turns, each turn after
  the other seven): later-turn TTFT p50 859 -> 670 ms (-22%), p99 2464 -> 1289 ms (-48%), the
  median turn reusing 81% of its prompt instead of 75%. At 16 clients: nothing with 16
  conversations (no eviction) or 48 (the default `--kv-disk-mb` holds about 20-28 of them; no
  demote ran); with `--kv-disk-mb 16384` and 48, p50 within K's spread and p99 1732 -> 2284 ms
  (+32%), 2 rounds only.
- Tests: test_batch_core_demote (new: a paged core over a running store; (i) a chain whose
  blocks another request takes mid-copy is cancelled, counted missed, not written; (ii) one its
  own prompt takes back is abandoned; (iii) an idle core writes it whole. With chain_live's
  cancel planted out (i) fails; with the abandon out (ii) fails; with both out (i) writes a
  demote over reused blocks). e2e_kv_disk 11d (4 conversations past `--prompt-cache-mb 8`,
  restart, each next turn loads its reply; `write_drops` 0 and `demote_missed` the same in
  `/metrics` and `/v1/prompt_cache`; fails with the demote planted off); test_kv_pool
  `test_on_evict`; test_kv_disk `test_put_pieces` (a put in pieces loads back whole, an aborted
  one is not counted, a written put's buffer serves the next).
- Not done: append-only checkpoint growth (row 3-69): a demote rewrites the whole checkpoint.
  Filed by the lead from the review: the gate starves demotes at c16 (F5), copies the near
  margin starts and the allocator then wins go uncounted (F5b), an idle server keeps up to
  `inflight_cap` of spare put buffers after a burst (F7).

### 2026-12-07: test_vk_model part 12b's forced matmul_q8 case skips on emulated integer dots (wip/w8-vk8-f16kv, row 1-13)

- What: part12b_wide_drafts' q8mm 1 case runs only where vk.c takes integer dots unforced
  (vk_has_idot: accelerated) or on a CPU device (llvmpipe), else prints why it skips.
- Why: on a UHD 630 (dots emulated) the forced 70-row Qwen3-0.6B step took 17-20 s of i915's
  20 s request timeout, and the kernel cancelled it about one run in six (each failure matched a
  'Fence expiration time out' line). A bound on a path production never runs there, not a defect.
- Affected: tests/test_vk_model.c.

### 2026-12-07: F16 KV subnormals on Mesa ANV measured and accepted (wip/w8-vk8-f16kv, row 5-155)

- What: docs/reports/vk-f16-kv-subnormals-2026-12-07.md, and kv_store.comp's F16 store comment
  names the flush and points there. No code change.
- Why: ANV stores an f16 subnormal K or V element as 0 (no denorm mode asked for). Against an
  F32 cache on 40 wikitext-2 chunks of 512 (Qwen2.5-0.5B Q8_0), the flush moves the mean KL by
  -1.6e-7 (2.92e-6 kept, 2.76e-6 flushed; the UHD 630 2.89e-6), and Llama-3.2-1B and
  SmolLM2-1.7B agree; so DenormPreserve, a new execution mode for every kv_store variant on both
  NVIDIA drivers, would recover nothing.
- Affected: src/gpu/shaders/kv_store.comp (comment), docs/reports/.

### 2026-12-05: served models on devices of their own (wip/w8-api8c-place, ROADMAP 3.14, row 3-22)

- What: `--serve-model name=path,device=D[,ngl=N][,placement=M]` and `"device"`, `"ngl"`,
  `"placement"` in `POST /v1/models/load`. `ModelLoadSpec` (engine/model_registry.h) replaces
  model_registry_load's draft argument. served_model.c `served_place()` runs `device_setup()` on a
  heap ApiContext per model (`ServedModel.dctx`), `device_check()` refuses a device the host lacks
  before the load, `served_devices_start()` starts `model<N>` and `model<N>.gpu<k>` threads.
  `api_parts_options()` (http_server.c) is start_parallel's parts block, shared. main() loads the
  served models after the primary's device_setup. /v1/models: device, placement, parts;
  /v1/config: features.models.served.
- Why: ROADMAP 3.14 ("each model a supervised engine with its own device placement").
- Caveats: `--models-dir` loads by name stay on the CPU (lead's ruling); no -ot per model; no
  LoRA, steering, --isolate-engine or openvino on a served device model; a draft beside its own
  CPU part is refused. A model's device memory comes back when its engine stops; eviction already
  waits for that (make_room's wait_pending), and since 2026-12-07 so does any load onto a GPU an
  unloaded model still holds (below). Free memory on a second model's load is what the
  driver reports: NVK's VK_EXT_memory_budget counts other instances' allocations, ANV's (UHD 630,
  host memory) does not change, so the device-memory e2e runs on a discrete GPU.
- The unload race (found 2026-12-07 on arnold, 1 of 5 section 8 runs): `POST /v1/models/unload`
  defers the free to the model's engine stop and served_models_collect, and make_room waits for a
  deferred unload only under --models-memory-mb, so a load onto the same GPU right after an
  unload sized against the device with the old copy's parts still held (refused at 0.92 GB free,
  or under auto fewer layers). served_place now calls served_wait_devices before device_setup
  (so before auto's probe too): while a retired model with parts on a GPU of the load's device
  list is held, it collects the downed ones itself and parks on ApiContext.models_note, which
  served_model_engine_down and served_models_collect signal. A collector claims a downed model
  under models_mu (ServedModel.freeing), frees its parts (served_free_parts), and only then takes
  it off models_retired, so a second collector never frees it again and a waiting load never sees
  the GPU as free while its memory is held. The wait runs on the blocking pool (pool_models,
  pool_load_named) or main()'s thread at startup, and refuses on a proc; its guard is 30 s, the
  drain a server stop gives an engine (SHUTDOWN_DRAIN_NS); past it the load answers 503 with
  Retry-After 5 (MODEL_LOAD_RETRY, MODEL_REG_E_RETRY), naming the model and the device. Not
  covered: a CPU reload's repack choice while an unloaded copy's heap is still held (r16_room;
  a row in the w8-api8c report).
- Tests: e2e_models section 8 with DAVROS_TEST_RETIRE_MS=1500 (the collector sleeps before it
  frees an unloaded model's parts) on the big-copies case: arnold GTX 1050 Ti 7/7 in 5 of 5
  runs; with served_wait_devices planted to return at once, that case fails 5 of 5.
- Tests: e2e_models section 8 (E2E_SERVED_DEVICES, E2E_MODELS_BIG), arnold UHD 630 + GTX 1050 Ti.

### 2026-12-07: a build-time bound on Q4_K's shape probe; Q6_K's own-array form measured (wip/w8-vk8-kq151, row 5-151)

- What: a C99 negative-array check in vk_model.c that kq_shape_probe's candidates (each
  KQ_PROBE_SHAPES entry in both epilogue forms) fit KQ_MAXC, past which kq_time times nothing and
  the probe silently keeps the default shape.
- Measured, not taken: matmul_kq_cm.comp built a second time with CS_AQ a literal false for
  Q6_K's own-array pipelines (review w8-vk8-5's suggestion; wip/w8-vk8-kq151-own dc47542f).
  Six rounds against master 93a23583: T4 1.7B q6w ratio 1.0001, RTX 3070 Ti 1.7B q6w 0.9905
  (A/A 1.0%), every 512-row step within its A/A on both parts. The 3-4% of the earlier T4
  probes (t4-q6y, t4-q6z) did not reproduce, so the second module earns nothing.
- The T4's picks (620.70.06, 3 loads each): SmolLM2-1.7B Q4_K_M Q4_K 4,2,2,2,2, Q6_K wide own;
  Mistral-7B Q4_K_M Q4_K 4,2,2,2,2 (i2f and bias tie), Q6_K wide Aq.
- Affected: src/gpu/vk_model.c.

### 2026-12-06: --kv-disk-dir with --device parts (wip/w8-api8c-356b, ROADMAP 3.15, row 3-56)

- What: batch_core.c queues each part's KV I/O (KvIo, a FIFO per part) and runs it on the part's
  device thread through DV_ABI_KV_IO: a cold prompt's checkpoint (gen_session's kv_ckpt_n, taken
  as the job ends by kvio_save; kvstore_put_begin/put_end) reads the parts into kv_disk's payload,
  and a load writes it back. A stage takes its part by compare-and-swap on holder[] and drains
  the part's queue first; a group with nothing to step gets a run of its own for queued I/O
  (batch_core_next), so the last job's checkpoint goes out before shutdown. A failed load ends
  its job (Slot.kv_bad). KvKey.dev for jobs on parts hashes each part's module, device, driver,
  first layer and KV type (parts_kv_key), so CPU and GPU checkpoints never load each other's.
- Loads go through master's fetch (row 3-24): a device job leaves the core at admission
  (fetch_leaves, now also for kvio_on; have = the best free slot's live prefix), the engine's
  fetch proc reads it (batch_core_fetch, kvstore_fetch's 'L' call), and the job comes back
  (batch_core_readd); start_job's slot_load_parts queues the parts' write of [matched, m) from
  the read's buffer, run whole before the job's first step, and counts the load
  (kvstore_note_load: master counts loads in kvstore_place, which a device load never calls).
  The device thread makes no store call. Whether the load pays is asked in the kvstore server
  between its index match and the file's read (KvFetch.pays, kvio_fetch_pays: kvio_pays over the
  store's read rate timed around the fetch, each part's write rate and the prompt steps' line
  t = w + k r, or with one step measured the bounds that step gives, between which the side
  whose worst case is the smaller wins (review w8-api8c-5 F5); any unmeasured: load; every
  eighth skip in a row loads), so a skip saves the read; a
  skipped job comes back like a miss, with the reply's held prefix. The prompt checkpoint's
  worth comes from that held prefix (prompt_checkpoint, as on the CPU path) and the server
  decides again on the cast; put_begin makes no call (only a KV_DISK_SHUTDOWN one, master's).
  kvstore_held and kvstore_load_kv (1f85d9b8's 'C' and 'L' calls on the boundary thread) are
  gone. A checkpoint's read runs after the job's last token, in pieces of about 20 ms while other
  jobs are active (kvio_drain, kvio_piece; the slot takes no job until it is done:
  Slot.kv_reading). /metrics davros_kv_disk_{loads,load_skips,writes}_total.
- Why: --kv-disk-dir was off with --device (the host RunState holds no device KV). The lead ruled
  the I/O a device job ordered with steps, correct under the two-group pipeline, over running it
  on the boundary thread without the pipeline. Review w8-api8c-4 F14: the first form waited on
  the store on the boundary thread three times (kvio_load's 'C' and 'L', kvio_save's 'C'), the
  waits row 3-24 took off the CPU path. The pays question sits in the server, not in a 'C' call
  from the fetch proc, because row 3-68 (a writer proc) defers 'C' replies behind pending
  writes.
- Off (warned): --placement data (two routes with different arithmetic would share a key),
  --tensor-parallel, --isolate-engine and pre-ABI-17 modules (batch_core_kv_disk). With parts the
  prompt store does not spill to disk and shutdown writes nothing for slot 0.
- Tests: e2e_kv_disk section 10 on a GPU: --gpu-layers all and 12 layers on the GPU with
  --parallel 2 --placement layers each write a checkpoint and a restarted server loads it into
  the parts with the reply the first server gave from its prefix record; a CPU server then loads
  none; with every read 1.5 s slower another stream on the parts keeps its pace while a load
  runs, and davros_kv_disk_loads_total counts it. test_engine kvio_reset_cases and
  kvio_split_case (two CPU parts, the store's server on an app; the test runs the engine's fetch
  inline): the reset drops queued I/O; the read runs in pieces; job 2's own long prompt in job
  0's slot fails it when pick_slot ignores Slot.kv_reading (review w8-api8c-4's case); a load
  dearer than its rows is skipped with the same answer, and the eighth loads. kvio_pays_tests
  (no model): a 7B's 4.5k prompt after one cold 121-row step, its lower bound on the load,
  loads (floki Vulkan computed it in 4.3 s under the rule that probed whenever the bounds
  straddled the load: F5).
- Shortcut: the line and the bounds are linear in rows and attention's cost is not, so a long
  recompute is underpriced (a 9.2k prompt computed in 12.0 s against an upper bound of about
  7.6 s); upgrade when the fit gains a per-position term.

### 2026-12-06: a last part's failed step without logits fails its request (wip/w8-vk8-stepfail, row 5-159)

- What: DvBackendOps.step_failed (ABI 21, DV_ABI_STEP_STATUS), asked by batch_core's
  stage_collect when the last part's end returns NULL for a step whose rows want no logits;
  1 fails the step as a NULL with wanted rows does (500, device_lost asked). Vulkan and CUDA
  record their collect's result at end; isolate's child replies rc -1 for such a step and the
  parent keeps the reply's verdict; the CPU fails at begin and has no op. test_engine
  chunk_fail_test, test_backend_load's ABI 19 fake, e2e_gpu_step_fail's chunk case (in process
  and under --isolate-engine). The OpenVINO module's table gets the NULL slot.
- Why: end returns NULL both for a step without logits rows and for a failed step, and the host
  counted NULL as an error only when a row wanted logits. A long prompt's earlier chunks want
  none, so a chunk i915 cancelled past its 20 s request timeout (arnold's UHD 630 under load,
  r143-arn.log: 5 of 6 rounds) was taken as run; the request answered 200 with text from KV the
  chunk never wrote, and the slot's prefix record and the disk checkpoint kept its positions.
  A failed step's rows now end their session before gen_session_consume, so neither cache sees
  them. A module of ABI 20 or older has no op and keeps the old behaviour.
- Affected: include/backend/backend.h, src/engine/batch_core.c, src/gpu/vk_model.c,
  src/gpu/vk_backend.c, src/cuda/cu_model.c, src/cuda/cu_backend.c, src/backend/cpu_backend.c,
  src/backend/isolate.c, src/ov/ov_backend.c, include/gpu/vk_model.h, include/cuda/cu_model.h,
  tests/test_engine.c, tests/test_backend_load.c, tests/modules/backend_fake_module.c,
  tests/e2e_gpu_step_fail.sh.

### 2026-12-07: the shortest prompt run on Vulkan attn_rows, by device (wip/w8-vk8-arows, row 5-160)

- What: vk_dev_tune() reads a table keyed on the exact PCI vendor and device IDs; attn_rows_min
  is 16 on a Tesla T4 (0x10DE:0x1EB8), 8 on an RTX 3070 Ti Laptop GPU (0x10DE:0x24A0), and 4 (as
  before) on every other device. DAVROS_VK_ATTN_ROWS still overrides.
- Why: attn_rows.comp is latency-bound on short runs at long contexts; the crossover against
  attn.comp differs by GPU (row 3-60's measurement). An entry moves from 4 only where every
  measured case gained beyond the A/A spread and none lost; keyed on the device, not a probe,
  because the kernel choice changes bits.
- Measured: RTX 4-row tails 13-24% faster at 8 than at 4, 12-row tails losing 3% (2,048
  positions) and 13% (4,096) at 16; T4 tails of 4-12 rows 2-35% faster at 16; the UHD 630 was too
  noisy at load 7-10 (A/A up to 23.8%) and keeps 4.
- Affected: src/gpu/vk_model.c, src/gpu/vk.c, include/gpu/vk_model.h, include/gpu/vk.h,
  tests/test_vk_model.c.
- Tests: test_vk_model's dev_tune_table (no GPU): 77/77, 75/77 with the table emptied.


### 2026-12-06: a Vulkan part takes --gpu-attention gqa at create, counted (wip/w8-place-154, ROADMAP 5.3, row 5-154)

- What: DvPartSpec.attention (appended after host_ffn; backend ABI 20, DV_ABI_PART_ATTENTION).
  vk_model_create_split makes GQA's split-K partials at create and vk_model_fixed_bytes counts
  them (attn_at_create, which DAVROS_VK_ATTN=gqa also feeds). The CLI fills the field from
  --gpu-attention (device_attention) on every GPU part it sizes, probes and creates:
  device_setup's fit, split probe and parts, the MoE split's measured part, device_multi's
  parts and probes, and the isolate relay (IsoPartReq.attention, ISO_FIXED_BYTES val[5]).
  dv_spec_attention gives a module older than ABI 20 head, which its create made anyway; the
  host still calls set_attention() after create, a no-op on a GQA part and today's switch for
  an older module. plan_fit now times the GQA part, so placement_cache_key takes
  --gpu-attention and tags the key "fit|gqa" for gqa only: a head start keeps its key (review
  w8-place-7 F2: a gqa reprobe's decision served a later head start).
- Why: set_attention allocated the partials after the part existed, outside the count, so
  they came out of device_part_room's 512 MiB reserve (130-260 MiB at 512 rows for 1-30B
  models, about 520 for a 70B), or the flag fell back to head attention (recheck w8-place-5b).
- Tests: test_placement (an ABI 20 count sees GQA, the default and an ABI 19 module head; a gqa
  key differs from the default, a head key equals it),
  test_backend_load (a fake ABI 19 module loads), test_vk_model (a GQA part's count is the head
  part's plus its partials, to the byte), e2e_isolate_engine (an isolated GQA part fits as in
  one process).

### 2026-12-06: auto costs a split's stages as they run beside an integrated GPU (wip/w8-place-25, ROADMAP 5.4, row 5-25 part 2)

- What: plan_split (cli/device_setup.c) times the split's b pair at the pipeline groups' rows
  both at once (probe_concurrent, with a per-part first flag) and in turn for about a second
  (probe_chain, a mean). Their ratios to the lone stages (PlacementStageScale) scale the round's
  half stages and the serial step in placement_pick_layers_at and placement_pipe_min; a drag
  that could not be measured leaves the pipeline out and the split uncached. The probe's CPU
  parts are the split's own CPU side. Split cache tag 3. The engine logs auto's mode, predicted
  step and served step once, after the first 64 batch core steps (ENGINE_PRED_STEPS).
- Why: on floki's Iris Xe (SmolLM2-1.7B Q8_0, 2.0 GB free, 8 requests) the stages timed alone
  predicted a 9-10 layer split 30-60% faster than the CPU alone; it served 1-23% slower. An
  integrated GPU shares the CPU's memory and power, so the stages slow each other.
- Result: auto chose the CPU alone in 6 of 6 starts and tied it. Predictions stay low (the CPU
  alone serves 1.32x its prediction, the split 1.45x), so PLACEMENT_SPLIT_MARGIN keeps the
  ranking right; the split's under-read is row 5-156. Probes add 0.3 s at 1 request, 1.1 s at 8.
- Tests: test_placement's drag and in-turn cases and plan_pipeline with drag (5 fail with the
  factors planted to 1).
- Deferred: re-picking the split as the load changes (row 5-20).

### 2026-12-06: auto costs a layer split as it runs, and weighs the CPU alone (wip/w8-place-25, ROADMAP 5.4, row 5-25)

- What: plan_split (cli/device_setup.c) probes two splits, 1 and g_max / 2 GPU layers, each CPU
  part holding the layers before its GPU part (so the CPU line runs through the 1-layer split's n
  - 1 layers), at the step's rows and at half of them, and the whole model on the CPU at the
  step's rows (probe_cpu_all, a one-slot 64-position part). placement_pick_layers_at
  (engine/placement.c) costs each GPU layer count as it runs: its parts one after the other, or
  from 2 rows the two-group round, 2 x max(cpu, gpu) at half the rows, when
  placement_pick_pipeline's rule says that pays. The fastest split must beat the CPU alone by
  PLACEMENT_SPLIT_MARGIN (10%), else the split's answer is 0 GPU layers and device_setup serves on
  the CPU alone; a cost line with a slope at or below 0 gives the CPU alone too. After
  plan_pipeline, placement_split_serves weighs a two-group pick that runs serially at --parallel
  against the CPU alone again (a loss: the CPU alone, cached as 0). The split cache keeps a 0 (tag
  2; tag 1 files are misses). A split picked with no CPU-alone step warns and is not cached. One
  GPU layer that fits is now probed too (it was taken unprobed). placement_pick_split is gone (its
  one caller was placement_pick_layers_at).
- Why: the split always kept a GPU layer, never compared the CPU alone, and ranked splits by
  the pipeline's max(cpu, gpu) even at one request, which runs serially. On arnold's UHD 630,
  SmolLM2-1.7B Q8_0 with 2.0 GB free: 8 of 24 layers on the UHD, 155.7 ms a step by its own
  probe (79.1 by the rule) against the CPU alone's 112.8; 3.1 tok/s served against 9.8. Review
  w8-place-6 found the rest: a CPU line extrapolated from g_max / 4 and g_max / 2 layers read
  1.4-1.7x fast (F6), a pick costed as two groups served serially (F2), and a failed CPU probe
  cached as a split (F1).
- Tests: test_placement test_pick_split (the pipeline balanced at 16 rows, bandwidth-bound
  serial, the UHD case and the margin, a flat CPU or GPU line), test_pick_layers_at's new
  values and placement_split_serves, the split cache's 0 and a tag-1 miss; e2e_gpu_split:
  llvmpipe with 300 MB free splits and serves on the CPU alone, and the IQ2_XS case serves on
  the CPU under auto and builds its IQ split part with --gpu-layers.
- Deferred: re-picking the split as the load changes (rows 5-20/5-22); the CPU probes on GGUF
  rows where the CPU alone serves the Q8_0 16-row form (review w8-place-6 F3).

### 2026-12-06: Vulkan attn_rows: a long prompt block beside a split one keeps its whole context (wip/w8-vk8-sk1, found reading row 3-60)

- What: plan_attn_rows runs every block of a step unsplit when any block's context is past
  ROWS_MAX_SPLIT (16) chunks of ROWS_CHUNK (512) positions, as such a block already ran alone.
  test_vk_model part 6c: slot 1's 32-row block at 1,100 positions (18 chunks of 64 under
  DAVROS_VK_ROWS_SPLIT=64,64) beside slot 0's at 300 (5 chunks), position 1,099 against the CPU.
- Why: the step's chunk count was the largest any block of at most 16 chunks needed, and a block
  past 16 did not raise it, so beside a block that split the long one ran the short one's count and
  its attention dropped every position past those chunks: a server step holding two prompts' chunks,
  one past 8,192 positions and one at 1,024 to 8,192, gave the longer prompt wrong KV and a wrong
  reply. Part 6c reads relative L2 0.37 on master's vk_model.c (UHD 630; 0.37 and 0.83 on the RTX
  3070 Ti, SmolLM2-135M and 1.7B) and 1.05e-4 with the fix (1.2-1.3e-3 on the RTX 3070 Ti and T4,
  under the 1e-2 bound for cooperative-matrix devices).
- Affected: src/gpu/vk_model.c, tests/test_vk_model.c.

### 2026-12-07: e2e_models' draft and steering checks hold with SmolLM2-1.7B (wip/w8-api8c-370, row 3-70)

- What: tests/e2e_models.sh section 1c' drafts on "The sea is" and needs 8 of 24 tokens accepted;
  a new check sends the old raw instruction and wants a 200 with text, or a 200 with 0 tokens,
  "stop" and nothing drafted, the same with drafts on and off. The steering check takes the
  smallest scale of 8, 32 and 128 that changes the primary's text and compares there.
- Why: both failures were the test's assumptions. SmolLM2-1.7B answers "Write a short note about
  the sea." with its end token first, so nothing drafted; a seed-7 unit control vector at scale
  8 leaves its text (width 2048) as it was, served and primary alike, and changes it at 32.
- Tests: arnold, both pairs (SmolLM2-1.7B 31/0, Qwen3-0.6B 32/0); with the served model's draft
  planted out, or the request's vector dropped, each check fails on both pairs.

### 2026-12-06: a build without AVX2 warns nothing (wip/w8-cpuk7, ROADMAP 4.1, row 4-30)

- What: isolate.c's px_device_driver() bounds the driver name to 200 characters before
  " (isolated)"; image_load.c's pragma block around stb_image_resize2.h also ignores
  -Wpedantic and -Woverflow (its SSE2 constant tables, lines 1468-1482, which an AVX2 build
  never compiles).
- Why: gcc -march=x86-64 warned where the matrix's -march=native builds never look: gcc 16
  three times, gcc 13 twice (-Woverflow at 1482, which gcc 16 does not report).
- Checked: MARCH_NATIVE=-march=x86-64 release, 0 warnings with gcc 16.2.1 and clang 22.1.8
  (arnold) and gcc 13.3 and clang 18.1.3 (c7i, Ubuntu 24.04). The matrix line for the lead is in
  the w8-cpuk report (r430-matrix-line.txt).
- Affected: src/backend/isolate.c, src/multimodal/image_load.c.

### 2026-12-06: the Q4_K x8 repack gives back its file pages (wip/w8-cpuk7, ROADMAP 5.15, row 5-149)

- What: LOAD_PROJ_T (core/gguf_loader.c) records each Q4_K projection the x8 kernel takes (AVX2,
  rows % 8, columns % 256) on the deferred-repack list the Q8_0 16-row form uses, the slot left
  as GGUF rows; `x8_realize()`, before step 5 of the main loader, repacks them with `x8_repack()`,
  which drops each tensor's file pages (release_converted) once its copy is made. Where the
  copies need more than R16_ROOM_SHARE (80%) of the memory the process may still take, every
  projection stays GGUF rows (the row kernel reads them; one line says so).
- Why: the x8 copies were malloc'd beside the mapping and the file's pages stayed resident:
  Gemma 4 31B Q4_K_M (17.1 GiB file) held RssAnon 18.6 + RssFile 17.1 GiB (review w8-models8-5).
- Not done, on the lead's ruling: no KV-context test for x8 as the 16-row form has. Master
  always repacked; the rows path's larger context comes from the KV sizer counting the model's
  own resident file pages as free room (a row of its own). The x8 copies are still made at the
  end of the load, not deferred under --device as the 16-row form is: placement probes and
  --expert-stream's pinning see the same slots as on master.
- Checked: test_gguf_loader_checks test_q4k_x8_releases_file_pages (Linux: pagemap present bits
  of a written 4-projection Q4_K file through load_gguf_model): 0 file pages resident after the
  load; with the release removed 32 stay and it fails; at a room of 150000 bytes the
  projections stay GGUF rows, and with the room test removed that case fails. On arnold, the
  31B (m31.sh, one CLI run, 10 threads): VmHWM 37.2 GB to 23.6 GB (RssFile 17.65 to 4.02 GB,
  RssAnon 19.57 both), major faults 6358 to 5, the same "Paris", 355 projections x8 both,
  context 6126 and 6122 tokens.
- Other load-time copies (checked, not changed): the I2_S repack, the Q8_0 16-row form, the BF16
  head and embedding copies, AWQ/GPTQ parts, FP8 and NVFP4 F16 copies already release; IQ and
  F16/BF16 projections are zero-copy. Not released: F32 dequant fallbacks (LOAD_PROJ_T,
  tensor_typed), DeepSeek-V2's shared-expert heap copies (DS_LOAD_SHEXP_HEAP), the F32 router,
  embedding and encoder decodes, and hf_config's permuted Q/K, F32 norms, stacked experts and
  MXFP4 repacks of safetensors shards.
- Affected: src/core/gguf_loader.c, tests/test_gguf_loader_checks.c, CHANGELOG.md.

### 2026-12-06: mapped_file_release on FreeBSD and illumos (wip/w8-cpuk7, ROADMAP 5.15, ahead of row 5-149)

- What: mapped_file_release (memory/mapped_file.c) drops a converted tensor's file pages with
  msync(MS_INVALIDATE) on FreeBSD and illumos; Linux keeps MADV_DONTNEED; macOS, OpenBSD,
  NetBSD and Windows keep the pages (a `shortcut:` comment: no host to measure the call there).
- Why: it was Linux-only, so every release (I2_S, Q8_0 R16, embeddings, AWQ/GPTQ/FP8) was a
  no-op elsewhere. FreeBSD's MADV_DONTNEED leaves the pages mapped: probe on nuc (FreeBSD 15.1),
  64 MiB private read-only mapping, RSS 69 MB after madvise and posix_madvise, 3.5 MB after
  msync(MS_INVALIDATE), bytes unchanged; on lixi (illumos) all three drop it (68 to 2.4 MB). On
  anonymous memory MS_INVALIDATE changes no page on either. Every mapping mapped_file_open makes
  is PROT_READ, so no page holds a change for MS_INVALIDATE to discard.
- Checked: test_startup_paths' test_release_drops_rss (8 MiB file, RSS before and after):
  arnold 22552 to 14388 KiB, nuc 30860 to 22652, lixi 13408 to 5216; with the msync removed nuc
  and lixi keep it and the test fails.
- Affected: src/memory/mapped_file.c, include/memory/mapped_file.h, tests/test_startup_paths.c.
### 2026-12-06: disk checkpoint writes in a writer child; lookups no longer wait behind them (wip/w8-kv-writer, ROADMAP 3.9, row 3-68)

- What: the kvstore server keeps the index and answers every call; a second static child of
  the app, `KVSTORE_WRITER` ("kvstore-writer", `kvstore_writer_main`), does the writes. A put
  splits in three (`kv_disk_put_prepare` makes room and names the file on the server,
  `kv_disk_write` writes it whole and renames it on the writer, `kv_disk_put_finish` rescans
  and evicts on the server); `kv_disk_put` is the three in a row. The server finds the writer
  by name (`writer_find`, `xtc_reg_get`) and monitors it; a write handed over is a
  `KvPending` and counts as held (`pending_held`), so `worth_writing` skips a second put of
  the same prompt. The `'C'` shutdown ask is answered once no write is pending (`KvAsk`,
  `pending_settled`), and the drain's stop waits for the writes too.
- Why: the server did each write in its own proc, so a lookup (`'L'`, an `xtc_svr_call` from
  the engine's fetch proc) queued behind every write cast in its mailbox: 1.07 s p50, 6.3 s
  max with 428 MB queued under 3-62's demotes (probe3), and TTFT p50 1.69 -> 2.10 s at c4.
- Supervision (lead ruling 2026-12-06 13:55Z): the writer is a TRANSIENT child of the app
  beside "kvstore", in `app_prepare` (http_server.c) and `cli_app_run` (cli_app.c), so its
  restart is the supervisor's (counted by `xtc_sup_child_restarts`, within the root's budget).
  The server's monitor on it turns its DOWN into drops for what it held (`write_drops`); a
  writer whose server died frees the write itself (`write_one`, `XTC_E_INVAL`), since a killed
  server runs no terminate and its successor starts with no pending list. A write and its
  `'D'` reply are masked together, so a killed writer finishes the write it is in and reports
  it; the server's count stays the disk's. On the drain the writer monitors the server and
  ends after it (the engine's shutdown checkpoints reach the server after the drain starts).
  A `'D'` names its writer and the server takes it only from the writer it monitors, so one
  that arrives after its writer's DOWN (whose drops already freed the write) is ignored.
- Measured (c7i.4xlarge, SmolLM2-1.7B Q8_0, ctx 1024, cold 163 MB checkpoints, 40 s runs, 6
  interleaved rounds after a 2-round A/A, `/scratch/davros/w8-batch2/evidence/3-68-burst-*`):
  c16 lookup max 1256 ms [894-1656] on master cd8dd896 (A/A 1217) vs 27 [26-29]; TTFT p50 3217
  [2987-3635] vs 2376 [2364-2392]; requests 38 both; others' longest gap 418 vs 424 (A/A 421).
  c4 unchanged (the disk keeps up): lookup max 25 vs 26 ms, TTFT p50 1697 vs 1685.
- Tests: test_kv_disk `test_lookup_behind_writes` (four 300 ms writes queued, a lookup under
  150 ms; master's write-in-server planted: 1240 ms) and `test_writer_killed` (killed in a
  write: that write finishes, the queued one is a drop, the supervisor restarts the writer,
  the next put is written; a plant that forgets the dead writer's writes fails it).
- Not done: append-only checkpoint growth (row 3-69), only if a saturated disk still loses
  replies after this.
- Review w8-batch2-5 fixes (2026-12-06): F2, `make_room` no longer removes the checkpoints c
  extends; it counts their bytes as free (`extends_entry`), and `kv_disk_put_finish` (now given
  c) removes them once the write landed, so a lookup during an extension's write loads the old
  prefix. F6, a `'D'` names its write by `KvPending.seq` (assigned from `KvStore.write_seq` in
  the `'W'`), not by address; one naming no pending write is a no-op; the sender check stays
  (xtc_svr callbacks see no sender: libxtc report 39). F5 and the F6 probe as tests
  (`test_writer_protocol`). F1, measured: c16 TPOT p50 149 -> 207 ms (reviewer), 196-201 ms
  with no store at all, so about 10% is the store; 3 drops at `inflight_cap` in 3 of 4 c16
  rounds. Left as rows: F3 (prepare ignores pending writes' bytes: 1.48x `--kv-disk-mb` in a
  probe), F4 (the `'L'` reply's held ignores pending writes), F7 (a full server mailbox ends the
  writer), DST coverage of the store and writer.

### 2026-12-06: an eval fixture can leave its largest rows out (wip/w8-models8c, ROADMAP 1.8; row 1-12)

- What: `limits.outliers` (0 to 7) in a `davros-logprob-vectors/1` fixture: `eval_stats_pass` and
  `eval_case_pass` check the mean and the largest KL without that many rows of largest KL
  (`EvalStats.top_kl` keeps the largest eight, `eval_stats_trimmed`); the top-1 share counts every
  row. eval_cmd.c prints the trimmed numbers; `tools/eval_vectors.py --outliers` writes the key.
  Gemma-3n-E2B-it's fixture sets 2.
- Why: review w8-models8-6 Finding 4. About 0.2% of E2B rows are near ties that flip with any
  rounding change, so a 142-row sample's largest KL has a p99 of 2 to 4.5: no `max_kl` tells a
  rounding change from a bug. Resampled as the fixture is built (6 runs of 24 rows from the
  review's 40 x 512 rows, 50,000 draws), the false-failure rate of a rounding-only change drops
  from 17-25% to 0.06-0.6% with 2 left out.
- Checked: test_eval_vectors 57/57 (the trim planted out: 1 FAIL). arnold E2B Q8_0: the fixture
  PASS (0.00116 / 0.0205 without the 2 largest; 0.0016 / 0.043 over all); stock llama.cpp's
  vectors, which failed `max_kl` at 0.209, PASS with 2 left out (0.0014 / 0.024); no soft-cap
  FAIL (0.127 / 1.65), no sparsity FAIL (3.43 / 12.7).

### 2026-12-06: speculative decoding's verify runs Gemma 4's and 3n's layers (wip/w8-models8c, row 5-158)

- What: `transformer_forward_batch` (the CLI's `--draft-model` verify pass) sends Gemma 4 and
  Gemma 3n (`w->g4`) to `forward_batch_layers`, which runs `transformer_forward_layers` over every
  layer for the one sequence's rows. Its own layer loop ran attention and FFN only, so the
  verifier's logits lacked the per-layer embeddings and `gemma4_layer_tail` (Gemma 4 E2B's
  `--draft-model` text was garbage); spec_decode.c's Gemma 3n refusal goes, as the AltUp streams
  now run there too.
- Caveats: the served path (batch core, `--parallel` 2 or more) drafts through
  `transformer_forward_multi_ex` and was already right; the CLI's verify now prefetches no
  `--kv-offload` rows for these two families (a hint only).
- Checked: gemma4_check asserts `transformer_forward_batch`'s last row matches the scalar
  reference in all four layouts (31B KV heads, 26B-A4B MoE, 3n); planted out, 4 FAIL. arnold,
  E2B Q8_0, greedy 24 tokens: Gemma 4 with `--draft-model` (itself) gives plain generation's
  "The capital of France is **Paris**." (master: "The capital気The capital気..."); Gemma 3n the
  same (master: refused, no output). Served with `--parallel 2 --draft-model`: both models the
  plain text, 3 and 5 draft tokens kept, as on master.

### 2026-12-06: --tensor-type patterns match whole name parts (wip/w8-models8c, ROADMAP 5.11; row 5-146)

- What: quant_mix.c's `qmix_pattern_matches` takes a `--tensor-type` pattern only where it is
  one or more whole dot-separated parts of the tensor's name (`override_for` used `strstr`, so
  `output` also matched every `attn_output`); a pattern's own leading or trailing dot counts as a
  part boundary, so `blk.1.` (the substring idiom) still means layer 1 alone.
  `qmix_override_index` names the first match;
  requant.c's `report_overrides` prints each pattern's tensors after the plan and warns about a
  pattern that took none.
- Caveats: llama-quantize runs `std::regex_search`, so its `output` still takes `attn_output`;
  davros's literal patterns are deliberate (docs/QUANTIZE.md says so).
- Checked: test_trellis's test_override_match (fails with `strstr` planted back: 2 FAIL; with
  the trailing-dot boundary planted out: 1 FAIL);
  `--quantize` of tiny-phimoe F32 with `output=F16`: output.weight F16, every attn_output keeps
  Q4_K_M's Q5_K, the run lists `output.weight (1)`.

### 2026-12-06: Gemma 3n (wip/w8-models8c, ROADMAP 5.9; row 5-104)

- What: `gemma3n` files load (gguf_loader.c: `arch_is_gemma4_layer` sends them through
  `gemma4_config` and Gemma 4's per-layer embeddings; `gemma3n_weights_alloc` and
  `gemma3n_layer_tensors` read AltUp and LAuReL into `TransformerWeights.g3n`, and
  `activation_sparsity_scale` into `ffn_sparsity`). `transformer/gemma3n.c` runs a layer around
  the Gemma 4 attention and FFN: AltUp's predict step on the router's modalities, LAuReL beside
  the attention, the averaged residual, AltUp's correct step and the per-layer embedding into
  streams 1 and up; `gemma3n_streams_begin`/`_end` before the first layer and after the last.
  Both layer loops of forward.c call it. ffn.c's `ffn_sparsify` keeps the gate above mean + k
  std (population std, as transformers). The loader reads `attention.shared_kv_layers` as a u32
  or an F32 (the converter writes 10.0), soft-caps at 30 when the file has no
  `final_logit_softcapping` (llama.cpp's gemma3n.cpp does), and refuses an
  `altup.num_inputs` outside 2 to 8 or an `altup.active_idx` other than 0.
- Caveats: the gaussian top-k's std divides by n as Google's reference and transformers do;
  llama.cpp's gemma3n.cpp divides by n - 1 (0.0034 mean KL on E2B; owner item for an upstream
  report). A layer range (`transformer_forward_layers` from a later layer), speculative
  decoding's verify (`transformer_forward_batch`), `--fit-measure` and the GPU modules refuse
  Gemma 3n.
- Checked: test_gemma3n_matches_reference (the Gemma 4 fixture in the 3n layout against its
  scalar reference, one row, batched and paged, with the soft-cap left to its default); ten
  planted bugs each fail it, as do the std over n - 1 and each refusal planted out
  (`transformer_forward_batch`, a part of the layers, `fit_measure_supported`). A random
  25-layer Gemma3nForCausalLM converted by llama.cpp's converter matches transformers fp32 (KL
  1.6e-6); gemma-3n-E2B-it Q8_0 answers three chat prompts as llama.cpp 7d7f028 does and sits
  at 0.0016 mean KL from llama.cpp with the reference's divisor (its own F32-KV spread 0.0017;
  over 40 x 512 tokens, 0.0034 from transformers fp32, an n - 1 build 0.0033: within the error).
- Open: Gemma 3n's vision and audio towers (the text model only); the GPU path.

### 2026-12-06: Vulkan RoPE computes its own sin and cos (wip/w8-vk8-rope, row 5-145)

- What: rope.comp's rotation angles go through `sin_cos()`: x - j pi/2 in eight pieces of 4
  significant bits (exact products while j < 2^20, |x| < 1.6e6), `precise`, then cephes'
  polynomials on [-pi/4, pi/4]; 1.3e-7 absolute against 3.3e-8 for glibc. test_vk_ops
  test_rope compares rope.comp with rope.c at positions 0 to 300,000, both pair layouts.
- Why: GLSL sin() and cos() are only bounded to 2^-11 inside [-pi, pi] and not at all
  outside it, and Mesa ANV's are that loose: on a UHD 630 they were off by about 5e-5 at
  positions 1 to 32767 and wrong outright by 131071 (0.83; 2.58 at position 300,000).
  SmolLM2-1.7B's logits moved 1.4e-3 from the CPU's at position 37 with a 16-position
  window: layer 7 turned the rotation error in q and k into 12 times its size (random noise
  of that size: 0.4-1.5 times). llvmpipe's and NVIDIA's are accurate. CUDA's rope_kernel
  uses cosf/sinf (accurate without --use_fast_math) and is unchanged.
- Affected: src/gpu/shaders/rope.comp, tests/test_vk_ops.c.

### 2026-12-06: auto serves a model the CPU's parts refuse on the CPU, not a split (wip/w8-place-153, ROADMAP 5.3, row 5-153)

- What: choose_mode (cli/device_setup.c) asks dv_backend_cpu()->supported() before it splits a
  model that does not fit the GPU whole; when the CPU's parts refuse it, gl is 0 and the server
  runs on the CPU alone, with a log line naming the reason. The "no layer fits" line moved into
  choose_mode, so each gl 0 prints one reason.
- Why: the split's first layers run on the CPU's parts, which take dense attention only; for
  Qwen3 (QK-norm) the split failed at open_checked() and the server exited (recheck
  w8-place-5b F7). Qwen3-0.6B Q8_0 on llvmpipe with 0.8 or 1.2 GB free, and on arnold's UHD
  with 1.0 GB, exited; 1.6 GB holds it whole.
- Tests: e2e_gpu_split's QK-norm case (DAVROS_GPU_SPLIT_QKNORM_MODEL, 1.0 GB free on llvmpipe):
  served on the CPU alone; fails with the check planted away.

### 2026-12-04: prompt rows per frame, then chunks overlapped, across --remote-layers stages (wip/w8-api8c, ROADMAP 3.13, row 3-20)

- What: a new frame FORWARD_ROWS (tensor_rpc.h) carries 1 to 64 prompt rows; a worker that takes
  them says so in `RpcInfo.caps` (was `reserved1`) and runs the rows batched through
  `transformer_forward_layers`. `dist_prefill()` (distributed/dist_prefill.c, new) is the
  coordinator's chunked prefill under a plan: the local ranges batched, each remote range one
  frame per chunk, the head on the last row; `generate.c`'s `prefill_remote()` calls it. With one
  remote range it pipelines: while the worker runs chunk c, the coordinator runs chunk c + 1's
  layers below the range, reads c's reply, sends c + 1, and runs c's layers above. One frame is in
  flight at a time, so no duplex socket I/O and no deadlock; a reply waits unread while the
  coordinator runs the next chunk's lower layers. The first two chunks run alone (4 rows, then as
  sized), so every side has two sizes before the pipeline (review w8-api8c-3 F12: the worker's
  side is measured in the pipeline only when the coordinator waits, never when the coordinator
  is the slower host); then distributed/chunk_cost.c sizes each chunk from three sides' fitted
  costs, t = w + k r (w one
  pass over the side's weights, r a row's compute; the slope between the newest point and the
  held one furthest from it in rows, w from the newest): the coordinator's lower layers of the
  next chunk and upper layers of this one together, and the worker's from the reply's flight
  only when the coordinator waited for it. A frame aims at 2 s, or at up to 2 w where w is most
  of that, never over 5 s (half the worker's 10 s TCP user timeout for an unread reply), at
  least a quarter budget of rows beyond w, at most 4 times the chunk before (reviews w8-api8c-1
  F2, w8-api8c-2 F1, w8-api8c-3 F6: sizing by t / k settles at (budget - w) / r, one row on a
  one-thread 7B coordinator). When the side that sets the size would take k again and cannot
  read a slope from it (none yet, or k under 4 with all 6 held points at k), the next chunk takes
  k + ceil(k / 3) rows, if the slower host's chunk of them stays under 1.5 caps, estimated from
  each side's newest chunk plus its slope per added row (its newest time scaled when it has no
  slope) (review w8-api8c-3 F11: a first chunk 1.7x slow put the slope too high and held 61 of
  62 chunks at one row; a 4-row chunk that fills the budget never read a slope; review
  w8-api8c-4 F13: scaling the newest time counts a weight pass again per k rows, so a one-row
  chunk of 3.75 s or more never took two). Every wait on the other host
  (the worker's --client-timeout for
  the next frame, its TCP user timeout, the reply deadlines, which start after the compute)
  stays under that cap. Plans with several remote ranges run the chunks one after another.
- Why: one FORWARD per prompt row cost one round trip and one pass over the worker's weights per
  token. Measured on two c7i.4xlarge (Llama-3.2-1B Q8_0 split 8/8, 6 interleaved rounds, TTFT
  medians, fixed 64-row chunks, back-to-back requests): 512 tokens 10543 ms one row a frame,
  509 ms rows per frame, 293 ms pipelined;
  2048 tokens 44218 / 2463 / 1287 ms. One host alone: 438 / 2100 ms.
- Compatibility: an older worker (caps 0) gets one-row frames. A worker that answers a
  FORWARD_ROWS with an ERROR keeps its connection and gets one-row frames from then on. A
  transport failure (a worker dropped an idle connection, a lost link) closes the connection;
  prefill_remote runs one row as a FORWARD, which reconnects and replays, then the rest by frames
  (review F1). The caps bit is read only from a handshake that succeeded (F3). A cancel during
  the prompt waits for the chunk the worker is running. Recurrent
  models (Mamba, Qwen3.5, Nemotron-H) and Echo-with-logprobs requests keep one row a frame.
- Tests: test_tensor_rpc test_rows_prefill (two chained workers see every row in order),
  test_rows_fallback, test_rows_drop, test_rows_pipelined_stop (a caller that stops after the
  second chunk leaves the third's reply read), test_rows_after_busy (Busy at the first handshake,
  then frames), test_rows_sized_by_time (a 100 ms/row worker gets ~2 s chunks),
  test_rows_fixed_plus_per_row (simulated hosts whose chunk costs w + k r through the real
  sizing: review 3's g and s coordinators and a weight-bound worker keep 8 rows a chunk or more
  and run 4.6-6x faster than one-row frames with every frame under 5 s; the t / k rule planted
  ratchets them to 1-2 rows).
  e2e_remote_layers: a 190-row prompt's greedy text equals the one-row path's and the run
  without the plan; after an idle drop, one row reconnects and the rest goes by frames; a slow
  coordinator (one CPU beside 47 busy loops) keeps every chunk's flight under 8 s, no chunk
  under a quarter of the one before, at most rows / 4 chunks, and the prompt at least twice as
  fast as by one-row frames on the same pinned CPU (the old sizing, by the step's time over the
  wrong chunk, swung 1 and 64 rows and ran 9.8 s).

### 2026-12-06: e2e_models' served exclusive jobs check reads a text with a newline (wip/w8-api8c-363, row 3-63)

- What: tests/e2e_models.sh section 1d's cmpl() prints the completion's text JSON-quoted, so the
  status|text|best_of.n|echoed line stays one line.
- Why: with SmolLM2-1.7B as the second model the greedy text is " Paris.\nThe capital of France
  is"; `IFS='|' read` stopped at the newline, so best_of.n read empty and the check failed
  though the reply carried "best_of":{"n":2,...} (the raw reply captured on arnold). Review
  w8-batch2-3 saw it on meh; the matrix's Qwen3-0.6B answers on one line.
- Tests: arnold, the 1.7B second: 1d passes (28 passed; the old line fails it, 27 passed); the
  matrix pair (SmolLM2-135M + Qwen3-0.6B) 31/31. Not this row: with the 1.7B second, "served
  draft model" (accepted 0 -> 0) and "served steering" (plain equals steered) still fail.

### 2026-12-05: disk KV checkpoints read and written off the device thread (wip/w8-kvstore-off, ROADMAP 3.15, row 3-24)

- What: a paged batched job that may load a checkpoint leaves the batch core at admission
  (`fetch_leaves`, `batch_core_take_fetch`); the engine reads it on a proc of its own
  (`start_fetches`, `fetch_main`: `kvstore_fetch`), the read comes back through
  `EngineShared.kv_loaded` and `ENGINE_KV_LOADED`, and the engine adds the job back
  (`drain_loaded`, `batch_core_readd`); its slot only copies the rows in (`kvstore_place`).
  The write side casts every checkpoint and the kvstore server decides whether it adds enough to
  write (`worth_writing`); the device thread's `'C'` call is gone. The `'L'` reply carries the
  longest prefix held (`KvLoadRep.held`), so a loaded prompt skips its checkpoint copy
  (`kvstore_worth`).
- Measured (c7i, SmolLM2-135M f16, 6082-token checkpoint, 2 streams, 4 interleaved rounds,
  `/scratch/davros/w8-batch2/evidence/3-24-tpot-final.txt`): the streams' longest gap during
  the load 1298-1306 ms on master 67fff265, 144-149 ms on the branch (51 ms committing 380
  pool blocks, 53 ms copying 276 MB); stream TPOT p50 6.1-6.3 ms on both.
- Why: both sides made an `xtc_svr_call` to the kvstore proc on the device thread at the
  boundary, so every other slot's next step waited for the disk.
- Restart: jobs out for reads go back without them before `batch_core_reset`; a read that comes
  back to no job is freed. Shutdown waits for reads out.
- Review w8-batch2-3 fixes (2026-12-06):
  - F2: a `KV_DISK_SHUTDOWN` put asks the server first again (the `'C'` call, `held_prefix`),
    so the shutdown pass skips chains on disk and waits for earlier puts instead of filling
    `inflight_cap` with copies the server would skip. `DAVROS_TEST_KV_INFLIGHT_MB`; e2e 11c.
  - F3: read buffers count against `KvStore.read_cap` (`KVSTORE_READ_CAP` 1 GiB,
    `kvstore_read_reserve`, `BatchCoreFetch.charge`, `batch_core_fetch_reserve`) from the read's
    start until its job starts or ends; `start_fetches` starts reads oldest first while they fit,
    the rest wait on `Engine.fetch_wait` (retried every iteration, 1 ms poll while any wait).
    `DAVROS_TEST_KV_READ_MB`; e2e 4c (8 loads at --parallel 8: peak RSS growth +407 MB capped
    at one read, +580 MB with the default cap, one read 203 MB); DST fake core caps 2 reads.
  - Re-measured after the fixes (c7i, `evidence/3-24-tpot-7c7edd91.txt`, master 1a13264a, A/A
    1326-1331 ms both sides, 6 interleaved rounds): longest gap 1320-1331 ms on master, 160-169
    ms on the branch; stream TPOT p50 6.9-7.6 ms on both.
  - F1: the `'L'` reply's `held` is taken after the load, so a checkpoint the load dropped as
    corrupt is rewritten by that request (e2e 5b). The window where the held copy is evicted
    between the read and the skip is a `shortcut:` at `prompt_checkpoint`.
- Tests: `e2e_kv_disk.sh` 4b (`DAVROS_TEST_KV_LOAD_MS`, injection point `davros.kvstore.load`);
  DST fake core reads in half the runs (`load_run`), planted bug 15 `DST_BUG_LOAD_DROPPED`,
  caught by I1.

### 2026-12-05: auto sizes a GPU part as the device stores it (wip/w8-place-137, ROADMAP 5.4, row 5-135)

- What: the Vulkan module counts its parts (`vk_model_fixed_bytes`, gpu/vk_model.c, the
  backend's `part_fixed_bytes`, an op since ABI 12, so no ABI change): every buffer
  `vk_model_create_split` makes but the KV, the projections at their stored layout (the
  `dv_q8_0_source_type()` types as Q8_0, Q6_K split, ternary rows, trellis by `tr_layout`), the
  classifier at its own type (Q8_0, Q6_K or Q4_K as stored, else F16), the experts, the step and
  attention scratch for `rows` rows and the context, and on a host-memory device the readbacks.
  `device_part_bytes()` (cli/device_setup.c) takes the backend's count, else the file's share
  (and an F16 head only on a part with the last layer and not the first); the per-type table it
  used before is gone. `device_part_room()` gives the room such a part may take: free memory less
  512 MiB for a counted part on a device with its own memory, else 85%; `gpu_layers_fit`,
  `build_parts` and device_multi.c's `size_rooms` use it. `--isolate-engine` forwards the count
  to the device process (`ISO_FIXED_BYTES`; its HELLO says whether the module has the op).
- Why: review w8-cpuk-4 F3 (the file share is 2.5 to 4.8 times low for IQ and low K-quant
  models, which a GPU widens to Q8_0) and review w8-place-5: a Vulkan part's scratch was not
  counted (F2: Qwen3-0.6B Q8_0 at 512 rows counted 0.78 GB, held 1.02), its head was priced as
  F16 (F1), a whole-model share counted the head twice (F3), a third per-type table would drift
  from the modules (F5), and 15% on top of an exact count halved Qwen3-30B-A3B's context on an L4
  (F4).
- Measured (arnold, test_vk_model `part_count_check`): the count equals the part's own bytes
  less its KV to the byte, on the UHD 630 and llvmpipe, for Qwen3-0.6B Q8_0, SmolLM2-1.7B
  Q4_K_M (Q6_K head), Qwen2.5-0.5B Q4_0, SmolLM2-1.7B IQ2_XS, TinyMixtral (MoE) and BitNet 2B
  (ternary), each whole and its back half at 512 rows, at 1024 positions and at 16 rows.
- F4 by arithmetic (CUDA's counts from the review, free memory 8.07, 14.9 and 22.5 GB): only
  Qwen3-30B-A3B Q4_K_M on an L4 moves, 2048 -> 16384 positions at `--parallel 1` and 512 -> 4096
  at 4 (master: 4096 and 1024); nothing else changes on an RTX 3070 Ti, a T4 or an L4. A
  host-memory device keeps 85%, so arnold's UHD and llvmpipe contexts do not change.
- Left as it was: `prefill_graph_past` still takes the file's bytes (the OpenVINO graphs hold
  the file's types). The GQA split-K partials that `--gpu-attention gqa` adds after the part
  exists are not counted (`vk_model_set_attention` takes them from what is left and keeps head
  attention without room).
- Tests: test_vk_model `part_count_check` (exact on a device without integer dots; within the
  8-bit codes' bytes on one with them); test_placement `test_part_bytes` (the count first, the
  share's head rule, the room rule); e2e_gpu_split's IQ case (DAVROS_GPU_SPLIT_IQ_MODEL), its
  split-cache case at 350 MB free (a part's count holds its 100 MB logits readback at 512 rows on
  a host-memory device, so 200 MB fit no layer).

### 2026-12-06: GPU 8-bit KV scales floor at 2^-14 (wip/w8-vk8-tok, row 5-152)

- What: kv_store.comp's quant32 and cu_kernels.cu's q8_block raise a 32-block scale below
  f16's smallest normal to 2^-14, codes taken against it; test_vk_ops test_kv_q8 checks the
  store block by block against f64 round-half-even, and attn / attn_gqa over it against an
  f64 attention.
- Why: Mesa ANV stores f16 subnormal scales as 0, zeroing every block with amax < 7.8e-3
  (found by test_kv_q8 on the UHD 630; NVIDIA keeps subnormals, coarsely). The floor needs no
  reader change and leaves normal blocks bit for bit; DenormPreserve for every pipeline was
  the alternative. The F16 cache's own subnormal elements flush the same way on ANV (left to
  its own row).
- Affected: src/gpu/shaders/kv_store.comp, src/cuda/cu_kernels.cu, tests/test_vk_ops.c.

### 2026-12-06: test_vk_model on the model's own tokens; 8-bit KV by median (wip/w8-vk8-tok, row 2, row 5-144)

- What: test_vk_model's prompt_tokens() encodes a fixed sentence in the model's tokenizer (BOS
  where it adds one); part 13 compares the median per-position KL over 8 sequences x 40
  positions (2x CPU i8 + 1e-4) and the total argmax agreement (CPU's less 5%).
- Why: SmolLM2's hardcoded ids were junk on other vocabularies. Row 5-144 (the GPU 8-bit KV
  "2x" at positions 1-5 on Qwen2.5-0.5B) closed as no defect: over 40 wikitext chunks of 512
  the GPU's per-32 cache's KL is 0.73x the CPU's; one prompt's position 1 had decided the old
  mean check, whose false-failure rate is 7.7-13% against 0.0-0.1% for the median over 8
  sequences. The CPU's per-row cache being the worse one is row 5-150.
- Affected: tests/test_vk_model.c.

### 2026-12-05: the BF16 classifier gives a row the same logits alone and batched (wip/w8-batch-inv-gpu, ROADMAP 3.18, row 3-59)

- What: transformer_forward's BF16 head (an F16, BF16 or F32 head, or a tied embedding in a type
  with no quantized head kernel, as SmolLM2's Q5_0 table in a "Q4_K" file whose dim 576 is not
  a multiple of 256) runs parallel_matmul_bf16_tokens at one token, the batched head's kernel,
  in place of parallel_matmul_bf16. In that kernel one token takes matmul_bf16_one_task: four
  rows side by side, each summed in the token task's order (AVX-512: a 16-lane chain and
  reduce_add; AVX2: an 8-lane chain and its horizontal add; then the scalar tail), with the
  next group's rows prefetched. test_forward_batch's test_bf16_head_one_row_matches_batch and
  a case in test_batched_matmul's test_bf16_batch_matches_single hold the bits.
- Why: e2e_batch_invariance's logprob compare (3-27's GPU legs) found 8 of 8 replies' logprobs
  moving mixed vs alone on 9 of 12 weight types on a c7i, every family: each has a BF16 head
  copy, and parallel_matmul_bf16 sums a row in four chains. 76f01724 left this classifier case
  open (its CHANGELOG entry said so).
- Alternatives measured (c7i, bench_pp, A/A then 6 interleaved rounds): the one-row tile
  (tn_gemv_tiled_f16) with the batched head on tn_matmul_bf16w_batch halved batched decode
  below 8 rows (SmolLM2-135M F16 401 to 199 tok/s at --batch 4); the token task at one token
  cost 6-10% of one-row decode (its four accumulators all on the one token).
- Speed: one-row tg128 SmolLM2-135M F16 +4.4% (1 thread), +2.9% (8); Q4_K +7.7%, +5.7%;
  Qwen2.5-7B Q8_0 with an F16 head, 8 threads, tg64 +4.7%; batched decode unchanged.
- Deferred: row 3-61, the F16/BF16 projections' one-row kernel where no tile matches tn_vec_dot
  (scalar, RVV, x86 below AVX2); the e2e marks those legs [KNOWN] 3-61, by the file's tensor
  types.

### 2026-12-06: a Ctrl-C stops a CLI prefill within a layer (wip/w8-xtc8h, ROADMAP 2.8, row 2-32)

- What: SpecBatchScratch.abort (spec_scratch.h), a caller's stop flag that
  transformer_forward_layers checks before each layer (TN_ERR_INVALID_ARGS once set; the rows'
  KV holds the earlier layers only). prefill_chunked sets it from gp->abort and ends the session
  cancelled when a chunk stops; perplexity's batch sets it from opt->abort.
- Why: the cancel was seen only between 128-row prefill chunks. One chunk at --threads 1 takes
  5-6 s on meh (Xeon E5-2697 v2, AVX only), so e2e_cli_cancel's 2 s bound failed there 10/10.
- Server: batch_core leaves the flag NULL. A step mixes requests, and one request's cancel must
  not fail the others' rows; no server path cancels inside a step (job->abort is checked between
  steps). Only the CLI sets gp->abort (cli_app.c), so generate_ex from the server is unchanged.
- Partial KV: a stopped chunk's rows have K/V for some layers only. The session ends cancelled,
  and the prefix cache records a position only when gen_session_consume takes its row, which a
  stopped chunk never reaches, so the next prompt recomputes those positions.
- Test: test_forward_batch, a set flag ends the pass before the head. meh e2e_cli_cancel: prefill
  cancel 111-330 ms (10/10), master 5.3-6.3 s (10/10 over 2 s); --perplexity 111-214 ms, master
  2.0-2.6 s.

### 2026-12-06: GQA split-K chunks by each row's own context (wip/w8-place-141, row 5-141)

- What: attn_gqa.comp takes chunk 0 as "the row's own": the smallest multiple of 128 positions that
  keeps the row's context within 32 chunks; vk_model.c's auto split runs as many chunks as the
  widest row needs (a row's chunks past its own write empty records). `VkModel.attn_chunk`, sized
  from the part's max_seq, is gone. DAVROS_VK_ATTN_SPLIT (tuning) is as it was.
- Why: review w8-place-5 N1. The chunk followed max_seq, which `--placement auto` fits to free
  memory, so two starts with different free memory summed a row's attention in different chunks:
  test_vk_model part 16 (parts of 4096 and 8192 positions, 300 tokens, GQA) gave different bits on
  arnold's UHD 630 for SmolLM2-135M and Qwen3-0.6B Q8_0 before, the same bits after. A kernel
  choice depends only on (device, weight type, rows), never on free memory.
- Unchanged: up to 4096 positions a row's chunks are 128 positions, as before for any part of up to
  4096 positions.
- Tests: test_vk_model part 16 (fails on the base: "bits differ"); test_vk_ops 439/439 on the UHD.

### 2026-12-06: eval fixtures render the reference's strftime_now day (wip/w8-cpuk6, ROADMAP 1.8, row 1-08)

- What: a fixture's optional "now" (YYYY-MM-DD, UTC) is the day the reference's chat template
  rendered; eval_vectors_load reads it (eval_parse_day), --eval-vectors passes it as
  GenerationParams.template_now, which gen_session gives to both render paths
  (ChatTemplateInput.now, chat_template_apply_at). A case whose prompt ids differ from the
  fixture's is failed and not scored, with a line naming both ids. tools/eval_vectors.py runs
  llama-server with TZ=UTC and writes "now". The Llama-3.2-1B, gpt-oss-20b, Granite 3.3 2B and
  SmolLM3 fixtures got the days their tokens render (2026-11-29, 2026-11-29, 2026-12-03,
  2026-12-03; decoded through /detokenize), re-recording nothing.
- Why: check-eval's Llama-3.2-1B fixture failed from the day after it was recorded: token 19 of
  its chat prompts is the day of "Today Date: 29 Nov 2026"; davros rendered the current day.
- Tests: test_eval_vectors (the date parser and the loader's now), test_chat_template (now
  reaches strftime_now in UTC), tests/e2e_eval_now.sh (the Llama-3.2-1B fixture passes as
  recorded, fails on its chat prompts with now a day later, warns without now).
- Not done: llama-server has no way to pin strftime_now's day, so eval_vectors.py records the
  day it ran rather than choosing one.

### 2026-12-05: Gemma 4 26B-A4B's routed experts (wip/w8-models8c, ROADMAP 5.9; row 5-103 part 2)

- What: a `gemma4` file with experts loads (`gemma4_moe_layer`, the gemma4 case of
  `generic_moe_config`: softmax top-k renormalized, every layer routed) and its layers run
  `gemma4_moe_ffn` (transformer/gemma4.c) instead of moe_ffn.c: the layer's dense GeGLU FFN
  (then `post_ffw_norm_1`) and its routed experts (input `pre_ffw_norm_2`, router on
  rms(x) * `ffn_gate_inp.scale` / sqrt(dim), each weight times `ffn_down_exps.scale[e]`, GELU
  experts on the fused executor, then `post_ffw_norm_2`), summed, then `post_ffw_norm` and the
  residual, as llama.cpp's gemma4.cpp. `load_routed_experts` reads a fused `ffn_gate_up_exps`
  (expert e's gate rows, then its up rows). The fused executor gains GELU (act_type 2).
  `gemma4_moe_ffn` counts each pick for the expert utilisation summary
  (`moe_expert_count_hit`). `--expert-stream`, `--imatrix-collect`, `--fit`
  (`fit_items_build`) and `--fit-measure` (`fit_measure_supported`: the layers do not take the
  fixed routing) refuse these layers; the GPU modules refuse every Gemma 4 model already
  (`w->g4`).
- Checked: the Gemma 4 fixture in the 26B-A4B layout against its scalar reference (one row,
  batched, paged), six planted bugs each failing it; a random Gemma4ForCausalLM with experts
  converted by llama.cpp's converter matches transformers fp32 (KL 1.5e-6, top-1 48/48); the
  real UD-Q4_K_M file answers chat prompts as llama.cpp does (w8-models8 report).
- Open: the experts through `--expert-stream`, `--imatrix-collect`, `--fit` and
  `--fit-measure` (fixed routing in `gemma4_moe_ffn`, `ffn_gate_up_exps` in fit's items and
  `slot_of`); the GPU path. The real file needs the mapped file plus under 2 GB.

### 2026-12-05: Gemma 4 31B, per-layer KV heads and V from K (wip/w8-models8c, ROADMAP 5.9; row 5-103 part 1)

- What: a `gemma4` file whose `attention.head_count_kv` is an array loads when the sliding
  layers share one count and the global layers another (`gemma4_kv_heads`): `n_kv_heads` is the
  sliding count, `Config.kv_heads_global` the global one, and `config_layer_kv_heads()` gives a
  layer's own. The Qwen3 wide-head attention takes each layer's count for its projections, norms,
  RoPE and grouping; every KV buffer (the wide-head cache, the batch core's pool, the KV budget)
  keeps `n_kv_heads` heads of the widest head's width on every layer, 2.2x what 31B's layers use
  (16 x 512 per layer against 16 x 256 sliding and 4 x 512 global; 3840 against 1760 KiB a
  token in F32). A
  global layer without `attn_v` copies K's projection into V before K's norm, as llama.cpp's
  gemma4.cpp. The GPU modules refuse `kv_heads_global` and a layer without `wv`.
- Checked: test_gguf_loader_checks' Gemma 4 fixture in the 31B layout (2 KV heads sliding, 1
  global, no `attn_v` there) against its scalar reference, one row, batched and paged; five
  planted bugs each fail it. The real-file check is in the w8-models8 report.
- Open: sizing each layer's cache by its own heads and head width (row 5-148): on a 64 GB host
  31B gets about 6k tokens of F32 KV by default. The Q4_K x8 repack keeps the file's pages
  resident beside its copies, so the Q4_K_M needs about 36 GB (row 5-149).

### 2026-12-05: CPU attention at long contexts: prompt blocks by query count, grouped GQA decode (wip/w8-cpuk4, ROADMAP 1.9 / 3.2, row 1-07)

- What: rows_read_tiled (transformer/attention.c) sizes a prompt block by query vectors
  (ROWS_TILE_QUERIES 96; the block's scratch at most 16 MiB a thread and 128 MiB a pool) instead
  of a 512 KiB score budget, and with a pool splits rows so the items fill it (rows_tile_even: a
  multiple of the threads, else two a thread, else the most blocks of 8 rows for a head an item
  or 1 row for a whole group an item); the AVX-512 value
  tile walks keys outermost. Decode with GQA runs attn_decode_grouped: scores by (KV head, 256
  keys), softmax per head, values by (KV head, 16 columns), each K and V row read once a group.
  The value tile (math/attn_tile.h) takes a row stride and a column count. Only the generic
  attention path (Llama, Qwen2.5, Mistral, StarCoder2, and Qwen3 1.7B/8B/14B, whose head width is
  dim/n_heads); the other QK-norm models (Qwen3 0.6B/4B/32B, Gemma, Phi), MLA and hybrid models
  are untouched.
- Why: 1-04's frontier sweep had davros behind llama.cpp from 16k (prefill) and 8k (decode) on
  Qwen2.5-7B Q8_0; the profile showed blocks of one row at 16k (each row re-reading the whole
  context) and decode reading each KV row 7 times (one per query head).
- Bits: unchanged; every score is tn_vec_dot's, every output the same tn_vec_saxpy() chain in key
  order. test_forward checks a pooled grouped decode against the serial one bit for bit, with
  and without a sliding window; test_forward_batch checks the block plan on 1 to 192 threads.
- Memory: the prompt scratch is grow-only, per dispatching thread, and outside the KV budget
  (kv_strategy.c). Review w8-cpuk-5 measured 1.4 GiB at 192 threads with a per-thread cap only;
  with the pool cap the branch adds 84 MiB at 8 threads and nothing at 96 or 192 (32k).
- F5 (review w8-cpuk-5b): an 8-row floor on whole-group items made 8k at 96 threads fall back to
  a head an item, 10% below master; the group floor of 1 row gives master's plan there
  (evidence/r107c). 4k at 48 threads stays 3% below master.
- Measured: see the two commits and evidence/r107 (c7i 8488C, 8 threads); end to end at 32k
  prefill 20.2 -> 32.1 tok/s and decode 2.45 -> 4.79 (llama.cpp 26.5 and 3.73 on the same host).
- Not done: softmax's scalar expf (about 30% of a 32k prompt step now); F16 KV (llama.cpp's
  default) would halve the bytes decode reads.

### 2026-12-05: check-dst includes the sim libxtc -isystem (wip/w8-xtc8g, row 4-31)

- What: Makefile DST_XTC_CFLAGS, the xtc-sim pkg-config cflags with -I turned into -isystem,
  for the DST objects (tests/dst/engine.c and DST_XTC_SRCS) that include libxtc's headers.
- Why: libxtc's headers are C11 (xtc_sync.h and xtc_thread.h both typedef xtc_notify_t) and the
  DST builds at -std=c99 -Wpedantic: one warning per compiler in every check-dst build, which
  the definition of done's 0-warnings count now covers. The main build and the CMake DST
  target include libxtc as system headers already.

### 2026-12-05: dense IQ2_XXS and IQ1_S on native CPU kernels (wip/w8-cpuk5, ROADMAP 5.15, row 5-136)

- What: WEIGHT_TYPE_IQ2XXS and WEIGHT_TYPE_IQ1S; the loader keeps such projections zero-copy
  (iq23_weight_type), and they run through parallel_matmul_kq_tokens(), where matmul_iq23.c
  decodes them into its IqBlock form (dec_iq2xxs, dec_iq1s; IQ1_S folds its delta into the weights as
  IQ1_M does) for the row dot (tn_dot_iq23_q8k) and the prompt units. The GPUs and OpenVINO
  convert them to Q8_0 at upload like the other i-quants.
- Why: review w8-cpuk-4 F4: an IQ1_M file's IQ2_XXS attention outputs were F32 copies (384 MiB
  on SmolLM2-1.7B), and IQ2_XXS and IQ1_S files were F32 copies throughout.
- Bits: the dense path's decode and prompt units agree bit for bit (test_kq_matmul); the MoE
  experts keep matmul_iq2xxs.c's dots (another rounding). IQ1_S's fold is exact (8 isum + qsum
  stays below 2^24).
- Measured (c7i, SmolLM2-1.7B i1 files): RssAnon after one answer 982 -> 598 MiB (IQ1_M), 6164
  -> 598 (IQ1_S, IQ2_XXS). Perplexity on 40k bytes of wikitext-2 against llama.cpp 7d7f028:
  IQ1_M 112.9 (llama.cpp 116.6), IQ1_S 574.2 (557.7), IQ2_XXS 2.9e10 (3.0e10: the file is
  degenerate in both).

### 2026-12-05: an evicted served model's heap goes back to the system (wip/w8-evict-trim, row 3-57)

- What: `served_models_collect` calls glibc's `malloc_trim(0)` after it frees retired models
  (`served_free`), on the blocking pool. Elsewhere than glibc nothing changes.
- Why: e2e_models' eviction check failed on a c7i.4xlarge (rss_last 11.44 GB against
  rss_first 2.87 + 3.47 GB). Split per request (`/scratch/davros/w8-batch2/evidence/
  3-57-rss-split-c7i.txt`): RssFile stays at 313 MB and the evicted file is unmapped, but
  RssAnon grows 2.27 to 5.84 GB over 20 alternations of SmolLM2-135M and Llama-3.2-1B Q8_0:
  glibc keeps each freed model's heap in the arena of the blocking-pool thread that loaded it,
  and a 16-vCPU host has more arenas than arnold. `MALLOC_ARENA_MAX=1` keeps it at 2.5 GB, and
  a `malloc_trim(0)` from gdb at the end drops 4.6 to 2.6 GB.
- Measured (c7i, cpus 12-15, 3 interleaved rounds, `evidence/3-57-evict-ab-c7i.txt`):
  rss_last - rss_first +1.18 GB on master cf78fbfd every round, +3 to +6 MB with the trim.
- Test: the check's bound is now a quarter of the larger model's cost, not the whole of it, so
  one leaked load fails it (master's +1.18 GB fails it, the fix passes).
- Not done: the allocator's arena count is left alone (`mallopt(M_ARENA_MAX)` would cost every
  other allocation's contention for this one path).

### 2026-12-05: specialization constants past 8 reach the shader (wip/w8-vk8-spec)

- What: `vk_pipe_new_sg()` (gpu/vk.c) keeps up to `VK_PIPE_MAX_SPEC` (16) specialization
  constants and refuses a pipeline with more, with an error line, instead of keeping the first 8.
  kq_shape_probe drops its "/i2f" candidates. matmul_kq_cm's EPI_BIAS (constant id 8) is set to
  1, the value the shader always ran with. New test-only shader `spec_consts.comp` and
  test_vk_ops's `test_spec_consts`.
- Why: the cap dropped matmul_kq_cm's ninth constant (EPI_BIAS, row 5-122 part 2), so the shader
  always took its default. The probe's "/i2f" candidates (EPI_BIAS 0) were the "/bias" pipelines
  under another name, and test_vk_ops's "epi1 i2f" checks never ran the conversion.
- Bits and speed: unchanged. Every pipeline gets the constants it ran with. The probe's
  surviving candidates are the pipelines it could pick before, and it times half as many under
  EPI 1. The two epilogues give the same bits (the bias read is exact for |dot| < 2^22; one
  16 x 32 by 32 x 16 int8 product from a fresh accumulator is at most 524,288 in size), so
  test_vk_ops's i2f checks pass on the conversion they now run.
- Left for row 5-130's fix (vk8-fix5): the probe choosing between the two epilogues per device,
  with its A/B. The shader comment's "conversion cheaper on a T4" is withdrawn, never measured.
- Areas: `src/gpu/vk.c`, `include/gpu/vk.h`, `src/gpu/vk_model.c`,
  `src/gpu/shaders/matmul_kq_cm.comp`, `src/gpu/shaders/spec_consts.comp`, `tests/test_vk_ops.c`.


### 2026-12-05: --placement auto places encoders (wip/w8-place-enc, ROADMAP 5.13, row 5-90 part 3)

- What: `DvBackendOps.enc_scratch_bytes(e, n)` (backend ABI 19, `DV_ABI_ENC_SCRATCH`) gives an
  encoder pass's device scratch; Vulkan's and CUDA's `ensure_scratch` now count their buffers
  into `scratch_bytes`, so test_enc_device holds the new size functions to the allocation (it
  caught a 12-byte meta in the first draft, copied from a spec written before 3-54).
  `encoder_setup` calls `enc_place` under auto: an explicit `--gpu-layers` keeps the device (a
  warning when the largest pass does not fit); else the CPU when the weights and a
  max(4096, seq_len)-row pass exceed 85% of `device_room`; else a 4 x 128-token probe on each
  side by `placement_pick_stable`, cached under `placement_enc_key`. A device pass that the CPU
  ran (`EncRun.dev_failed`, set by encoder.c's fallback) sends the encoder to the CPU, uncached.
  `--placement single` keeps the encoder on the device.
- Serving metrics: the server seeds every mirrored series (GPU busy and submits, the SIMD pools,
  device threads, parts) from its owner's total once before it serves
  (`MetricsState.mirror_seed`), so the startup probes, the encoder's and the decoder's, do not
  count in /metrics (review w8-place-4 F2; row 5-138 for the decoder's).
- Why: ROADMAP 5.13's open item "`--placement auto` ignores encoders"; parts 1 and 2 (CPU
  fallback on a device failure, scratch given back) are vk8's.
- Deferred: the room check leaves no `auto` object in /v1/config (F8; the decoder's room split
  has the same gap); the probe's CPU passes leave the main thread's encoder buffers at the
  probe's 512 rows (F9, about 20 MB for ModernBERT-base, kept for the process's life); a start
  with no cached decision takes the probe's time first, up to a minute on llvmpipe, unbounded
  (F6); the decoder probe's chained GPU steps still record 10 entries in
  davros_gpu_step_gap_seconds before any request, a libxtc histogram with no reset (review
  w8-place-4b R4, under 5-138; master has it too).
- Tests: test_enc_device step 1a; test_backend_load's ABI 18 module loads without the op;
  e2e_encoders' auto checks (probe and cache, the cache on restart, /metrics at zero before a
  request, DAVROS_TEST_ENC_OOM: the CPU and nothing cached, no room on llvmpipe, llvmpipe loses,
  --placement single); e2e_embeddings with E2E_DEVICE runs its device cases under --placement
  single and checks auto's reported placement.

### 2026-12-05: the step watchdog times a step from the device process that runs it (wip/w8-xtc8f, row 2-31)

- What: EngineShared.device_live_since (engine.h; NULL: always live) gives when the device
  process now running came up (isolate.c dv_isolate_live_since: g_iso.up_at, set when the relay
  publishes a child after its hello and replay; 0 while none runs). oldest_device_work
  (engine.c) takes the later of a job's start and that time, so hang_deadline is
  max(submit, up) + --step-timeout. http_server.c sets the hook where it sets sh->isolated.
- Why: a request queued over a restart was timed from its submit, so on arnold's UHD 630 (a
  2.5 s Vulkan start) a watchdog check fell inside its first step on the new process and killed
  that process: a second restart and a 503 (the fault cases' flake on master and part A).
- Not chosen: sparing a young child (the lead ruled it out: a child that hangs on its first
  step would go unkilled for longer than the limit).
- Test: e2e_isolate_engine restart_window, with two test knobs on a restart only:
  DAVROS_TEST_ISOLATE_START_MS holds the restarted device process back (in its relay, after
  the hello and replay) until that long after the relay started, a target time rather than a
  sleep because the real start varies by seconds on a loaded host, and
  DAVROS_TEST_ISOLATE_FIRST_STEP_MS sleeps in its first step. The case sizes them from the
  device: a plain crash and restart first, whose log gives the cold first step C (isolate.c
  now logs each device process's first step) and the restart time L; then --step-timeout
  T = max(3 s + 4C, 1.5 s + 1.5 L), the process up at death + 1.5 T and its first step 0.75 T
  long, so the old watchdog's check at death + 2T lands 0.25 T before the step ends and the
  deadline from the new process's start 0.25 T after. A fixed 2 s / 3 s pair failed with the
  fix on arnold's UHD 630 (cold first step 0.4-0.8 s at load 14-24), and a START sleep before
  the model load let one planted run of 20 pass when the load took 3 s longer than measured.
  The first knob alone missed the bug: with no child the watchdog rechecks only a timeout
  later, and a CPU first step of a few ms ends between two checks. DST: the hook is NULL.

### 2026-12-04: --isolate-engine overlaps the CPU with the device (wip/w8-xtc8e, row 2-19 part A)

- What: px_begin (backend/isolate.c) sends ISO_BEGIN without waiting for the reply and returns
  a dup of the part's step fence, a pipe the parent makes at part create (both ends, close-on-
  exec, nothing passed to the child). The relay routes ISO_BEGIN replies to their part (by
  handle and seq) and writes the pipe; on a child death it marks every part with a step out and
  writes theirs. px_end takes the reply (or waits on the pipe up to --step-timeout plus slack)
  and checks rc and rows as px_begin used to. The engine's fence path does the rest: its waiter
  proc parks on the pipe, and the device thread plans the next step meanwhile.
- Why: the step ran inside px_begin, so the device thread was blocked for the whole GPU step
  under the flag; that was the 5-9% serving cost the CHANGELOG quotes.
- Watchdog: unchanged. check_hang arms on a pending fence from the device job's start
  (fence_since), so a step stays covered until its fence fires; a dying child's fence fires
  from the relay. engine.c is untouched and the DST (isolate.c stubbed out) needs no new case.
- Seqs: a step's reply matches its part's step_seq, and 0 means no step, so request seqs skip
  0 at the 32-bit wrap (iso_next_seq). A dying relay marks the step it fails by its seq
  (step_dead), so a mark it stores late cannot fail the next child's step.
- Without fence waits (libxtc --with-accel=no, macOS by default) the engine's fence wait has no
  limit, so px_begin returns no fence there and px_end waits for the reply within
  --step-timeout plus slack, as master's px_begin did; the start line says which applies.
- Test: e2e_isolate_engine checks that a device process's steps end on their fence (/metrics
  davros_gpu_fence_waits_total > 0; skipped where the start line says there are no fence
  waits); master's isolate.c fails it. A request across the seq wrap
  (DAVROS_TEST_ISOLATE_SEQ_FROM) is served with no restart. Every fault case unchanged.
- Not this row: on arnold's UHD 630 (Vulkan, load 15-19) the fault cases flake alike on master
  and the branch (x20: child-drop 4/4, child-bad-rows 3/4, child-hang 2/0 failures, master /
  branch): a request submitted while the device process restarts times the new child's start
  against --step-timeout, and the watchdog kills the fresh child.

### 2026-12-04: kTLS for --tls-cert connections (wip/w8-api8c, ROADMAP 3.19, row 3-32)

- What: `conn_tls_accept()` (api/conn_io.c) calls `xtc_tls_enable_ktls()` before the handshake.
  The kernel takes the record layer where it can (tls.ko, AES-GCM or ChaCha20-Poly1305, OpenSSL
  built with kTLS); the receive side too where OpenSSL can (TLS 1.3 needs OpenSSL 3.2).
  Elsewhere, and on backends without kTLS (XTC_E_NOSYS), the connection is user-space TLS as before.
- Why: ROADMAP 3.19's open item; libxtc v2026.11.29 has the call and davros never made it.
- Caveat: the server closes connections with xtc_net_close, which holds off the SIGPIPE a kTLS
  close can raise when the peer is gone (libxtc io_net.c); a raw close(2) would not.
- Tests: e2e_tls: where /proc/net/tls_stat exists, TlsTxSw grows across an HTTPS chat (c7i,
  Ubuntu 24.04, Linux 7.0, OpenSSL 3.0.13: TX on, RX off for TLS 1.3); without the call it does
  not. No throughput measurement: the server's replies are small.

### 2026-12-04: a part's KV by position, DV_ABI_KV_IO (wip/w8-api8c, ROADMAP 3.15 / 5.4, row 3-23 part 1)

- What: backend ABI 17 appends `kv_io_info`, `kv_read` and `kv_write` to
  DvBackendOps: positions [p0, p1) of one slot, every layer the part holds, in a canonical layout
  (per position, per layer, K then V, [kv_head][head_dim]) and the part's own element type
  (DvKvType: F32, F16, or Q8 as an F16 scale then 32 codes); `dv_kv_to_f32` / `dv_kv_from_f32`
  convert. CPU (the F32 cache through kv_row; a quantized CPU cache has none), Vulkan (each head
  region down, reordered on the host from K's [hd/4][pos][4] and the Q8 word and scale layout,
  back up), CUDA ([slot][layer][head][pos][hd] spans by cudaMemcpy; a tensor-parallel group has
  none). isolate.c's proxy and OpenVINO have none (NULL).
- Why: disk checkpoints with `--device` (3-23; the engine side is row 3-56, a device job ordered
  with steps) and moving a live slot between devices when a dense split is re-picked (5-114).
- Tests: test_backend_split test_kv_io: slot 0's prompt KV read from one placement and written
  into slot 1 of another; the next decode step's logits are bit-equal (CPU; Vulkan F16, F32 and
  8-bit on a UHD 630; CUDA F16 and 8-bit on a T4); out-of-range calls refused; test_kv_convert.
  Planted layout bugs (Vulkan K as [pos][hd], Vulkan Q8 K words at V's index, CUDA K from V's
  region) fail it.

### 2026-12-04: a lost GPU device: a retryable 503 and exit 70, or a new device process (wip/w8-vk8-lost, row 5-132)

- What: `DvBackendOps.device_lost(part)` (ABI 16, `DV_ABI_DEVICE_LOST`) says whether
  a failed step's device is lost. Vulkan: `vk_device_lost()` waits for the queue and reads
  `VK_ERROR_DEVICE_LOST` (after an i915 reset ANV's exported fence reads `VK_NOT_READY` but its
  queue answers device lost). CUDA: clear the last error, synchronize, and a device that still
  fails holds a sticky error. batch_core asks it only in `stage_failed()` and a failed
  `stage_collect()` and keeps a sticky flag (`batch_core_device_lost()`). The engine, at that
  core job's DONE, refuses everything with a retryable 503 "The GPU device was lost; retry the
  request" (queued jobs now, running ones through `finish_recovery()`, new ones in
  `on_admit()`), logs the advice, and calls `EngineShared.on_lost`; the server's drains as
  SIGTERM does, and main exits 70. Under `--isolate-engine` the child `_exit(70)`s on a lost
  device (`child_step_failed()`), so the relay's existing restart runs. A module older than
  ABI 16 has no op: its failed step stays a step error (500).
- Why: before, a lost device failed every later request with a 500 until a hand restart.
- Not planned: (a) re-creating the device and its parts in process (300-400 lines, an ABI op,
  DST work, and the core reset still gives every in-flight request a 503); see the 5-132 row.
- Tests: test_engine's lost phase (a CPU part whose step fails and reports lost or not: 503 and
  on_lost, or a 500 and the next request served; device_lost asked only after the failure);
  e2e_gpu_step_fail's lost cases (`DAVROS_TEST_VK_LOST_FILE`: in process 503, the advice, exit
  70; `--isolate-engine` 503 then 200).

### 2026-12-04: a cancelled Vulkan step fails instead of returning unwritten logits (wip/w8-vk8-fence, row 5-131)

- What: `vk_submit_async()` keeps a copy of the step's exported sync_file, and
  `vk_submit_collect()` reads its status (`SYNC_IOC_FILE_INFO`) through `fence_failed()`: a
  negative status fails the step, so `vk_model_forward_end()` returns -1 and the engine logs
  "the device step failed". `vk_test_fail_next_wait()` also covers sync_file contexts, and
  test_vk_model part 11b checks a failed sync_file step fails at end and the next step runs.
- Why: row 5-131's Gemma 3 1B Q8_0 "KL 9.85" on arnold's UHD 630 was not a shader error. With
  integer dots forced (the test forces them; the UHD 630 does not report them accelerated) the
  24-row step took 14.5 s of GPU time when it completed, more on a busier host; i915 cancels a request after 20 s (CONFIG_DRM_I915_REQUEST_TIMEOUT) and resets rcs0, and
  the cancelled fence's sync_file still polls readable. davros took that as success and read
  all-zero logits. Each bad run matches a "Fence expiration time out" / "GPU HANG" line in the
  kernel log; the tile change only shortened the step under the limit (bits are identical at
  both tiles when no reset happens).
- Reach: every sync_file consumer (the gpu-fence waiter, batch_core's earlier parts,
  `dv_parts_begin`, isolate's child, the placement probes, `vk_model_forward`) ends in
  `ops->end`, which reaches `vk_submit_collect`. `DAVROS_TEST_VK_FAIL_FILE` fails the first
  collect that finds the file (it removes it), on either wait path; tests/e2e_gpu_step_fail.sh
  uses it for the 500, the SSE error event, the log line and the next request's 200. The wait offload and CUDA (`collect()` on
  `cudaEventSynchronize`) already failed such a step. A failed step ends its requests with
  `GEN_FINISH_ERROR`: a 500 "Generation failed on the server", not a retryable 503 and no
  engine restart (as for a CUDA error or a dead remote worker; e2e_remote_layers checks that 500).
- Not done: FreeBSD's sync_file (kqueue) is read without its status (no sync_file ioctl
  header there, no FreeBSD GPU host to test). The `vkWaitForFences` paths (no SYNC_FD export,
  `DAVROS_VK_FENCE_WAITER`, `vk_wait_spin`, uploads) see a cancel only when it reset the
  context (`VK_ERROR_DEVICE_LOST`); a cancel without a reset waits as `VK_SUCCESS` on ANV
  (vkhang probe, arnold, 2026-12-04), and Vulkan offers no status to read there. After a reset
  ANV leaves the device lost, so every later step fails until the server restarts; a retryable
  503 and device recovery are a separate row.

### 2026-12-04: IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1_M on native CPU kernels; IQ prompt tiles (wip/w8-cpuk3, ROADMAP 5.15 part 2 of 5-95, row 5-120)

- What: `WEIGHT_TYPE_IQ2XS` (21), `IQ2S` (22), `IQ3XXS` (23), `IQ3S` (24), `IQ1M` (25),
  zero-copy from the mapping. `math/matmul_iq23.c`: per type llama.cpp's
  ggml_vec_dot_<type>_q8_K on Q8K activations: each super-block decoded once (`IqBlock`:
  256 signed bytes, a scale per 16 weights; IQ1_M's delta folded in as 8 g + s and its 1/8
  into the row constant), an exact int32 block sum, a fixed unfused float step per block,
  the row times the type's constant. IQ4_XS decodes into the same block. Prompts
  (`tn_iq23_unit`, from 2 tokens, through `parallel_matmul_kq_tokens`) decode 16 rows once
  and run register tiles over them: AVX-512 VNNI (16 rows in the lanes, vpdpbusd on +128
  weights, the -128 bias from Q8K's bsums), else a 2 x 4 tile on AVX2 or NEON; the C path
  takes the row dots. Every form gives the row dot's bits. IQ4_NL prompts (q8_0_act.c)
  decode 16-row panels to Q8_0 and run the Q8_0 tiles (AMX, VNNI, AVX2, NEON lane, i8mm).
  The grids are exported from core/gguf_quant.c. Loader (`tensor_typed`, `LOAD_PROJ_T`, via
  `iq23_weight_type`), row bytes, fit_measure, MoE experts (moe_experts.c), and the device
  modules' Q8_0 conversion at upload (to_q8_0.h, vk_model.c, cu_model.c's TP slicing).
- Why: ROADMAP 5.15 "native kernels for the IQ types": these loaded as F32 copies (4-8x);
  review w8-cpuk-3 F5: IQ4_XS and IQ4_NL prompts ran 34-61% slower than the F32 copy.
- Not covered: RVV forms (C there); an AMX form of the Q8K unit (the VNNI unit runs on AMX
  CPUs); DAVROS_IQ_VNNI=0 turns the VNNI unit off for an A/B.
- Affected: include/core/weights.h, include/core/gguf_quant.h, include/math/matmul_iq23.h,
  include/math/matmul_kq.h, include/math/kernel_copies.h,
  include/transformer/dense_matmul_dispatch.h, include/backend/to_q8_0.h,
  src/math/matmul_iq23.c, src/math/matmul_kq.c, src/math/kernel_dispatch.c,
  src/math/q8_0_act.c, src/core/gguf_quant.c, src/core/gguf_loader.c, src/gpu/vk_model.c,
  src/cuda/cu_model.c, src/quant/fit_measure.c, src/transformer/moe_experts.c, Makefile,
  CMakeLists.txt, tests/test_kq_matmul.c, tests/test_moe_experts.c.
### 2026-12-04: Gemma 4's tool calls and thinking (wip/w8-api8c, ROADMAP 3.10, row 3-45)

- What: `TOOL_FMT_GEMMA4` (api/tool_calls.c), chosen when the template names `<|tool_call>`. The
  reply splitter takes `<|tool_call>call:N{...}<tool_call|>` and turns Gemma's argument syntax
  (bare keys, strings between `<|"|>` marks, JSON numbers and literals, nested dicts and arrays)
  into JSON; a call that does not parse goes back as content. `tool_choice` required and named
  get a grammar in that syntax that holds each top-level required key, sorted as the template's
  dictsort writes them; values are any Gemma value (llama.cpp's gemma4.cpp constrains none).
  ReasonSplit takes its tags from the template (`reason_split_template_tags`): Gemma 4 thinks
  between `<|channel>thought` and `<channel|>`. A prompt that ends in an open `<|channel>thought`
  (the template opens one after a tool result when thinking is on) starts the reply inside the
  block, as R1's `<think>` does (`think_prompt_open` returns which tag; review w8-api8c-2 F2).
  `<|tool_response>` joins the end-of-turn names (llama.cpp has it). Tool replay does not keep
  Gemma 4 turns.
- Why: review w8-models8-2 N3: davros fell back to the Hermes format and knew only `<think>`, so
  Gemma 4's calls stayed in the text and its thinking in the content.
- Caveats: tool replay off for Gemma 4: its template attaches role:tool results to the assistant
  turn by scanning that turn's tool_calls, which a replayed turn (content only) lacks, so the
  result vanished from the prompt (seen on E2B: "I do not have real-time access"). The reasoning
  budget writes `</think>` and so does nothing for Gemma 4 (not done).
- Tests: test_tool_calls test_gemma4 (content then two calls, nested values, an unterminated
  string and a bare word come back as content), the grammar cases (either tool, the named one
  only, a missing required key refused, a reasoning block then parallel calls), detect;
  test_reasoning test_reason_split_gemma4 and test_think_prompt_open (a prompt ending
  `<tool_response|><|channel>thought\n`); test_startup_paths (`<|tool_response>` ends the turn);
  e2e_tools.py's reasoning checks take `<|channel>` and ask with enable_thinking true, and its
  follow-up after a tool result with thinking on finds no tag in content or reasoning_content.

### 2026-12-04: device encoders give a coalesced request its bits alone (wip/w8-vk8-encfix, row 3-54)

- What: `include/backend/enc_blocks.h`'s `dv_enc_blocks()` cuts a device encoder step's
  attention into query blocks per sequence (as the CPU's enc_scratch), and both modules' attention
  kernels read the block table from their meta buffer. vk_encoder.c's `lin_kind()` picks a
  projection's kernel by each sequence's own length and `lin()` dispatches runs of whole
  sequences that take one kernel; cu_encoder.c calls cuBLAS once per sequence.
  test_enc_device checks the batch against each sequence alone bit for bit.
- Why: since 3-36 A the server coalesces concurrent encoder requests into one pass and promises
  each the reply it gets alone; on a GPU the per-pass query blocks and the row-count kernel pick
  (cuBLAS's algorithm by m on CUDA) broke that (e2e_encoders "rerank concurrent" 2/12 equal on a
  UHD 630, 0/12 on a T4). One kernel at every row count was measured and rejected (UHD one-row
  passes 2x to 5x slower); per-sequence cuBLAS calls cost CUDA most of coalescing's gain (T4 12 x
  33 rows of bge-small 6.2 to 16.9 ms) but still beat 12 passes (23.7 ms).
- Affected: include/backend/enc_blocks.h, src/gpu/vk_encoder.c, src/gpu/shaders/enc_attn.comp,
  src/cuda/cu_encoder.c, src/cuda/cu_kernels.cu, include/cuda/cu_kernels.h,
  tests/test_enc_device.c.

### 2026-12-04: --expert-hotlist, a routing profile preloads the expert cache (wip/w8-xtc8d, row 5-57)

- What: `--expert-hotlist <file>` with `--expert-stream`. A missing file: the cache counts every
  acquire per (layer, expert) (`expert_cache_picks`) and moe_stream_detach writes them, most
  picked first, as `davros-hotlist 1 <layers> <experts>` then `<layer> <expert> <picks>` lines
  (davros_file_replace). An existing file: moe_stream_attach reads it (refusing another shape or a
  bad line, with the line number) and `expert_cache_preload` reads the experts into free slots in
  order, 64 at a time, waiting up to 30 s per batch, never evicting. `/v1/config`
  `runtime.expert_stream.preloaded`; config key `expert-hotlist`.
- Why: ds4 §4.1 preloads its cache at start from compiled-in hotlists; davros records its own
  instead, so any model gets one.
- Test: test_expert_cache preload_case (order, stop when full without evicting, hits after, the
  pick counts, write/read round trip, shape and line refusals); e2e_expert_stream records a
  hotlist, preloads it (same text, more hits than a cold run of the same cache), refuses another
  model's file and the flag without the stream. Planted: no preload, no pick counting; each fails.

### 2026-12-04: CUDA's GEMM kernel per weight no longer follows its F16 copy (wip/w8-cu8d, 5-125)

- What: `kq_rows` (cu_model.c) ignores a weight's F16 copy; each device's cu_kq_gemm limit is set
  once at open (`kq_rows_limit`: 32 rows, `DAVROS_CU_KQ_ROWS`), steps past it run cuBLAS on F16
  values from the copy or wtmp. test_cu_model part 19 (copies vs none, same
  bits at 8/16/24/32 rows). test_enc_device's f16 tolerance 1e-2 -> 2e-2, justified in its header.
- Why: since 5-41 the copies (half the free memory at create) chose the kernel, so output bits
  depended on what held the GPU's memory at load; two_parts failed on the 8 GB RTX. The encoder
  failure is f16 input rounding (CPU with f16 inputs alone: 6.8e-3), not a device error.
- Measured: T4 with every copy, Q4_K_M 8/16/24/32 rows +4.6/+4.2/+21.3/+23.8%, Q8_0 24/32
  +15.7/+17.9%; without copies unchanged. A 16-row limit on sm_75 (not taken) would cost weights
  without a copy +53% to +78% at 24/32 rows. Row 5-128: a Turing tile for 24-32 rows.

### 2026-12-03: routed experts on tensor cores for prefill on CUDA (wip/w8-cu8, ROADMAP 5.4, 5-123)

- What: `cu_moe_gemm` runs a MoE layer's gate, up and down for steps past CU_GEMV_MAX_ROWS rows
  through `kq_gemm_kernel` with a `KqExpert` source: grid z is the expert, its rows the sorted
  entries ofs[z] .. ofs[z + 1] in tiles of 32, inputs gathered by er[i] / k (gate, up) and
  outputs scattered to er[i] (down); the input goes to F16 first (xh for the layer's rows, eh2's
  buffer for the activated gate). Blocks past an expert's entries return before any barrier.
  `DAVROS_CU_KQ=0` keeps `cu_moe_gemv`; HIP never takes it (cu_kq_gemm_usable).
- Why: `cu_moe_gemv` reads each expert's weights once per 16 entries, so a 512-row prefill of
  Qwen3-0.9B-A0.6B Q4_K_M on a T4 spent 94% of 390 ms in it. T4, 6 interleaved rounds: the
  512-row prefill 395.7 -> 173.7 ms, a 32-row step 36.0 -> 22.9; 16 rows (the GEMV) unchanged.
- Exactness: steps through 16 rows keep the GEMV, so same_kernel_rows and the 1-row bits are
  unchanged; past 16 rows the experts' sums are F16 tensor-core sums. test_cu_model part 18's
  24-row prompt step is within GEMM_MAX_REL of one-row steps (7.5e-4); a plant gathering the
  wrong input row fails it (8.2).

### 2026-12-03: trellis weights on tensor cores without F16 copies (wip/w8-cu8, ROADMAP 5.12, 5-82)

- What: `kq_gemm_kernel` takes its weights from a source type (`KqPlain`: load16;
  `KqTrellis`: one trellis row group, two 8-element `tr_window`s a chunk times the row's
  scale, the 4096-entry table staged in shared memory once a block, outputs at map[j]).
  `cu_tr_gemm` runs a group; `mm()` takes it for a trellis weight without an F16 copy from
  gemm_rows rows through CU_KQ_MAX_ROWS (kq_rows), where it dequantized the weight into
  wtmp and called cuBLAS. Prefill past 32 rows keeps that path.
- Why: trellis copies take nearly 5x the codes (SmolLM2-1.7B TR3: 3.42 GB of copies for 0.72
  GB of weights), so they are the first to be missing on a model that fills the GPU. T4, no
  copies, 6 interleaved rounds: 8 / 16 / 32 rows 53.26 / 59.11 / 68.03 -> 33.03 / 38.74 / 54.97
  ms (copies 23.02 / 28.48 / 37.08); 1 row (the trellis GEMV) and the prefill unchanged.
- Exactness: test_cu_model part 17 now runs trellis models too (32-row and 8-row steps the
  same bits) and checks the fused GEMM's hidden rows within GEMM_MAX_REL of cuBLAS on the
  copies (3.6e-3 TR3, 3.9e-3 Q4_K_M); a plant that swaps a chunk's two windows gives 3.0.
- Not done: copies stay the default for trellis (with them an 8-row step is 23.0 ms); a
  trellis prefill without copies.

### 2026-12-03: Q4_0 and Q5_0 in 4 and 5 bits on CUDA (wip/w8-cu8, ROADMAP 5.10, 5-77)

- What: CU_WT_Q4_0 and CU_WT_Q5_0 keep GGUF Q4_0 and Q5_0 projections (and the AWQ and GPTQ
  linears hf_quant.c loads as them) in their own bits on the device, split as nibbles [d][n /
  2], Q5_0's fifth bits [d][n / 32] u32, then F16 scales. `gemv_q8_kernel<R, WR, Q>` unpacks a
  block to the int8 codes the exact Q8_0 conversion holds (code - 8, code - 16) in registers
  and runs the same dp4a sums (`cu_gemv_q4_0`); `load16` decodes them for the f32 GEMV,
  cu_kq_gemm and the F16 copies. The int8 tensor-core GEMV (sm_80+, from 9 rows) stays
  Q8_0-only: Q4_0 and Q5_0 take dp4a at every row count through 16.
- Why: they were converted to Q8_0 at upload (dv_to_q8_0), so a 4-bit file held and read 8
  bits: SmolLM2-1.7B Q4_0 1.80 GB of weights (now 1.13) and the decode of Q8_0. T4, 6
  interleaved rounds: 1 / 4 / 8 / 16 rows 8.86 / 11.18 / 16.20 / 25.12 -> 6.44 / 9.14 / 15.37 /
  23.29 ms; Qwen2.5-0.5B-Instruct-AWQ (Q5_0) 4.42 / 5.41 / 9.73 -> 4.06 / 5.22 / 9.54 (its step
  is mostly the F16 classifier).
- Exactness: the codes are the Q8_0 conversion's, so every output has its bits: test_cu_ops
  part 1 (cu_gemv_q4_0 against cu_gemv_q8 on the converted weights, 1..16 rows, both types),
  parts 5 and 6 (load16).
- Not done: Q4_1 and Q5_1 (scale and min) still convert to Q8_0; the int8 tensor-core path
  for 4-bit weights.

### 2026-12-04: Qwen3.5-MoE, Qwen3-Next, Q4_0/Q4_1 routed experts, split GGUF (wip/w8-models8, ROADMAP 5.9; rows 5-69, 5-73, 5-105)

- What: `qwen35moe` and `qwen3next` load on Qwen3.5's hybrid layers with routed experts and a
  gated shared expert (`weights_from_gguf_qwen35`, `qwen35moe_config`); Qwen3-Next's Gated
  DeltaNet repeats a q/k head over a block of value heads (`MoEConfig.q35_block_heads`) and its
  `ssm_ba` is split into beta and alpha at load. The fused expert executor runs Q4_0 and Q4_1
  experts (Llama 4 needs it). A gguf-split model loads from its first file (`src_model.c`
  `open_splits`). A Q4_1 token embedding is decoded.
- Checked: fixture tests with plants for each; real files against llama.cpp: Qwen3.5-35B-A3B and
  Qwen3-Next-80B-A3B Q2_K (PPL within 0.8%, every layer equal teacher-forced), TinyMixtral Q4_0
  and Q4_1, a 3-way gguf-split Qwen1.5-MoE (bit-equal to the one file).
- Open: Qwen3.8, the IQ expert dots (5-106), MiniMax-M2's 83 GB split file (needs more than
  64 GB of RAM).

### 2026-12-04: --expert-stream beside a GPU, a draft beside GPU parts (w8-place, 5-56, 3-17, 5-124)

- What: `--expert-stream` with one GPU `--device` runs as the MoE split: the host layers read their
  experts through the RAM cache (moe_ffn_forward_rows_partial already acquires from it), only the
  host's FFN tensors and the embedding stay resident (`MoeStreamOpts.host_ffn_only`), prompt steps
  never stream to the GPU, and a start that is not a split is refused. With `--moe-cache-mib` the
  Vulkan cache's refills read through the host's cache (`DvHostFfn.expert_get/put`, backend ABI 18,
  `DV_ABI_HOST_FFN_STREAM`). `--draft-model` drafts beside GPU-only parts: the core
  keeps the draft where its plan thread has the SIMD pool (`pool_free`; `batch_core_drafts`).
  The MoE split's two-group decision is cached (`DvHostFfn.groups_rows`, `placement_moe_*`,
  review F9, row 5-124; only a measured decision is cached, keyed on `--expert-stream` too,
  review w8-place-3 F18, F19).
- Why: ROADMAP 5.8 "`--expert-stream` with `--device`" and 3.7 "a draft model beside device
  parts".
- Verified: e2e_moe_split (streamed split text = the split's 8/8, cached 8/8; plants caught) on
  llvmpipe, UHD 630 and CUDA (RTX); test_backend_split 168/168 (30 refills through expert_get,
  plant 167/168); e2e_gpu_spec 13/13 on llvmpipe, RTX Vulkan and CUDA (draft text = --spec off);
  c7i matrices p19-p21.

### 2026-12-03: placement rows 5-39, 5-40, 5-42 (part 3), 2-27 (wip/w8-place, ROADMAP 5.4, 5.6)

- What: `--placement auto` times a one-row decode step of its fitted MoE split against every layer's
  experts on the host and keeps the second when 10% faster (up to 4 slots; `device_setup.c`
  `moe_host_all`). CUDA tensor parallel sums the ranks' partials with NCCL, loaded by dlopen like
  the CUDA runtime (`cuda/cu_nccl.c`; `DAVROS_NCCL=0` off, mapped host memory otherwise), and splits
  the classifier by vocabulary across the ranks of the last part. After a `--device` list's parts
  exist, the server times one step on the first device alone and warns when that is 5% faster
  (`device_multi.c`). `/metrics` counts a MoE split's host experts as cpu0's busy time (row 2-27).
- Why: auto kept 11 of Qwen3-30B's 48 expert layers on floki's RTX, where the GPU's grouped expert
  matmul is latency-bound at one row (48 against 35 ms a token); the mapped-host all-reduce cost
  about 220 us a sync point on four T4s; rank 0 held the whole head; 5.6 asks for the warning; a
  split's busy shares read cpu0 0% (the L4 run).
- Measured: Qwen2.5-72B Q4_K_M TP 4 on 4 T4s: NCCL 1.13/1.20/1.33x tok/s at c1/c4/c16 (3 rounds),
  the vocabulary split another 1.03/1.04/1.07x (2 rounds); UHD 630 one-row probe 166 against 37 ms.
- Verified: c7i matrices p16/p17 (gcc+clang, check-dst, VULKAN=1 on Ubuntu glslc), arnold UHD 630
  test_backend_split 144/144, test_vk_ops 415/415, test_vk_model 585/585, e2e_moe_split 19/19,
  e2e_gpu_split 21/21; the CUDA leg on g4dn.12xlarge and floki.
- Review w8-place-2 (2026-12-04): NCCL above 2 ranks caps same_kernel_rows at the step's rows
  (its ring's order follows the element count); a step under NCCL has a 30 s deadline, past which
  every comm is aborted and the group continues on the mapped path; NCCL below 2.9 and
  `NCCL_LAUNCH_MODE=GROUP` keep the mapped path. The all-host shape takes the freed VRAM as
  context, needs its experts to fit 90% of free RAM, and is not probed with `--moe-cache-mib`.
  5-42's pipelined estimate is the planner's round. Tests: test_cu_nccl (stand-in libnccl),
  test_cu_model's TP batch-invariance and NCCL fault checks (DAVROS_CU_TP4=1 over 4 GPUs),
  e2e_moe_split and e2e_multi_gpu checks, each with a failing plant. On 4 x T4 (NCCL 2.28.9):
  TP 4 under NCCL 6/6 rows bit-identical with the cap, 0/12 with the old rule; a rank missing
  fails the step after 2.6 s (budget 2 s) and NCCL is aborted, where without the deadline the
  step never returns.

### 2026-12-04: the TLS ticket key rotates (wip/w8-xtc8d, row 2-29)

- What: with `--tls-session-tickets <s>`, server_setup loads a random ticket key
  (`tn_os_random`, `xtc_tls_ctx_set_ticket_keys`) and a "tls-keys" child of the app replaces it
  every `<s>` seconds, keeping the outgoing key second for decryption only. The current key
  lives in `ApiContext.tls_ticket_key`; tls_ctx_free zeroes it.
- Why: libxtc's xtc_tls.h says the key must be rotated at least as often as a ticket's life
  (review w8-xtc8c-1, finding 5). With one key for the process's life, a key learned from it
  opens every ticketed session since start; now at most two periods'.
- Caveat: the pair is OpenSSL 3 only; LibreSSL and BoringSSL return XTC_E_NOSYS, so there the
  library's own key stays and a start-up warning says it is not rotated.
- Test: e2e_tls with `DAVROS_TEST_TLS_ROTATE_MS=3000`, counting rotations in the debug log: a
  ticket from the previous period resumes (1.3 and 1.2), one from two periods back does not.
  Loading one key (no previous) fails the first check.


### 2026-12-05: Q4_K's min term once per super-block (wip/w8-vk8-kqmin, row 5-130)

- What: matmul_kq_cm takes Q4_K's min term once per 256-weight super-block as one f16
  16 x 16 x 16 cooperative-matrix product a fragment (per input row: sx * sum(qx) scaled by
  2^-e, as high and low f16 halves; per weight row: the 6-bit mins), applied times 2^e * dmin,
  instead of staging Xsum and Mw and spending an FMA per element and block. The output staging
  (Cs) can live in Aq after the products (CS_ALIAS, spec constant 9): always for Q4_K, so the
  probe's 4,2,2,2,2 shape still fits two workgroups per T4 SM; for Q6_K's wide pipeline only
  where a load-time probe (kq_cs_probe) finds it faster. kq_time(), shared by both probes,
  decides by the median ratio of each candidate to the first within a round. An explicit
  `if (CS_AQ) barrier();` guards the aliasing. test_vk_ops runs every matmul_kq_cm check in
  both staging forms and compares their bits; its bound tightens from 1e-4 to 1e-5.
- Why: the min term cost 20 of 100 ms of SmolLM2-1.7B's Q4_K matmuls in a 512-row step on a
  T4. The first form (f16 stores at a 32-byte pitch, the min data loaded per super-block) was
  slower than master (111.5 ms); the input side prefetched a super-block ahead in registers gave
  101.3, and the remaining gap was shared memory: 34.3 KiB at 4,2,2,2,2 left one workgroup per
  SM. Committed tree (6 interleaved rounds after an A/A, GPU timestamps), 512-row steps:
  T4 1.7B 167.0 -> 159.9 ms, Mistral-7B 637.7 -> 602.7; RTX 3070 Ti 101.6 -> 96.2 and
  373.1 -> 352.8; 128-row steps and SmolLM2-1.7B Q5_K_M within noise on both
  (/scratch/davros/w8-vk8/t4-fix6.log, eve27ab-f1f39d75.log).
- Q6_K's staging: with Cs in Aq for every type (review w8-vk8-5) Q6_K's wide kernel ran
  13.5 -> 20.2 ms on the RTX (SmolLM2-1.7B), yet 90 -> 75 ms on the T4 (Mistral-7B, whose
  14336-wide w2 grid gains from a third workgroup an SM) and +2% on the T4's 1.7B. No rule by
  type or device holds, so the probe times both on the part's largest wide Q6_K projection.
  On the RTX's laptop clock, which steps up several times during a probe, the earlier
  best-of-rounds rule picked differently between loads; the median ratio picked own on 8 of 8
  replayed loads. Picks: T4 1.7B own, 7B aq; RTX own on 1.7B, 7B and Q5_K_M.
- Caveat: the high f16 half must be cut by a mantissa mask. With `f16vec4(v)` the T4's
  truncating conversion folded the low half to nothing (errors 3.0e-5, the same as with the
  low half dropped), which the old 1e-4 bound passed.
- Caveat: NVIDIA's SPIR-V compilers are fragile around these spec-constant forms. A CS_AQ that
  tested WT crashed 595.112.07's; a bool CS_ALIAS (or a uint turned into a bool) in CS_AQ's test
  crashed 620.70.06's; the committed uint that sizes Cs by arithmetic builds on both. And the
  form moves the code: Q6_K with CS_AQ a literal false runs 3-4% faster than master on the T4,
  in the committed spec form 1.5-2% slower (Q4_K the reverse), with the same work and shared
  size (t4-q6y.log, t4-q6z.log). Literal forms would need a second SPIR-V module; not taken.
- Affected: src/gpu/shaders/matmul_kq_cm.comp, src/gpu/vk_model.c, tests/test_vk_ops.c.

### 2026-12-04: matmul_kq_cm's per-element epilogue (wip/w8-vk8-kqcm3, row 5-122 part 2)

- What: `acc_layout.comp` and `vk_acc_layout()` find where the device keeps each element of a
  16 x 16 f32 accumulator; `vk_kq_epi()` turns on matmul_kq_cm's EPI 1 only when that map is
  NVIDIA's mma layout at all 256 elements. EPI 1 applies the scales and the Q4_K min term to
  each lane's own elements from scalars in shared memory (EPI 0, the fragment products, stays
  for every other device). quant_q8 and rms_q8 write each block's code sum after the scales,
  which matmul_kq_cm stages instead of summing the codes. The shape probe also picks the
  dots' integer-to-float path (the bias trick or a conversion) under EPI 1.
- Why: ablations on a T4 showed the Q4_K kernel without its min term (82 ms for SmolLM2-1.7B's
  512-row step) faster than Q8_0's (86): the min term was the gap to Q8_0. This takes 4% of
  the step on the T4 and 3% of the Q4_K matmuls on an RTX 3070 Ti; the rest of the min term
  (about 16 ms of 98 on the T4) is a float FMA per element per block and its staging, which
  the rewrites tried (fused into the dot epilogue, a deferred product, fewer loads) did not
  remove.
- Affected: src/gpu/shaders/{matmul_kq_cm,quant_q8,rms_q8,acc_layout}.comp, src/gpu/vk_model.c,
  include/gpu/vk_model.h, tests/test_vk_ops.c.

### 2026-12-03: the Q4_K prompt matmul's shape by a probe at load (wip/w8-vk8-kqcm, row 5-122)

- What: `kq_shape_probe()` in src/gpu/vk_model.c times matmul_kq_cm's Q4_K pipeline in three
  tile shapes on the part's first Q4_K projection when the part is created, and keeps the
  fastest; one line on stderr gives the times and the pick. A shape named with
  `DAVROS_VK_Q8CM_SHAPE` (other than matmul_q8_cm's own) skips it.
- Why: the one shape (4,2,2,2,4, from an RTX 3070 Ti sweep) is the slowest of those tried on a
  T4, whose 64 KB SM holds one of its 41 KB workgroups: SmolLM2-1.7B Q4_K_M's 512-row prompt
  step took 181 ms of GPU time, 167 with the probe; Mistral-7B 688 and 642. On the RTX the
  order is reversed (the probe keeps its shape there), so a table by GPU would be a guess per
  device. The probe reads GPU timestamps, in interleaved rounds: host-side times had a 2.5 ms
  floor on the RTX, and back-to-back bursts saw the clock still rising.
- Not done: the probe closes only the shape's share of the gap to matmul_q8_cm. On the T4 the
  rest is the Q4_K min term (about 10 of 98 ms): moving it into the dot loop's epilogue, or
  folding the activation scale into its code sums, made the kernel slower. Q5_K (5-07) waits.
- Affected: src/gpu/vk_model.c, tests/test_vk_ops.c (Q4_K in every probe shape).

### 2026-12-03: StarCoder2's window, F16 routers (wip/w8-models8, ROADMAP 5.9; rows 5-108, 5-117)

- What: StarCoder2 reads `starcoder2.attention.sliding_window`, and a
  StarCoder2 Hugging Face directory loads with the window from `config.json`. An F16 or BF16 MoE
  router is decoded to F32 at load (it was refused).
- Checked: real StarCoder2-3B from its directory against transformers fp32 with the 4096 window
  past 4096 tokens (mean KL 4e-5); fixture tests with plants. Row 5-117, Qwen1.5-MoE Q4_K_M's
  +0.35% PPL: a per-layer comparison against llama.cpp found no op that differs
  (`docs/reports/qwen2moe-layers-2026-12-03.md`); the F16 file agrees to 0.01%.
- Note that the past-window prompt rows take `rows_one_head` with the fix on
  wip/w8-models8-swafix, which this stack sits on; StarCoder2 reaches it past 4096 tokens.
- Open: windowing the tiles themselves (prompt rows past a window run the per-row path).

### 2026-12-03: hybrid and recurrent families, IQ2_XXS prefill (wip/w8-models8, ROADMAP 5.9; rows 5-70, 5-71, 5-72, 5-111)

- What: Mamba-2 alone, Granite-4.0-H, Falcon-H1, Jamba (dense) and LFM2 run on the Nemotron-H
  stack (`nemotron_h.c`: new layer kinds NEMO_PARALLEL, NEMO_MAMBA1, NEMO_SHORTCONV, a dense FFN
  after the mixer, per-head Q/K norms and NEOX RoPE in its attention); RWKV-7 runs as its own
  module (`transformer/rwkv7.c`) with RWKV's tokenizer (`tokenizer_rwkv.c`); an F32/F16 head is
  rounded to BF16 to nearest even (it was truncated); IQ2_XXS experts take a multi-vector row dot.
- Checked: each family a scalar reference in `test_gguf_loader_checks.c` with plants, and real
  files against llama.cpp (PPL within 0.3%; RWKV-7 F16 equal). Bolt-74B prefill +36.5% with the
  same bits. Llama 4 Scout Q2_K checked: greedy 4/4, PPL +0.20%.
- Open: Zamba2 (no llama.cpp arch), RWKV-6, Jamba with routed experts, Granite-4.0-H Tiny/Small,
  LFM2 decision models; Llama 4's Q4_0, Q4_1 and IQ routed experts.

### 2026-12-03: IQ1_S and TQ1_0 MoE experts; TQ1_0 loads (wip/w8-cpuk, ROADMAP 5.15, row 5-106)

- What: `tn_dot_iq1s_q8k` (math/matmul_iq2xxs.c; llama.cpp's ggml_vec_dot_iq1_s_q8_K on Q8K
  activations: exact int32 grid * q8 per sub-block, the delta from the bsums; the AVX2 form
  applies the -1/0/1 grid by sign_epi8) with `tn_iq1s_grid` exported from gguf_quant.c.
  GGUF type 34 TQ1_0: reader block size, alignment, block elems and name;
  `gguf_dequant_tq1_0` as llama.cpp's dequantize_row_tq1_0 (dense projections load as F32);
  `tn_dot_tq1_0_q8k` (scalar, exact int32 per block). moe_experts.c takes both as Q8K types.
- Why: MiniMax-M2's small quants (47-56 GB) keep experts in IQ1_S, IQ2_XXS and TQ1_0; IQ2_XXS
  had an expert dot, IQ1_S fell back to per-expert F32 decode, and a TQ1_0 tensor was refused.
- Measured: fixtures only (MiniMax-M2's architecture is refused, row B13). TinyMixtral-4x248M
  requantized to TQ1_0 by llama-quantize: davros loads and serves it, its text the same as
  llama-server's on the file for nine words.
- Not covered: SIMD for TQ1_0, dense IQ1_S/TQ1_0 kernels (F32 copies), an IQ1_S end-to-end model
  (llama-quantize needs an imatrix for it).
- Affected: include/core/gguf_quant.h, include/core/gguf_reader.h, include/math/matmul_iq2xxs.h,
  include/math/kernel_copies.h, src/core/gguf_quant.c, src/core/gguf_reader.c,
  src/core/gguf_loader.c, src/math/matmul_iq2xxs.c, src/math/kernel_dispatch.c,
  src/transformer/moe_experts.c, tests/test_quant_nvfp4_iq2.c, tests/test_moe_experts.c.

### 2026-12-03: i8mm prompt tiles for Q8_0, Q4_0 and Q5_0 on NEON (wip/w8-cpuk, ROADMAP 4.1)

- What: with `__ARM_FEATURE_MATMUL_INT8` (`TN_HAS_ARM_I8MM`, include/core/platform.h) the NEON
  lane tile of `parallel_matmul_q8a_tokens` (math/q8_0_act.c) runs on `vmmlaq_s32`:
  `q8a_mm8_tile_t` 4 rows x 8 tokens, then `q8a_mm_tile_t` 8 x 4 for a 4-token rest, each 2 x 2
  sub-tile the exact int32 block sums of two rows (64-bit zip, or two 8-byte loads for Q8_0) by
  two tokens (Q8aLanePack in an i8mm layout), then the row dot's `fma(dw * da, isum, acc)`
  per block, so the bits are unchanged. `tn_q8_0_i8mm_ok()`; `DAVROS_I8MM=0` turns it off;
  test_q8a_tokens prints which tile ran and fails under `DAVROS_REQUIRE_I8MM=1` without it.
- Why: ROADMAP 4.1's cannot-run table lists i8mm/SVE for ARM; Graviton3/4 and Cortex-X2+ have it.
- Measured: c8g.4xlarge (Neoverse V2, gcc 13), 8 threads, 6 interleaved rounds of the same
  binary, i8mm on against off, logits hash equal: Qwen2.5-0.5B Q4_0 pp512 714.9 -> 907.7 tok/s
  (+27%), SmolLM2-1.7B Q8_0 247.4 -> 267.0 (+8%); 16 threads 1146 -> 1425 and 410.5 -> 438.2.
  llama-bench (7d7f028) on the same host, 8 threads: 658.9 and 242.8 (evidence/ab405.txt).
- Not covered: SVE (V2's vectors are 128 bits, the NEON width); clang's -march=native does not
  enable i8mm on that host (its -mcpu=native does), so a clang build there keeps the sdot tile;
  K-quant prompt tiles on i8mm.
- Affected: include/core/platform.h, include/math/q8_0_act.h, include/math/kernel_copies.h,
  src/math/q8_0_act.c, src/math/kernel_dispatch.c, tests/test_q8a_tokens.c.

### 2026-12-02: IQ4_XS and IQ4_NL on native CPU kernels (wip/w8-cpuk, ROADMAP 5.15, part 1 of 5-95)

- What: `WEIGHT_TYPE_IQ4XS` (19) and `WEIGHT_TYPE_IQ4NL` (20), zero-copy from the mapping.
  IQ4_XS: `tn_dot_iq4xs_row_q8k` (math/matmul_kq.c) on Q8K activations, kvalues_iq4nl looked
  up by pshufb (AVX2) or tbl (NEON), the exact int32 sum per sub-block times (6-bit scale - 32),
  `dot += da * d * isum` per block; `iq4xs_row_multi` decodes a row once for 4 prompt tokens.
  IQ4_NL: `tn_dot_iq4nl_q8_0` (math/q8_0_act.c), block-exact on the Q8_0-activation path
  (`fmaf(dw * da, isum, acc)`), on the q8a single and tokens paths. Both: loader (LOAD_PROJ_T,
  tensor_typed), dense dispatch, `tn_dense_row_bytes`, fit_measure, MoE experts (moe_experts.c
  rowdot, row bytes, type check), and the device modules' Q8_0 conversion at upload
  (backend/to_q8_0.h `dv_q8_0_source_type`/`dv_to_q8_0`, vk_model.c `vk_q8_0_source_type`/
  `vk_to_q8_0`) with the host's dequantizers.
- Why: ROADMAP 5.15 "native kernels for the IQ types": they loaded as F32 copies (4-8x).
- Measured: c7i 8 threads, SmolLM2-1.7B IQ4_XS, 6 interleaved rounds against 5a1fae53 (the F32
  copy on the tiled GEMM): tg32 12.45 -> 38.6 tok/s, pp128 178.5 -> 117.1; server RssAnon 6548
  -> 404 MiB (evidence/iq4e2e3.log, iqrss). llama-server (7d7f028) decodes the file at 45.9.
  IQ4XS_MT 8 instead of 4: pp 114.8 (no gain; evidence/iq4mt.log).
- Not covered: IQ3_XXS, IQ3_S, IQ2_XS, IQ2_S, IQ1_S, IQ1_M (still F32 copies; part 2), a prompt
  tile for IQ4_XS, RVV forms (the plain C path runs there).
- Affected: include/core/weights.h, include/math/matmul_kq.h, include/math/q8_0_act.h,
  include/math/kernel_copies.h, include/transformer/dense_matmul_dispatch.h,
  include/backend/to_q8_0.h, src/math/matmul_kq.c, src/math/q8_0_act.c, src/math/kernel_dispatch.c,
  src/core/gguf_loader.c, src/gpu/vk_model.c, src/quant/fit_measure.c,
  src/transformer/moe_experts.c, tests/test_kq_matmul.c, tests/test_q8a_tokens.c,
  tests/test_moe_experts.c.

### 2026-12-02: DeepSeek-V2 fused-layout MLA projections in the file's type (wip/w8-cpuk, ROADMAP 5.15)

- What: gguf_loader.c `weights_from_gguf_deepseek2` loads attn_q, attn_kv_a_mqa, attn_kv_b and
  attn_output of the fused (non-absorbed) MLA layout with `load_proj_typed` (zero-copy where a
  dense kernel runs the type, F32 copy otherwise), types in `mla_wq_type`, `mla_wkv_a_type`, the
  new `mla_wkv_b_type` (include/core/weights.h, core/moe_weights.c) and `wo_type`.
  mla_attention.c `MLA_MATMUL` and `mla_matmul_rows` run `tn_dense_matmul_dispatch(_batch)` on
  those types (packed ternary for .bin models as before). Removed: `has_mla_quant` and the
  `DS_LOAD_MLA_PROJ`/`DS_LOAD_MLA_PROJ_HEAP` macros (Q4_K heap copy, else F32).
- Why: ROADMAP 5.15 table: "BF16 stays BF16 since 2026-11-30 (DeepSeek-V2 attention still
  widens it)". Every non-Q4_K type was widened to F32; the Q4_K heap copy duplicated file pages.
- Measured: c7i, DeepSeek-V2-Lite Q4_K_S, 3 interleaved rounds against 586f5815: logits hash
  equal (6386988c), pp64 92.6 -> 92.4, tg16 35.5 -> 35.8; server RssAnon 508 -> 309 MiB
  (RssFile equal), text " Paris.\n\nThe official" both (evidence/ab597.log).
- Affected: src/core/gguf_loader.c, src/core/moe_weights.c, include/core/weights.h,
  src/transformer/mla_attention.c, tests/test_gguf_loader_checks.c
  (test_deepseek2_bf16_attention_kept).

### 2026-12-02: one-row F16/BF16 projections in tn_vec_dot order (wip/w8-cpuk, ROADMAP 3.18)

- What: `tn_gemv_tiled_f16` (math/gemm_tiled.c, include/math/gemm_tiled.h): one token against F16
  or BF16 weights, each row with `tn_vec_dot`'s bits, the weights widened in registers
  (`gt_rows1` per ISA in gemm_tiled_avx512.c, _avx2.c, _neon.c; pool tasks `GT_GEMV_F16/BF16`
  from gemm_tiled_task.inc). Rows go in groups of `GT_RM1` (8 on x86, 1 on NEON) with
  `gt_prefetch_next` fetching the next group's rows. `tn_dense_matmul_dispatch` runs it for
  WEIGHT_TYPE_F16/BF16 and falls back to parallel_matmul_f16/bf16 where no tile matches
  (RVV, x86 below AVX2, a forced scalar backend). cpu_backend.c's `same_kernel_rows` note updated.
- Why: ROADMAP 3.18 (w7-formats review): a 1-row step ran the 4-chain kernels and a batched
  step `tn_vec_dot` order, so F16/BF16 last bits depended on whether a request shared its step.
- Measured: c7i 8488C, 6 interleaved rounds against dc77ced1: SmolLM2-1.7B F16 t8 tg 20.7 ->
  23.8, SmolLM2-135M F16 t1 38.6 -> 42.0, t8 214.9 -> 215.3; one logits hash per case per tree.
  Without the prefetch the 8-row groups lost 20% at one thread (interleaved row streams defeat
  the hardware prefetcher). wixa Cortex-X1C, 135M F16 t1, quiet host: base 59.5-60.1, 1 row
  with the prefetch 61.0-62.5; 2, 4 and 8 rows 44-50 with or without it.
- Affected: src/math/gemm_tiled.c, gemm_tiled_task.inc, gemm_tiled_avx2.c, gemm_tiled_avx512.c,
  gemm_tiled_neon.c, include/math/gemm_tiled.h, gemm_tiled_kernels.h,
  include/transformer/dense_matmul_dispatch.h, src/backend/cpu_backend.c,
  tests/test_batched_matmul.c (test_one_row_f16_matches_batch).

### 2026-12-02: tiled F16/F32 GEMM over column panels (wip/w8-cpuk, ROADMAP 5.13)

- What: the tiled GEMM's tile pass (`gt_tile`, AVX-512, AVX2, NEON) takes a `GtTile` with a column
  range [j0, j1) and a carried-accumulator buffer; `gt_panels` (math/gemm_tiled_task.inc) runs a
  row block's token blocks panel by panel, F16/BF16 panels converted per token block. gemm_tiled.c
  `gt_shape`: panels of 1024 columns (`GT_PANEL`) when n > 4096 and the tokens' x exceeds 60% of
  the L3 (`tn_cache_info`; `DAVROS_TEST_GEMM_PANELS` forces it), with 32-row blocks (128 KiB of a
  panel) and 96 KiB token blocks. Panel bounds are multiples of 16, so each lane's chain runs in
  one pass's order and the result keeps `tn_vec_dot`'s bits.
- Why: ROADMAP 5.13 "blocking over n for rows wider than 8192": from n = 4096 a row block was 4
  rows, so x streamed from memory once per 4 rows once it outgrew L3.
- Measured: probe (/scratch/davros/w8-cpuk/probe/gemm_kb.c, c7i 8488C, 16 threads, F16, d 2048, 3
  interleaved rounds): 2048 tokens n = 16384 282 -> 626 GFLOP/s, 28672 280 -> 647; 1024 tokens
  n = 16384 581 -> 637; 512 tokens (x in L3, no panels) unchanged. Sweeps: panels of 512 or 2048
  columns, or 192 KiB token blocks, were slower; panels with x in L3 cost up to 20%.
- Affected: src/math/gemm_tiled.c, gemm_tiled_task.inc, gemm_tiled_avx2.c, gemm_tiled_avx512.c,
  gemm_tiled_neon.c, include/math/gemm_tiled_kernels.h, tests/test_batched_matmul.c.

### 2026-12-02: Q8_0 weights in a 16-row form for AVX-512 VNNI (wip/w8-cpuk, ROADMAP 3.2)

- What: `WEIGHT_TYPE_Q8_0_R16` (include/core/weights.h). The generic dense loader
  (LOAD_PROJ_T) repacks a Q8_0 projection whose row count is a multiple of 16 into groups of
  16 rows (`include/backend/q8_0_r16.h`: per block 8 lines of 64 bytes, line k holding
  weights 4k..4k+3 of all 16 rows as w + 128, then the 16 f16 scales) when
  `tn_q8_0_r16_wanted()` (AVX-512 F/BW/VL/VNNI per `tn_isa_cpu`, `DAVROS_Q8_R16` not 0) and
  the model is resident and fits (`!mapped_file_hints_wanted()`: every mapping read in at open
  and within 90% of xtc_mem_avail), and drops the file's pages (`release_converted`). The copy
  is anonymous memory, so where the CPU does not run a layer it is not made: under `--device`
  main.c defers the repack (`weights_gguf_set_r16_defer`) and realizes it after device_setup for
  the layer ranges of CPU parts (`weights_gguf_r16_realize`); the `--isolate-engine` child of a
  GPU module defers and never realizes. `moe_stream_keeps` skips a dense projection that no slot
  of its layer points into (R16 and Q4_K_X8 copies), so `--expert-stream` neither pins nor
  budgets the file's copy. `math/q8_0_r16.c`: the decode GEMV in runs
  of 4 groups per claimed chunk (one activation broadcast per block for 64 rows), a 16-row x
  4-token tile for 2-15 tokens, AMX TDPBSUD (tokens as A in place, the 512-byte block as B,
  which is its layout) from 16 tokens; the multi-matrix GEMV for Q/K/V and gate/up
  (`tn_q8_0_multi` in dense_matmul_dispatch.h). Every kernel starts each block's int32 dot
  at -128 * sum(a) and applies fma(dw * da, isum, acc) per block, so it has
  tn_dot_q8_0_q8_0's bits on the GGUF rows. Vulkan, CUDA (and its TP slicing) and OpenVINO
  turn R16 back into GGUF rows at upload (`dv_q8_0_unpack_r16`).
- Why: decode over GGUF rows streamed four 34-byte-strided rows per core and read about 65
  GB/s on 8 cores of a Xeon 8488C; llama.cpp reads Q8_0 repacked for its VNNI/AMX GEMV
  (ggml-cpu/amx/mmq.cpp) and decoded 26% faster at short context. Probe
  (/scratch/davros/w8-cpuk/probe/q8r_probe.c): 2048 x 8192 at 67.6 -> 96.5 GB/s; runs of 4
  groups beat 1 (72 GB/s) and software prefetch made it 2-9% slower. The GEMM gains up to 2.2x
  without AMX at 4-16 tokens; AMX only from 16 tokens (below that the 4-token tile wins).
- Measured: c7i.4xlarge (Xeon 8488C), 8 threads, SmolLM2-1.7B Q8_0, bench_pp, 6 interleaved
  rounds: tg128 after a 16-token prompt 33.80 -> 44.17 tok/s (llama-bench tg128 42.4), tg32
  after 512 tokens 31.43 -> 40.68; pp512 chunk 512 1.7-2% slower (the review's 8 rounds); Q4_K_M
  and Q4_0 unchanged; logits hash equal in every round.
- Not covered: MLA, Qwen3.5, Qwen3-MoE, Mamba, Nemotron-H and the MoE expert stacks load their own way
  and keep GGUF rows; the classifier (wcls_raw) too.
- Affected: include/backend/q8_0_r16.h, include/math/q8_0_r16.h, src/math/q8_0_r16.c,
  include/core/weights.h, include/transformer/dense_matmul_dispatch.h,
  src/core/gguf_loader.c, src/transformer/{attention,ffn,qwen3moe_attention}.c,
  src/gpu/vk_model.c, src/cuda/cu_model.c, src/ov/ov_graph.c, CMakeLists.txt,
  tests/{test_q8_0_r16.c,test_gguf_loader_checks.c,test_vk_model.c,test_cu_model.c}.

### 2026-12-03: the GPU's hot-expert cache for the MoE split (wip/w8-place, ROADMAP 5.4, row 5-17)

- What: `--moe-cache-mib N|auto` (default 0) gives the Vulkan MoE split a cache of each host layer's
  most picked experts in VRAM: the host routes every row and skips the cached picks
  (`moe_ffn_forward_rows_partial`, `DvHostFfn.run_partial` and `cache_bytes`, backend ABI 15
  provisional in `DV_ABI_HOST_FFN_CACHE`), the next segment adds them on the GPU from slots refilled
  only at a step's start (`vk_model.c cache_*`); moe_sort and moe_combine tolerate unused picks.
  Sized after the full context's KV (`placement_cache_bytes`).
- Why: llama.cpp's `--moe-cache-mib`; on a 256-token Qwen3-30B-A3B run the 8 hottest of 128 experts
  a layer take 36% of its picks, about 5-6x what the same VRAM serves as whole expert layers.
- Not measured: serving speed with the cache against without; at c1 it waits on a small-row expert
  kernel on the GPU (moe_mm is latency-bound at a few rows; passed to the Vulkan stream).
- Verified: test_backend_split 118/118 (UHD 630 and RTX), e2e_moe_split: next-token
  log-probabilities against the uncached split 0.031 (UHD, TinyMixtral), 0.067 (RTX, TinyMixtral),
  0.107 (RTX, Qwen3-30B-A3B, 2044 MiB cache), bound 0.25; greedy text equal on 8/8, 4/8, 2/8.

### 2026-12-03: placement rows 5-21, 3-28, 5-16 (wip/w8-place, ROADMAP 5.4, 3.18)

- What: `--override-tensor`/`-ot` (llama.cpp's) moves chosen MoE layers' routed experts to the CPU
  by regex over GGUF names (`cli/tensor_override.c`, patterns through `sampling/regex_gbnf`, so C);
  `--n-gpu-layers`/`-ngl` and `--gpu-layers auto`. `--placement auto` caps its extra probe rounds at
  10 s (a cut decision is not cached) and caches its layer split and pipeline count
  (`placement_split_*`). The MoE split runs steps of 2 or more rows from several slots in two
  overlapped row groups only where a startup probe of whole steps finds them 5% faster and each
  group stays on the step's kernels (`vk_model.c forward_groups`, `group_cut`).
- Why: ROADMAP 5.4's per-tensor override, `--n-gpu-layers N|auto` and the two-group overlap; 3.18's
  probe budget and split cache.
- Measured: the overlap pays on a UHD 630 (2-row steps 236 to 189 ms) and not on floki's RTX 3070
  Ti + i7-12800H, where a first piecewise probe chose it and serving ran 6-8% slower at c2-c8 (6
  rounds); the whole-step probe there says never (45.6 against 48.8 ms). floki's c1 TPOT of 52 ms
  is auto's GPU-resident expert layers (moe_mm latency-bound at one row), and `--cpu-moe` serves
  c1 at 32-35 ms against llama.cpp's 28-36; perf: davros's pool workers idle a third of the cycles.
- Verified: c7i matrices (gcc+clang, check-dst, VULKAN=1 on Ubuntu glslc), arnold UHD 630 and
  floki RTX test_backend_split 118/118, e2e_moe_split, e2e_gpu_split 20/20, test_vk_model 510/510,
  the CUDA leg on floki.

### 2026-12-02: model families (wip/w8-models8, ROADMAP 5.9; rows 5-61, 5-64, 5-101, 5-65, 5-62, 5-63)

- What: Mistral 7B v0.1's sliding window applied when the GGUF key or config.json gives one
  (`attention.c` decode, tiled and rows paths; `swa_pattern` 0 = every layer); Phi-2, SmolLM3,
  StarCoder2, Granite 3.x, OLMo 2, Falcon, Command-R and Cohere2 load and run on the CPU;
  ggml-org's Qwen3.5 GGUFs (fused `attn_qkv_gate` / `ssm_beta_alpha`, an MTP block) load.
  The MoE families OLMoE, Granite-MoE, PhiMoE, MiniMax-M2 and Qwen2-MoE take the generic MoE
  loader; Gemma 1 takes Gemma 2's path without the post-norms (row 5-63). Gemma 4 E2B/E4B
  (dense) take the Qwen3 wide-head attention with per-layer head widths (`attn_head_dim_swa`
  for the sliding layers), KV shared from layer `kv_layers` on (`config_kv_source()`: the last
  own-cache layer of the same kind; those layers get no cache and compute Q only), a weightless
  V norm, per-layer FFN widths (`TransformerWeights.ffn_dim`), proportional RoPE on the global
  layers (`rope_freqs`), and the per-layer embeddings plus output scale in `gemma4.c`
  (`gemma4_ple_rows()`, `gemma4_layer_tail()`, after each layer's FFN residual).
- How: the families share new Config fields, all 0 for older models: `layer_norm` (LayerNorm
  with biases through `transformer_norm()`), `parallel_ffn` (attention output to xb2, the FFN
  reads the normed input left in xb), `residual_scale` and `logit_scale` (Granite, Command-R),
  `qk_norm_full` (OLMo 2); `nope_step` (Llama 4's) now also serves SmolLM3 and Cohere2. New
  weight arrays `b1`, `b2`, `att_norm_b`, `ffn_norm_b`, `final_norm_b`, `wcls_b`; a NULL `w3`
  means a gateless FFN (w1 = up). Fused tensors are row views (`fused_rows()`), so every half
  keeps its zero-copy kernel choice. Most families run the independent-head-width attention;
  StarCoder2 runs the generic one, which gained LayerNorm and the attention output bias.
  The MoE families: softmax without renormalization (OLMoE, Qwen2-MoE), sigmoid with a
  selection bias (MiniMax-M2), `residual_scale` in the MoE FFN (Granite-MoE), and a shared
  expert scaled by sigmoid(`ffn_gate_inp_shexp` . x) (`moe_shared_gate`,
  `shared_expert_weight()`, Qwen2-MoE; the FFN buffers take the wider of feed_forward_length
  and the shared width, Qwen2-57B-A14B's 20480). PhiMoE runs transformers' model rather than
  llama.cpp's: LayerNorms and sparsemixer routing (`MOE_GATING_SPARSEMIXER`, moe_router.c),
  checked against transformers fp32 on a random PhiMoE.
- Checked: each family a scalar reference in `test_gguf_loader_checks.c` written from its
  llama.cpp `src/models/*.cpp`, decode and batched; real Q8_0 files against llama.cpp
  (greedy and wikitext-2 PPL within 0.3%; Qwen1.5-MoE Q4_K_M 0.35%):
  `/scratch/davros/w8-models8/report-draft.md`. MiniMax-M2 has no real-file check: no published
  GGUF loads until split loading (5-105) and the IQ expert dots (5-106).
- GPU: `vk_model_supported` and `cu_model_supported` refuse each new field, tested without a
  GPU in `test_vk_model.c` and `test_cu_model.c`; vk8/cu8 remove a refusal as they implement it.
- Open: OLMo 3's window, Falcon-40B's second norm, Falcon-RW (biases, ALiBi), Granite's optional
  biases and Command R+'s QK norms are refused at load; StarCoder2's 4096 window is not applied
  (llama.cpp's converter writes no key, as for Mistral v0.1's GGUFs).

### 2026-12-03: routed experts on CUDA (wip/w8-cu8, ROADMAP 5.4 / 5.5, 5-18)

- What: a MoE layer's FFN runs on the GPU: the router's logits in f32 (the GEMV with the new
  CU_WT_F32 type, cuBLAS F32 past 16 rows), `cu_moe_route` (softmax or sigmoid, top k, the
  lowest index on a tie, renormalised and scaled), `cu_moe_sort` (entries by expert, then by
  entry), `cu_moe_gemv` for gate and up (gathering each entry's row) and down (scattering to the
  entry), `act_mul`, `cu_moe_combine` (in pick order). `CuExperts` holds a layer's router and
  its stacked experts in the GEMV's device layouts; `part_layout` and `alloc_buffers` count
  them and their scratch. `moe_unsupported` (vk_model.c's moe_supported for the GEMV's types)
  replaces the refusal of every MoE model without `--cpu-moe`; HIP and tensor parallel still
  refuse device experts.
- Why: CUDA ran MoE models only as the MoE split, the experts on the CPU, which on a model that
  fits the GPU is the slow half: on a T4, Qwen3-0.9B-A0.6B Q4_K_M serves 161 / 239 / 317 tok/s
  at 1 / 4 / 16 requests (256 in / 128 out) against 18 / 22 / 23 with `--cpu-moe`; decode step
  1 / 4 / 16 rows 6.0 / 9.4 / 21.2 ms.
- Exactness: `cu_moe_gemv` stages each tile of an expert's entries' rows in shared memory and
  sums each output as gemv_kernel does (the lane's chunks in order, then warp_sum), so an
  entry's bits do not depend on the step's other rows or on the kernel instance (1, 2, 4, 8 or
  16 entries a pass): test_cu_ops part 7, test_cu_model part 18 (S-row and 1-row steps); a plant
  with another warp-sum order in the 16-entry instance fails part 7.
- Not done: shared experts, leading dense layers, biased routers and the gating of GPT-OSS and
  Llama 4 (refused, as on Vulkan); experts on tensor cores for prefill (the GEMV reads each
  expert's weights once per 16 entries).

### 2026-12-03: chatml fallback for GGUFs without a chat template (wip/w8-api8b, row 3-47)

- What: `chat_template_detect_vocab()` returns chatml where it returned "plain" (llama3 and
  mistral by their markers stay); `davros --eval-vectors` renders a template-less model's chat
  case with `chat_compile_prompt()` in that format (neutralised, as the server) instead of the
  last message as a raw prompt. `--help` says what auto picks.
- Why: models8's fixtures for Phi-2, StarCoder2 and Falcon-7B carried text cases only (chat
  DIFF@0). Evidence (arnold, llama.cpp 7d7f028, vLLM main): llama-server falls back to its
  built-in chatml Jinja (common/chat.cpp:907-911), as text on Phi-2's vocabulary; vLLM refuses
  with ChatTemplateResolutionError, a 4xx (renderers/hf.py:910). davros matches llama-server, so
  its fixtures carry chat cases and a client sees what llama-server would give. The old reason
  for "plain" (a ChatML prompt on a vocabulary without the markers was rejected by an injection
  guard, 2026-10-18) went with that guard on 2026-10-22.
- Verified: test_request_params 70/70, test_api_info 43/43, test_api_server; mamba-130m-hf F16
  on arnold, a 4-message chat: llama-server and davros both 84 prompt tokens and
  'Spain.<|im_end|>\n<|im_' (davros before: 32 tokens, the plain format); a llama-server fixture
  of capital, chat and chat-turns: davros's tokens ok on all three (master: chat and chat-turns
  DIFF@0).

### 2026-12-03: laya files clamp their fitted temperatures to [0.5, 5] (wip/w8-api8b, row 3-43)

- What: `enc_decision_load()` confines each `decision.temperature.*` to [0.5, 5] when the file
  has `decision.max_len` (written only by tools/convert_laya.sh) and logs each value it changes.
- Why: review w8-api8-1 finding 4. laya 0.4.15's Agent clamps every fitted temperature
  (common.py clamp_temperature, TEMP_MIN 0.5, TEMP_MAX 5.0, agent.py:722); llama.cpp
  (server-decision.cpp) refuses only `<= 0`. typed-decisions' choice.11 is 0.1006, so davros's
  probabilities for 11+ option questions sat 0.11 (40 options) and 0.34 (12 options) from laya's.
  davros follows laya for a laya-mode file and llama.cpp otherwise, the same split as max_len.
- Verified: test_gguf_loader_checks 248/248 (planted, clamp off: the laya-file check fails);
  the reviewer's somax2.py on arnold against laya 0.4.15 fp32, typed-decisions F32: 40 options
  8.5e-8, 12 options 1.5e-7 (0.109 and 0.340 before).

### 2026-12-03: old Gemma 1 GGUFs read with today's converter metadata (wip/w8-api8b, row 3-46)

- What: for `general.architecture` "gemma", `tokenizer_load_from_gguf()` types `<start_of_turn>` and
  `<end_of_turn>` CONTROL when the file says NORMAL and defaults `add_space_prefix` to false
  when the key is absent.
- Why: models8's fixture found davros's Gemma 1.1 chat prompt differing from llama.cpp's at
  index 14. Three tokenizers on chat-turns, arnold (gemma-1.1-2b-it Q8_0 from ggml-org; bartowski's
  and lmstudio's files have the same metadata): transformers (google's tokenizer.json via the
  unsloth mirror; its SentencePiece model has add_dummy_prefix 0, both markers special) gives
  `[2, 106, 1645, 108, ...]` and "The capital" as 651 "The"; llama.cpp gives text pieces for
  `<start_of_turn>`, 107 (its EOT auto-detection forces that one to control) then 235248 "▁", and
  714 "▁The"; davros gave text pieces for both and 714. llama.cpp's converter now writes
  add_space_prefix false and the markers CONTROL (conversion/gemma.py:37, base.py:2631); on the
  same weights with that metadata (scratch patch of the header) llama-server's ids equal
  transformers' exactly, and so do davros's after this change. So transformers is right and the
  old files' metadata is the bug; davros follows transformers, not llama.cpp on the old file.
- Verified: test_tokenizer_types 79/79 (planted, gemma1 forced off: 3 checks fail); the probe
  on the real file gives transformers' 30 chat-turns ids and `[2, 651, 6037, 576, 6081, 603]`.

### 2026-12-03: the official BitNet GGUF's chat template replaced at load (wip/w8-api8b, row 3-49)

- What: `tokenizer_load_from_gguf()` replaces a `tokenizer.chat_template` that contains
  `BITNETAssistant: ' + eos_token` with the model card's template (the text of
  `docs/templates/bitnet-b1.58.jinja`, kept in tokenizer_gguf.c; test_tokenizer_types checks the
  two are equal) and logs that it did. `--chat-template-file` still wins (main.c applies it
  after the loader).
- Why: the GGUF's template ends the prompt with `<|end_of_text|>`, so the model starts a new
  document. Measured on arnold (master 1be6938f, ids through /v1/completions, greedy): after
  BOS + "Human: q\n\nBITNETAssistant: " + EOS the top token is BOS at logprob -5e-9, which
  `tokenizer_chat_stops_new()` counts as end of turn: 0 tokens, finish "stop". With
  BOS + "User: q" + `<|eot_id|>` + "Assistant: " (HF tokenizer_config.json, bitnet.cpp's "bitnet"
  format) the answer is "The capital of France is Paris.". The same ids without the EOS also
  answer, but no reference writes that prompt.
- Alternatives: dropping BOS from the chat stops would let the model ramble on a new document;
  documenting `--chat-template-file` (what master did) left the API returning empty answers.
- Verified: test_tokenizer_types 72/72 (planted: without the call, 71/72); server on arnold:
  /v1/chat/completions "The capital of France is Paris.", /v1/config source "gguf".

### 2026-12-03: K-quant tensor-core GEMM on CUDA without F16 copies (wip/w8-cu8, ROADMAP 5.6, 5-41)

- What: `cu_kq_gemm` (cu_kernels.cu) runs Q4_K, Q6_K and Q8_0 weights in their device layouts
  on F16 tensor cores for steps of 8 to CU_KQ_MAX_ROWS (32) rows: a block owns 16 weight rows
  and 8, 16 or 32 input rows, its 4 warps split K, each warp decodes its 16 x 32 weights
  (`load16`) into shared memory as F16 and runs m16n8k16 (two m16n8k8 on Turing) against the
  staged F16 activations, and the warps' partials meet in a fixed order. `mm()` takes it for a
  weight without an F16 copy in place of dequantizing into wtmp and calling cuBLAS
  (`kq_rows`); `same_kernel_rows` lets a step on it grow to 32 rows (`same_rows_w`, per
  weight). `DAVROS_CU_KQ=0` turns it off; never on HIP or below compute 7.5.
- Why: F16 copies take 1.7 to 3x a quantized model's weight bytes and stop at half the free
  memory (make_f16_copies), so on a big model most layers have none, and then every step of 8+
  rows dequantized each weight first: 28 of 56 ms of a 16-row step of SmolLM2-1.7B Q4_K_M on a
  T4 (nsys). T4, 6 interleaved rounds, no copies: 8 / 16 / 24 / 32 rows 50.2 / 56.4 / 61.3 /
  65.8 -> 21.5 / 28.1 / 38.7 / 45.0 ms (with copies: 21.0 / 26.4 / - / 34.4); Q8_0 24 and 32
  rows -42% and -37%. L4: 25.3 / 30.4 / 35.6 / 39.2 -> 14.1 / 18.7 / 24.2 / 28.7 (copies 18.4 /
  22.2 / - / 30.0). Prefill (512 rows) keeps cuBLAS.
- Exactness: a row's sums depend on n only (the K split and the warps' order), not on the
  step's rows or the n tile count: test_cu_ops part 6 (1..32 rows against one row, 3 types)
  and test_cu_model part 17 (32-row and 8-row steps, the same hidden rows); a plant summing the
  warps in another order for 16+ rows fails both.
- Not done: K-quant prefill without copies (dequant + cuBLAS is still faster from about 64
  rows); Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q3_K and Q2_K weights convert to Q8_0 at upload
  (dv_q8_0_source_type) and so take the Q8_0 path.

### 2026-12-03: int8 activations rounded to nearest (wip/w8-cpuk-5115, row 5-115)

- What: `quantize_row_to_i8()` and its AVX2 and AVX-512 copies (`src/math/quantize_i8.c`) round
  to nearest even (`nearbyintf`, `cvtps` under the default MXCSR) instead of truncating. They
  feed the AVX-512 VNNI, VNNI-256 and AVX-VNNI ternary kernels, the NEON dotprod ternary
  kernel, and the Q2_0 VNNI kernels.
- Why: truncation shifts every activation toward zero by half a step on average, a bias that
  adds up over a whole row instead of cancelling. BitNet 2B4T on c7i, one thread, 330 positions:
  relative L2 against the float kernel 0.208 mean, 1.03 worst, 291/330 argmax; rounded 0.039,
  0.246, 317/330; perplexity float 38.395, truncated 39.905, rounded 38.413. The AVX-VNNI tier
  (floki's) gives the same numbers as the AVX-512 one. bitnet.cpp's `quantize_row_i8_s` rounds.
- Verified: test_simd_vnni's scale test now bounds the error by half a step (the truncating
  quantizer fails it).
- Part 2: `parallel_ternary_matmul_packed()`, `tn_preq_prepare()` and
  `parallel_ternary_matmul_packed_preq()` chose the AVX-512 VNNI kernel at compile time
  (`#if TN_HAS_AVX512VNNI`), so on such a build `TN_FORCE_BACKEND`/`--simd` reached only the
  one-thread path (and test_vk_model's AVX2 CPU reference was int8 VNNI on a c7i). They now use
  the backend's `tn_ternary_packed_quant`/`_preq` pair; the AVX-512 VNNI tier gets
  `ternary_matmul_packed_vnni_quant()`. `TN_CALIB_VERSION` 4: old caches timed one kernel under
  several names. test_threading checks the forced kernel's bits on both pool paths.

### 2026-12-03: --expert-stream reads an expert with one xtc_aio_preadn (wip/w8-xtc8c, row 5-58 part)

- What: `start_read` (memory/expert_cache.c) spawns one `expert-read` fiber per expert, which
  issues the expert's three matrix reads (each cut at 64 MiB) with one `xtc_aio_preadn` and
  parks once; before, a fiber per matrix each parked in `xtc_aio_pread`. ReadJob holds the three
  matrices; `pending` is 1 while the fiber runs.
- Why: libxtc 2.5 added `xtc_aio_preadn` for exactly this (report 29.8): a third of the
  spawns, stacks and allocations per miss.
- Test: test_expert_cache's hung-read case counts live `expert-read` procs while the read is
  held: 1 (the old code: 3, fails). e2e_expert_stream 15/15 (arnold, TinyMixtral).
- Not done (rest of 5-58): a whole layer's reads in one batch sorted in file order, and the
  prefill's layer N+1 prefetch on that proc; and the floki figures for both.

### 2026-12-03: --tls-session-tickets, TLS session resumption (wip/w8-xtc8c, row 3-33)

- What: `--tls-session-tickets <s>` (args, `--help`, davros_config.c, `/v1/config`
  `features.tls_session_tickets_s`, WEBUI_GUIDE) sets `xtc_tls_opts_t.session_tickets` and a
  1024-entry `session_cache_size` (TLS 1.2) on the server context. 0, the default, is off.
  Needs `--tls-cert`; at most 604800 (RFC 8446's ticket lifetime cap).
- Why: libxtc 2.5 (report 29.5) made resumption possible; through 2.4 it was off with no knob.
- Key: none loaded, so libxtc's backend makes a per-process key; a restart ends every session.
  Loading a shared key (`xtc_tls_ctx_set_ticket_keys`, for several servers behind one address)
  and rotating it are not done: no one has asked for a fleet behind one name.
- Test: e2e_tls reconnects with `openssl s_client -sess_out`/`-sess_in`: New without the flag,
  Reused for TLS 1.3 and 1.2 with it; a tree that never sets the options fails the second check.

### 2026-12-03: --isolate-engine step buffers are unnamed memfds (wip/w8-xtc8c, row 2-25)

- What: `iso_shm_*` (backend/isolate.c) make each part's step buffers with `memfd_create`
  (FreeBSD `SHM_ANON`; elsewhere a POSIX object unlinked the moment it is made) and send the fd
  with ISO_PART_CREATE through `xtc_xproc_send_fd`; the child takes it with
  `xtc_recv_match_ex` and an `out_info` (any other receive closes it), maps it and closes it.
  The name in IsoPartReq, and the unlink-after-create dance, are gone; a restart's renew sends
  the new object's fd the same way.
- Why: report 27 (fd passing) shipped in libxtc 2.5. The named objects lived from create to the
  child's open, so a server killed in that window left one (the start-up sweep covered Linux).
- Test: e2e_isolate_engine checks `/proc/<child>/maps` names `/memfd:davros-iso`, not
  `/dev/shm/davros-iso-*` (4 cases); the previous isolate.c fails all 4.
- Not changed: `xtc_slab` `SHARED_MEMORY` (the ROADMAP's other option) opens by name, which is
  what this removes; the sweep stays for objects an older server left.

### 2026-12-03: the SIMD pool turns on xtc_par's contended window (wip/w8-xtc8c, report 33)

- What: `threadpool_create_ex` sets `xtc_par_opts_t.contended_ns` to 1 s (`TP_CONTENDED_MS`;
  `DAVROS_POOL_CONTENDED_MS` overrides it, 0 turns it off): when a pool thread loses its core
  twice 5-50 ms apart, every thread polls `spin_ns / 6` (50 us) for the next second.
- Why: decode lost about 5% to davros's old pool on a shared core because `xtc_par` polled
  300 us there too. c7i.4xlarge, 8 threads on CPUs 0-7, SmolLM2-1.7B Q8_0, busy loop on CPU 3,
  6 interleaved rounds: off 26.06, 20 ms 26.67, 100 ms 27.57, 1 s 28.54 tok/s (+9.5%, every
  round; a confirmation run of the committed default 26.07 against 28.55). Quiet host, 6 rounds:
  every arm 35.25-35.28 (A/A 35.25/35.26). libxtc's own worry, a stray burst opening the window
  for nothing: 2 ms on CPU 3 every 1.1 s, 8 rounds, 1 s read 35.17 against 35.26 off, inside
  the quiet rounds' 34.89-35.35. libxtc keeps it off by default because a 1 s window lost 14.6%
  on 19 of 50 stray-fired runs of its 100-200 us dispatch benchmark; davros's decode
  dispatches did not show that.
- No unit test: the window changes only poll lengths, so a test that fails without it is a
  timing test on a shared core; the A/B above (the window-off arm is the plant) is the evidence.
- Not measured: floki (hybrid P/E cores) and wixa (ARM); a pool sharing a core with another
  davros engine (`--engines N` pins them apart).

### 2026-12-03: /metrics device and pool counters in libxtc's registry (wip/w8-xtc8c, report 31)

- What: the hand-written blocks of `handle_get_metrics` (device threads' busy, jobs and
  idle-with-work time, the SIMD pools, GPU busy time and submits, the prefill device, split
  parts, `--placement data`) are gone. `metrics_mirror` (api/metrics.c) keeps a libxtc counter
  per series, a family with `scale = 1e-9` for the `_seconds_total` ones (libxtc 2.6), and
  before each scrape `devices_metrics_mirror` adds what each owner's total gained since the last
  scrape (a total below the last one, an owner that started again, is added whole). The page's
  names, labels and help are unchanged; seconds now carry every nanosecond.
- Why: report 31's scale was the only reason these stayed hand-written. The owners (device
  threads, backend modules that link no libxtc) keep their own totals and libxtc has no counter
  "set" (deferred to 3.x, KNOWN_ISSUES), so the per-scrape delta is libxtc's recommended shape.
- Test: test_metrics `mirror` (scaled render, a second label tuple, a restart, fini removes them);
  plants (no scale; a restart's total ignored) fail it.

### 2026-12-03: libxtc v2026.12.03 (wip/w8-xtc8c)

- What: the submodule moves from v2026.11.29 (`f51a282c`, ABI 2.4.0) to v2026.12.03
  (`39e010bb`, ABI 2.6.0), which answers reports 26-35. No davros API change is forced: gcc and
  clang build with 0 warnings, and every test passes. `tests/e2e_crash_dump.sh` gains two cases:
  `DAVROS_TEST_FAULT=pool-segv` faults on an `xtc_par` worker (the SIMD pool) and
  `blocking-segv` on a blocking-pool thread (where a GPU step's wait runs); both now write the
  crash dump (report 34). The CHANGELOG lines that said those crashes leave no dump are gone,
  and the ones that said `--expert-stream`'s reads are buffered (report 30) and libxtc's files
  are inherited (report 32) are corrected.
- Why: the release fixes defects davros reported (30, 32, 34, 35) and adds what the next rows
  use (fd passing, `forward`, `xtc_aio_preadn`, TLS resumption, counter scale, the contended
  window).
- Caveat: when two pool threads fault at once, libxtc's handler re-raises the second fault with
  the default action while the first is still writing, so the dump stops after its banner
  (libxtc gap draft in /scratch/davros/w8-xtc8c). The test makes one thread fault.

### 2026-12-02: the placement probe's concurrent steps on the blocking pool (wip/w8-xtc8, ROADMAP 2.8)

- What: `cli/device_setup.c probe_concurrent` (data mode's drag, `--placement auto`'s rounds)
  runs its two devices' halves with `xtc_blocking_submit` and waits on an `xtc_future` each,
  as the bandwidth probe does (`hardware_profile.c bw_run_all`); its two `pthread_create`s
  went. A half the pool refuses is not run (its time reads 0, as when a thread did not start).
- Test: e2e_gpu_split's data-mode case checks the "both devices at once" line has a step time
  for each device.

### 2026-12-02: GPU module waiter threads move into the host (wip/w8-xtc8, ROADMAP 2.9, backend ABI 14)

- What: the Vulkan module (drivers without SYNC_FD export) and the CUDA module no longer run a
  waiter thread per device that waits on the runtime and writes an eventfd. A module's begin
  hands the host a bounded wait instead, `DvHost.wait_offload(fn, arg)` with
  `fn(arg, timeout_ns)` (0 done, 1 not yet, -1 failed): `vkWaitForFences` with the timeout on
  Vulkan; on CUDA, which has no timed event wait, a `cudaLaunchHostFunc` queued after the
  step's end event signals a condition variable that fn waits on with a timeout, then
  `cudaEventQuery`. The host takes the wait only inside `dv_part_begin` (the batch core's
  call); every other begin caller (probes, the isolate child, earlier parts) gets none and the
  module waits in end. The engine's gpu-fence proc runs fn through `xtc_blocking_run` in
  100 ms slices (`engine.c wait_fence`), so a kill or shutdown waits one slice at most.
  `DvFence` (fd or fn) replaces the fence fd in `batch_core_run`, `CoreSubmit` and
  `EngineFenceMsg`. Modules of ABI 12 still load and hand out their eventfd.
- Why: ROADMAP 2.9 / row 2-08. The modules link no libxtc, so the waits move to the host, and
  libxtc's blocking pool does the waiting: no dedicated thread anywhere.
- Pool capacity: one module wait per process at most (one fence per engine, GPU parts only in
  engine 0), so one blocking-pool thread of max(4, CPUs).
- Tests: test_backend_load (ABI 12 fake module's fd step), test_vk_model part 11 (host wait,
  failure), test_cu_model part 7 and the graph replays (one host function per step), DST
  (module waits in a quarter of the runs, sliced).

### 2026-12-02: LoRA adapters hot-swapped through xtc_rcu (wip/w8-xtc8, ROADMAP 2.13)

- What: `engine/lora_registry` follows `model_registry`'s shape: the adapters are an
  immutable table behind an atomic pointer, lookups run in a read side of the registry's own
  `xtc_rcu` domain and take a reference (CAS while refs > 0), writers serialise on one
  `xtc_amutex`, build the next table, publish it and retire the old one. Retired tables and
  entries go to libxtc's reclaimer thread (`xtc_rcu_retire_async_d`, falling back to
  `xtc_rcu_retire_d`), so no reader and no loop thread frees adapter arrays (the old code sent
  frees to the blocking pool). `LORA_REG_REPLACE` / `POST /v1/lora/load {"replace": true}`
  swaps in one publish; the new entry keeps the default and pinned marks.
- Why: ROADMAP 2.13 ("load, unload and swap ... LoRA adapters while serving ... through
  `xtc_rcu`"). Models already used it; adapters took an amutex per lookup and had no swap.
- Tests: test_lora_registry's `test_swap_under_readers` (3 reader threads, 3000 swaps,
  ~0.5M acquire/read/release, ASan): freeing the old table without a grace period gives a
  heap-use-after-free in `lora_registry_acquire` 3 runs out of 3. e2e_lora: a swap during a
  200-token request.

### 2026-12-02: admit on second hit in the KV block cache (wip/w8-xtc8)

- What: `--prompt-cache-admit first|second` (default first). With `second`, `KvPool` keeps a
  third free list, probation, for registered blocks seen once, and `kv_pool_alloc` evicts
  from it before the LRU. A block is admitted to the LRU when it is taken from the cache
  (`kv_pool_take`), when another sequence registers the same key (the twin), when the batch
  core preempts the job holding it (`kv_pool_keep`), or when it is registered again after
  being handed out: an `xtc_bloom` of the hashes registered (four pools' worth at 1%, then a
  fresh filter) remembers it. `/v1/config` `features.parallel.kv_block_admit`.
- Why: ROADMAP's libxtc facilities list (`xtc_prob` for "admit on second hit"). In the paged
  pool the block cache is the only reuse path, so a literal doorkeeper (register only on the
  second sight) would make every prefix's second request recompute it (a chat's second turn
  recomputes the first); a KV block costs nothing to insert once computed, so only the
  eviction order changes (2Q's A1in/Am split).
- Measured: SmolLM2-135M, `--parallel 2 --prompt-cache-mb 16`, a prompt twice, 8 one-offs,
  the prompt again: 272 of 286 tokens reused with `second`, 16 with `first`
  (tests/e2e_parallel.sh).

### 2026-12-03: test_vk_model sizes a wide-head model's projections (wip/w8-vk8-q3m, row 5-118)

- What: `cpu_weights()` in `tests/test_vk_model.c` takes the head width from
  `attn_head_dim` when the model has QK-norm (as `head_width()` in vk_model.c and
  test_cu_model.c do), so wq is dim x n_heads*hd and wo n_heads*hd x dim.
- Why: Qwen3-0.9B-A0.6B Q4_K_M has 16 heads of 128 on a width of 1024, so its wq holds 2048 rows.
  The reference dequantized only the first 1024 of them (and wo as 1024 x 1024), and the CPU ran
  on a half-garbage wq: single rows 1.54 relative L2, 6 failures, on the UHD 630 and llvmpipe.
  The GPU was right. With the fix: 6.1e-5, 391/391.
- Affected: tests/test_vk_model.c only.

### 2026-12-03: CUDA's f32-activation GEMV stages its activations (wip/w8-cu8, ROADMAP 5.5, 5-112)

- What: `gemv_kernel` (F16, BF16 converted at upload, and K-quant weights below 8 rows) stages a
  32-chunk tile of each input row in shared memory for the block's 8 warps (was 4), and a warp
  owns 1, 2 or 4 weight rows by input rows (`g_gemv_wr` {1, 2, 2, 4, 4} for R 1, 2, 4, 8, 16;
  `DAVROS_CU_GEMV_WR` tunes it, as `DAVROS_CU_Q8_WR` does for the Q8_0 kernel, which now shares
  the parser). CU_GEMM_ROWS stays 8: cuBLAS still wins from 8 rows on a T4.
- Why: each warp read every input row's f32 activations from global memory for its one weight
  row, so at 2-7 rows the step read R x n floats per weight row and was bound by those reads, not
  the weights (T4 F16: 34 ms at 4 rows, against 21 at 8 on cuBLAS; Q4_K_M took the same time
  with a third of the bytes). T4, 6 interleaved rounds: SmolLM2-1.7B F16 4 rows 35.09 -> 18.63
  ms (-46.9%), 7 rows -58.4%, 1 row -3.4%; Q4_K_M 4 rows -54.3%, 1 row -15.9%; 8 rows, the
  512-row prefill and Llama-3.2-1B Q8_0 (dp4a GEMV) within 0.4%.
- Exactness: each output is still the lane's chunks in chunk order, then `warp_sum`; the outputs
  of test_cu_ops part 5 (4 weight types, rows 1..16) equal the old kernel's byte for byte.

### 2026-12-02: the CPUID cache probe gives each CPU 200 ms (wip/w8-plat8, row 4-28)

- What: threading/cache_probe.c's CPUID path (every host without Linux sysfs or Windows' cache
  report: FreeBSD, illumos, Intel macOS) pinned a thread to each CPU in turn and joined it with no
  timeout, so a CPU that never ran the thread (nuc 2026-12-02: another session's test spun in
  soreceive in the kernel) stopped every davros start, `--version` included. The walk now runs
  only on a hybrid part (CPUID.07H:EDX[15]); other x86 CPUs answer leaf 4 alike and are read once
  on the calling CPU. The walk's thread signals an xtc_notify after each CPU; the caller waits
  CACHE_PROBE_CPU_TIMEOUT_MS (200) per CPU, and on a timeout logs the CPU, keeps what was read and
  detaches the thread (the walk is on the heap, reference-counted). tn_cache_probe_cpuid() and the
  davros.cache_probe.cpu injection point let test_cache_probe make the second CPU stall.
- Not here: libxtc's FreeBSD xtc_topology lists every online CPU, not the process's cpuset
  (report 35), so `cpuset -l` does not keep the walk off a CPU either.
- Verified on arnold (x86 Linux, gcc and clang): test_cache_probe 35/35, the walk with CPU 2
  stalled for 1000 ms returns in 207-210 ms with the first CPU's L1d; with the caller planted to
  keep waiting on a stalled CPU it takes 1008 ms and the test fails.
- Affected: src/threading/cache_probe.c, include/threading/cache_probe.h, tests/test_cache_probe.c.

### 2026-12-02: AArch64 portable build with a dotprod kernel copy (wip/w8-plat8, ROADMAP 4.1)

- What: `make dist` and `cmake -DDAVROS_DIST=ON` on Linux AArch64 build at `-march=armv8-a
  -mtune=neoverse-n1` (libxtc too) and compile KERNEL_TUS twice, at that baseline and with
  `-march=armv8-a+dotprod`; kernel_copies.h names the second copy `dotprod` (TN_KERNEL_COPY 2 on
  AArch64), kernel_dispatch.c picks it from cpu_features' HWCAP bit. ternary_matmul_packed_dotprod.c
  gets the dotprod flag in the dist build and simd_dispatch.c and cpu_features.c see it
  (TN_FORCE_DISPATCH_DOTPROD). TN_CPU_DISABLE gains DOTPROD (tn_isa_disabled(), read on every
  architecture), so the baseline copy can run on any AArch64 host; golden_regression checks both.
- Why -mtune=neoverse-n1: with gcc 14's generic tuning the whole tree ran Qwen2.5-1.5B Q4_K_M
  prompts at 74 tok/s against `make release`'s 85 on wixa (Cortex-X1C class); the flags of the
  dotprod copy alone (+fp16, armv8.2-a, -mtune=native on the copy) did not move it, the copy
  mechanism alone (release flags with two copies) gave 83, -mtune=cortex-x1 or neoverse-n1 on the
  whole tree gave 84-85. Tuning emits no instruction above the -march floor.
- Verified on wixa (WSL2, Linux aarch64, gcc 14.4; cmake with clang 21): dist builds with 0
  warnings, "Model kernels: dotprod" and "baseline" with TN_CPU_DISABLE=dotprod, golden 30/30 on
  the dist binary; the .base.o copies have no sdot, the .dotprod.o ones 48-144 each. qemu-aarch64
  -cpu cortex-a72 (ARMv8.0): the dist binary runs its baseline copy and answers Paris, a `make
  release` binary dies with SIGILL. bench_pp pp256 4 threads (dist, its baseline copy, release):
  Q4_0 0.5B 129 / 88 / 131, Q4_K_M 1.5B 83 / 33 / 85, Q8_0 135M 835 / 432 / 873 tok/s. `make test`
  149 binaries: all pass except test_cmd_exec, _gaps and _rlimits, which fail the same on master
  (wixa is NixOS: no /bin/cat).
- Affected: Makefile, CMakeLists.txt, include/math/kernel_copies.h, src/math/kernel_dispatch.c,
  include/core/isa_check.h, src/core/isa_check.c, src/math/cpu_features.c, src/math/simd_dispatch.c,
  tests/golden_regression.sh, tests/test_isa_check.c, docs/RELEASING.md.

### 2026-12-02: e2e_gpu_split refuses a non-F16 model (wip/w8-vk8-p110, row 5-110)

- What: `tests/e2e_gpu_split.sh` reads general.file_type from the GGUF header and exits 2 unless
  it is 1 (mostly F16); CI's Vulkan job downloads SmolLM2-135M-Instruct-f16.gguf for it instead
  of passing the Q8_0 file.
- Why: with SmolLM2-135M Q8_0 the script failed 3 checks on every run (arnold, UHD 630 + llvmpipe,
  and llvmpipe alone as on CI). (1) "split reply differs from the CPU's": the CPU runs Q8_0
  projections on 8-bit activations (q8_0_act), the GPU on f32 ones wherever its integer dots are
  not "accelerated" (UHD 630 and llvmpipe report integerDotProduct4x8BitPackedSignedAccelerated
  false), and the golden reply's token 11 is a near tie (CPU " that" -1.188 against " known"
  -1.301; the split -1.315 against -1.223). Not a bug: every --gpu-layers count (1, 4, 12, 30),
  DAVROS_VK_KV=f32 and DAVROS_VK_IDOT=0 give the GPU's text; DAVROS_VK_IDOT=1 (8-bit activations
  on the GPU too) gives the CPU's at 1 and 12 layers. (2, 3) the llvmpipe check pins 1.5 GB of
  free RAM so that the F16 part (1.09 GB on llvmpipe) leaves too little for data mode's CPU copy
  (0.37 GB needed, 0.36 free); the Q8_0 part is smaller, data fits, auto picks ['cpu0', 'gpu0']
  and caches it. Both checks assume the F16 file, as the header comment already said.
- Verified: arnold, master 82d367a8 + this: the Q8_0 file exits 2 with the reason; the F16 file
  18/18 twice. shellcheck: no new findings (6 before and after). The CI YAML parses.

### 2026-12-02: CUDA on Windows (wip/w8-plat8, ROADMAP 4.6)

- What: `src/cuda/cu_model.c` builds without its step waiter on Windows (`CU_WAITER` 0: no eventfd
  or pthreads there; begin hands out no fence, end waits for the step), `cu_backend.c` exports
  `davros_backend_entry` with `__declspec(dllexport)`, CMake names the module `davros-cuda.dll` on
  Windows and gives it libxtc's compat include path under MSVC (as the OpenVINO and test modules).
  test_cu_model's part 7 checks that Windows hands out no fd; the CUDA tests time with
  `timer_now_us` (no `clock_gettime` in MSVC's CRT). e2e_gpu_split sums with awk (Git Bash has
  no bc).
- Verified on EC2 g4dn.xlarge (Tesla T4, sm_75), Windows Server 2022 ami-01de10b5f0b219804,
  driver 576.57 (TCC), CUDA 12.9.1, VS 2022 Build Tools: 0 warnings; test_cu_model 246/246,
  test_cu_ops and test_cu_prefill pass; e2e under Git Bash with E2E_DEVICE=cuda: gpu_split 14/14,
  gpu_spec 12/12, moe_split 6/6 (Qwen3-0.9B-A0.6B Q4_K_M), golden_regression 29/29,
  completions 8/8, sampling_api 42/42, utf8 14/14, json_mode 26/26; test_cu_model's part 14 on
  the MoE model 17/17. ctest 155/155 on the branch rebased onto 730deb2c, with the Llama 4
  reference and kv_disk fixes (rows 4-26 and 4-27; both failed on master's own MSVC build).
  Linux: CUDA (sm_75, sm_89) and HIP modules build with 0 warnings. Decode on the T4,
  SmolLM2-135M: F16 326 tok/s, Q8_0 427 (CPU, 4 threads: 80 and 93).
- Affected: src/cuda/cu_model.c, src/cuda/cu_backend.c, CMakeLists.txt, tests/test_cu_model.c,
  tests/test_cu_prefill.c, tests/e2e_gpu_split.sh.

### 2026-12-03: decoder embeddings and causal rerank as batch-core rows (wip/w8-batch2-emb, ROADMAP 3.21, 5.9)

- What: `GenerationParams.pool_out/pool_mode` make a job prompt-only: gen_session runs its
  prompt and samples nothing (`gen_session_row_pools` names the rows to pool), and the batch
  core passes those rows to `transformer_forward_multi_rows` (`SpecBatchScratch.row_hidden/
  hidden_out`), which writes their final-norm hidden states before the head; `consume_session`
  sums (mean) or copies (first, last) them into `pool_out`. The prefill device takes no such job.
  The server (`api_embeddings_batched`, `api_rerank_batched`: a decoder model, `--parallel` > 1,
  no device parts) admits one ENGINE_JOB_BATCHED job per input or document through
  `batched_wait` (at most the engine's slots at a time, every message drained per wake), then
  `embed_pool_finish` (mean, L2) or `embed_rank_finish` (rank head) finishes each.
- Why: an embeddings or rerank request on a chat-capable model was one exclusive job and stopped
  every generating stream until it finished.
- Affected: transformer/{forward,gen_session,embed}.c, engine/batch_core.c, api/{embeddings,
  rerank,http_server}.c, include/{transformer/{gen_params,gen_session,embed}.h,
  speculative/spec_scratch.h, api/{embeddings,rerank}.h}, tests/{test_batch_core_pool.c,
  e2e_rows_beside_gen.sh}.

### 2026-12-03: encoder requests share encoder passes (wip/w8-batch2-enc, ROADMAP 3.21)

- What: `ENGINE_JOB_ENCODER` (engine.h): exclusive, started as a group. `gather_riders`
  (engine.c) takes the encoder jobs at the queue head when one starts (at most 64), links them
  through `EngineJob.ride`, sends each STARTED; riders hold no units and finish at the device
  job's DONE. The hang watchdog reads progress from any job of the group. The server's
  `run_exclusive` runs a group by API (`api_{embeddings,rerank,systemone}_run_group`): every
  input of the group's jobs end to end through the encoder passes; the passes stop once every
  job asked to stop. Encoder models only; decoder embeddings and causal rerank stay exclusive.
  The DST makes a third of its runs' exclusive jobs encoder jobs (encoder_run).
- Why: ROADMAP 3.21 "batched with other encoder work": concurrent requests ran one at a time.
- Affected: engine/engine.c, include/engine/engine.h, api/{embeddings,rerank,systemone,
  http_server}.c, include/api/{embeddings,rerank,systemone}.h, tests/{test_engine.c,
  dst/engine.c,e2e_encoders.sh}.

### 2026-12-03: MLA and Qwen3.5 KV on the paged pool (wip/w8-batch2, ROADMAP 3.3)

- What: `KvPoolShape` (kv_pool_create_shaped): a pool of other layers and heads than cfg's,
  optionally K only; `kv_pool_shape_for` picks a model's shape: absorbed MLA one F32 [latent |
  rope key] row per layer and position (K only), split MLA cfg's K/V heads plus one whose K row
  holds the rope key, Qwen3.5 F32 rows of attn_head_dim for its full-attention layers only
  (pool layer = layer / interval). `RunState.kv_row_floats` is the pool's row width. The
  attention code reads and writes through accessors (mla_k_row/v_row/rope_row/latent_row,
  q35_k_row/v_row) that take the contiguous layout without a block table. Paged slots allocate
  no caches of their own (`mla_run_state_alloc_ex`, `q35_run_state_alloc_ex` with_kv 0).
  `batch_core_paged` takes MLA and Qwen3.5; Mamba and Nemotron-H stay contiguous.
  `BatchCore.recurrent`: a recurrent model on the pool reuses and registers no prompt blocks
  (job_cache), so a preempted job recomputes from position 0. `kv_bytes_per_token` counts
  split MLA's extra head, so the pool matches the budget.
- Why: ROADMAP 3.3 "the remaining paths on the pool": block reuse (MLA), estimate admission
  and preemption (both) for these models.
- Affected: kv_cache/{kv_pool,kv_strategy}.c, include/kv_cache/{kv_pool,kv_strategy}.h,
  include/core/{run_state,moe_config}.h, core/{mla_run_state,qwen35_run_state}.c,
  transformer/{mla_attention,qwen35_attention}.c, engine/batch_core.c,
  tests/{test_kv_pool,test_forward_batch,test_gguf_loader_checks,test_batch_core_slots,
  test_batch_core_preempt}.c, tests/e2e_parallel.sh.

### 2026-12-02: `--max-queued-tokens` (wip/w8-batch, ROADMAP 3.6)

- What: `EngineJob.prompt_tokens` (http_server.c `prompt_token_estimate`: token ids exactly,
  text at 4 bytes a token, since the request proc does not tokenize) joins the engine's prompt
  backlog at admission (`backlog_join`) and leaves it when the job's prompt has run
  (`flush_core_pieces` once the session is past its prompt; `finish_job`) or the job leaves
  unrun (`hand_back`). `backlog_refuse` answers 503 when the backlog is at
  `EngineShared.max_queued_tokens`, with `retry_after_s` = ceil(backlog / rate), 1..60 s,
  where rate = prompt tokens drained over the time the backlog was not empty (1 s before any
  drained); the message names the backlog, the cap and the rate, never the prompt. Per engine
  (each `EngineShared` its own backlog and cap; served models copy engine 0's cap).
  `send_error_retry` writes the header; `error_type` makes it `rate_limit_error`. `/v1/config`
  `features.max_queued_tokens`, `/metrics` `davros_queued_prompt_tokens`, `davros config` key.
- Why: ROADMAP 3.6 "token-based 503 with Retry-After"; vLLM's `max_num_queued_tokens`.
- Affected: engine/engine.c, include/engine/engine.h, api/{http_server,served_model,api_info}.c,
  cli/{args,main}.c, config/davros_config.c, include/{cli/args,api/server_config}.h,
  tests/{test_engine,test_args}.c, tests/e2e_parallel.sh, docs/WEBUI_GUIDE.md.

### 2026-12-02: `--admission estimate|reserve` (wip/w8-batch, ROADMAP 3.6)

- What: `BatchCoreOptions.admission`. Estimate (the default; the paged pool's behaviour since
  2026-11-17): a job starts once the pool has blocks for its known tokens plus one spoken for
  per running job; when a block runs out the newest running job is preempted. Reserve
  (`kv_make_room`): a job starts only when its end (`blocks_at_end`: prompt plus max_tokens,
  at most one context) fits beside every running job's end, so `plan_blocks` always finds a
  block and nothing is preempted; a lone job starts whatever its end (the pool holds one
  context). `batch_core_paged()` decides paged before a core exists; contiguous slots (MLA,
  `moe_is_recurrent`, device parts) always reserve, and `batch_core_admission_refusal()` names
  why estimate cannot run there. The server refuses an explicit `--admission estimate` for such
  a primary model at start (`admission_check`, TN_ERR_INVALID_CONFIG) and for such a
  `--serve-model`/`--models-dir` model at load (per model); unset, each core takes estimate
  where paged and reserve where contiguous. `/v1/config` `features.parallel.admission`;
  `davros config` key `admission`.
- DST: the fake core reserves in half of the paged runs; invariant I11 (no preemption with
  reserve); planted bug 14 (reserve admits as estimate) is caught. (Bug 13 and I10 are
  wip/w7-eval's.)
- Why: ROADMAP 3.6; the lead's 2026-12-02 rules (refuse, never ignore; per model; DST both
  modes).
- Affected: engine/batch_core.c, include/engine/batch_core.h, api/{http_server,served_model,
  api_info}.c, cli/{args,main}.c, config/davros_config.c, include/{cli/args,api/server_config}.h,
  tests/{test_args,test_batch_core_preempt,e2e_parallel.sh}, tests/dst/{engine,fake_core}.c,
  Makefile (DST_BUGS), docs/WEBUI_GUIDE.md.

### 2026-12-02: Nemotron-H on the batched rows path (wip/w8-batch, ROADMAP 3.1)

- What: `nemotron_h_forward_multi()` (transformer/nemotron_h.c) runs rows of several sequences:
  rows grouped into runs (one state each, adjacent, consecutive positions), the projections,
  router, latent MoE and experts once over all rows, the Mamba-2 conv and scan per run
  (`mamba2_forward_runs`, transformer/mamba2.c; `mamba2_forward_rows` is its one-run case), and
  attention writing every run's K/V before any row reads, each row over its own causal length.
  `nemotron_h_forward_rows` is the one-run case of the same `stack_runs`. A call over several
  sequences takes per-thread scratch, so the batch core's slot states carry one row's.
  `transformer_forward_layers` runs the stack as one unit; `run_state_alloc_model` gives no
  generic KV; batch_core adds each slot's sequence state (`slot_nemo`, slot 0 included);
  `run_state_kv_reserve`/`_release` commit and release its KV (`NemotronHState.n_attn`,
  `n_kv_heads`, `head_dim`).
- Why: Nemotron-H served one request at a time (ROADMAP 3.1).
- Measured: Nemotron-3.5-Bolt-74B-A9B-24GB on a c7i.4xlarge (8 threads), 4 concurrent greedy
  requests of 24 tokens: 5.7 -> 8.7 tok/s (2 rounds interleaved against master); text equal
  alone and batched (4/4).
- Still refused: --lora, --draft-model, --device, --remote-layers (startup), the CPU backend's
  parts, --imatrix-collect, --fit-measure, the trellis Hessian. Prefill keeps the multi-token
  IQ2_XXS expert kernel gap (ROADMAP's Nemotron-H row).
- Affected: transformer/{nemotron_h,mamba2,forward}.c, core/{run_state,qwen3moe_run_state}.c,
  engine/batch_core.c, cli/main.c, backend/cpu_backend.c, quant/*, api/{http_server,
  served_model}.c, tests/test_gguf_loader_checks.c.

### 2026-12-01: Qwen3.5 on the batched rows path (wip/w8-batch, ROADMAP 3.1)

- What: `qwen35_attention_forward_rows()` (transformer/qwen35_attention.c) runs rows of several
  states, as the dense, Qwen3, MLA and Mamba rows paths do: the projections once over all rows,
  the per-token work per row through helpers the one-row path now calls too (`q35_full_qk`,
  `q35_full_store`, `q35_full_head`, `q35_linear_gate`, `q35_conv_channel`,
  `q35_linear_qk_norm`, `q35_delta_head`, `q35_gated_norm_head`). Full attention writes every
  row's K/V before any row reads, then heads over the pool; linear attention runs the conv per
  channel and the recurrence per v-head over the pool, rows in order. `attention_forward_multi`
  dispatches to it; `transformer_forward_multi_supported` admits Qwen3.5 (not the PrismML Q2_0
  files, which have no batched head). `run_state_alloc_model` gives a slot its q35 state; the
  batch core keeps such slots unpaged with speculative decoding off (`moe_is_recurrent`).
  `kv_strategy_bytes_per_token` counts the full-attention layers only, and
  `run_state_kv_reserve`/`_release` commit and release the q35 caches (`RunState.q35_head_dim`).
- Why: Qwen3.5 served one request at a time and prefilled token by token (ROADMAP 3.1).
- Measured (c7i.4xlarge, 8 threads pinned, idle, 4 rounds interleaved against master 28065fe0):
  Qwen3.5-0.8B Q8_0 bench_parallel --parallel 4, 4 clients x 64 tokens 41.8-42.7 -> 135.8-136.7
  tok/s; 1 client 42.2-42.5 -> 53.6-54.3 (a 22-token chat prompt prefilled in one pass instead of
  token by token); CLI decode of one request 55.4-55.6 -> 55.7-55.9 tok/s
  (evidence/3-03-rounds-c7i.txt in the worker's scratch); --perplexity 10x512 99.2 -> 8.8 s (Q4_K_M 78.1 -> 21.3 s), PPL unchanged; greedy text
  equal alone and batched (4/4).
- Still refused: the CPU backend's parts, --imatrix-collect, --fit-measure, the trellis Hessian,
  the speculative verify (`transformer_forward_batch`).
- Affected: transformer/{qwen35_attention,attention,forward}.c, core/{qwen35_run_state,
  qwen3moe_run_state,run_state}.c, kv_cache/kv_strategy.c, engine/batch_core.c,
  backend/cpu_backend.c, quant/{fit_measure,imatrix_collect,trellis_hessian}.c, api/{http_server,
  served_model}.c, tests/{test_forward_batch,test_gguf_loader_checks}.c.

### 2026-12-02: 8-bit KV cache on CUDA (wip/w8-cu8, ROADMAP 5.5, 5-96)

- What: `--kv-type i8` (and `i4`, which takes 8 bits on a GPU) keeps a CUDA part's KV as int8
  codes with an F16 scale per 32 elements of a head's row, Vulkan's `kv_store.comp` rule; the
  scales are two more allocations (`CuKvScales`) at element offset / 32. `cu_kv_store`,
  `cu_attention` and `cu_attention_rows` take the scales (NULL: F16); the one-row kernel decodes
  to f32, the prompt-run kernel into its F16 tiles (`kv_q8_to_h8`, saturating at +-65504).
  `cu_model_kv_bytes_per_pos` counts 17/32 of F16's bytes; `fixed_bytes` reserves 4 KV
  granules. The module reads `DvHost.kv_type` (ABI 11), so no ABI change; `DAVROS_CU_KV=q8|f16`
  overrides it for tests. `/v1/config` gains `features.device.kv_type` and each list part's
  `kv_type` (`device_note_kv_types`), because QK-norm models keep F32 on the CPU
  (`runtime.kv_type`) while the GPU holds 8 bits.
- Why: decode at long contexts reads the KV; 8 bits cut SmolLM2-1.7B's decode at 4096
  positions by 8-23% on a T4 and double the context `--parallel 16` fits.
- Tests: test_cu_ops (codes and scales against the rule; the kernels on an 8-bit cache with a
  zero element, an all-zero block and an element past F16's range); test_cu_model part 16 (KL
  against F32 within 2x the CPU i8 cache's, or a fixed bound on QK-norm models; parts 12 and 13
  again on the 8-bit cache); e2e_isolate_engine's kv checks.

### 2026-12-02: split decode attention in fixed 256-position chunks (wip/w8-cu8, ROADMAP 5.5, 5-31)

- What: split attention (steps of up to 16 rows) cuts a slot into 256-position chunks up to
  131072-position slots (at most 512), and a step launches only the chunks its longest context
  reaches; the CUDA graph key holds the chunk count. The partials buffer grows with the slot;
  `part_layout` counts it.
- Why: the chunk was slot / 32, so at server slot sizes one row of an 8-KV-head model ran 8 to
  16 blocks on 40 SMs (48 GB/s of a T4's 276). Llama-3.2-1B, one row at 4096 positions: 16-23%
  faster. Decode attention at 2+ rows was already at 79-89% of the read ceiling, so
  flash-decoding beyond this is not planned.
- Exactness: an empty chunk's partial (A 0, M -1e30, L 0) changes no bit of the reduce
  (test_cu_ops: every chunk and only the reached ones give the same bits).

### 2026-12-02: wip/w7-eval review fixes (eval harness, watchdog tests)

- What: check_eval.sh matches fixtures by `model_sha256_16MiB` and exits 2 when nothing ran;
  `--eval-vectors` warns on a different head hash (`sha256_file_head_hex`); a case's own
  `mean_kl` (`eval_case_pass`); a 3.6k-token `recall` case and host-spread limits for the two
  SmolLM2 fixtures (`host_spread`); eval_vectors.py asks for every prefix; eval_sets.py
  `--compare` (McNemar) and two grader fixes, run by `make test`; the eval tools stop their
  server in the signal handler; the vision pipeline, the image injection and the PRM judge
  report progress to the hang watchdog; e2e_server_io sends a long prefill under
  `--step-timeout 3`; the report's stale text and the Qwen3-30B-A3B floki run.
- Why: the review (/scratch/davros/reviews/w7-eval.md, F2-F15).
- Affected: tests/check_eval.sh, src/eval/logprob_vectors.c, include/eval/logprob_vectors.h,
  src/cli/eval_cmd.c, src/core/sha256.c, tests/eval/{cases.json,smollm2-*.json},
  tools/{eval_vectors,eval_sets,frontier,test_eval_sets}.py, Makefile, src/multimodal/
  {vision_pipeline,vision_bridge}.c, src/reasoning/{prm,mcts}.c, src/api/http_server.c,
  src/cli/main.c, tests/{e2e_server_io,e2e_completions}.sh, tests/test_{eval_vectors,mcts,
  config_cmd}.c, docs/EVAL.md, docs/reports/eval-2026-11-29.md.
- Not done: long cases and host-spread limits for the other 14 fixtures (inventory 1-03).

### 2026-11-30: the hang watchdog counts an exclusive request's forward passes (wip/w7-eval)

- What: `GenerationParams.progress` (generate_ex stamps it after each prompt chunk and each
  token), `EngineJob.progress_ns` and `engine_job_progress()`; the engine's hang deadline for
  an exclusive device job runs from its last progress report. `DAVROS_TEST_STALL_MS` (test
  only) makes a marked request's device step stall.
- Why: without `--parallel`, one request is one device job, and a long request on a slow host
  ended the server with exit 70 at `--step-timeout` (mistakes.md 2026-11-30).
- Affected: include/engine/engine.h, src/engine/engine.c, include/transformer/gen_params.h,
  src/transformer/generate.c, src/api/http_server.c (test hook), tests/test_engine_restart.c,
  tests/e2e_server_io.sh, CHANGELOG.md.

### 2026-12-02: davros's labelled metric families in libxtc's registry (wip/w8-xtc8)
### 2026-12-02: RVV on FreeBSD riscv64 (wip/w8-plat8, row 4-13)

- What: cpu_features.c's detect_riscv_freebsd reads elf_aux_info(AT_HWCAP) bit 'v' (FreeBSD has
  no riscv_hwprobe), so the RVV kernels run where the kernel enables V (FreeBSD main since
  2026-06; 15.1 does not). The Makefile's RISC-V tests match `uname -m` riscv as well as riscv64
  (FreeBSD says riscv), so `gmake` builds rv64gc with matmul_rvv.c's V rule there; CMake's
  Release flags use -march=rv64gc on riscv64 instead of -march=native (review w8-plat8-1 F1).
- Verified: FreeBSD main 7a11a86d riscv64 CI image under qemu-system-riscv64 10.2.4, a davros
  cross-built on wixa through the Makefile (UNAME_S=FreeBSD UNAME_M=riscv, clang 21, the image's
  base system as sysroot): -cpu rva23s64 gives "SIMD backend: RVV" and Paris on SmolLM2-135M,
  -cpu rv64,v=false Scalar and Paris. rv: the CMake Release build and `make UNAME_M=riscv`.
- Affected: src/math/cpu_features.c, include/math/cpu_features.h, Makefile, CMakeLists.txt.

### 2026-12-02: RVV four-token Q4_K and Q6_K dots for batched decode (wip/w8-plat8, ROADMAP 4.4)

- What: `tn_rvv_dot_q4k_q8k_multi4` and `tn_rvv_dot_q6k_q8k_multi4` (math/matmul_rvv.c) take one
  row against up to four tokens, the scale decode and code unpack once per block, each token's
  integer sum and float update the row dot's (bits equal). `tn_dot_q4k_row_q8k_multi` and
  `tn_dot_q6k_row_q8k_multi` use them on RISC-V for calls of at most four tokens (batched decode,
  MoE expert groups); larger calls (prompt GEMMs' 16-token groups) keep one row dot per token.
- Measured on rv (Ky X1, VLEN 256; a shared host, a PostgreSQL buildfarm animal at load 7-15):
  single thread, 512 rows x 16 tokens: Q4_K 1.16x, Q6_K 1.38x.  `parallel_matmul_*_tokens` at
  SmolLM2-1.7B shapes on a 4-thread pool (evidence-414-gemm-rv.log): 4 tokens Q4_K 1.16-1.31x,
  Q6_K 1.47-1.81x; 16 tokens Q4_K 0.98-1.05x, Q6_K 1.21-1.35x; 64 tokens Q4_K 0.45-1.03x, Q6_K
  0.72-1.39x.  The 64-token loss appears with two or more threads reading the same activations
  (two threads: 279 ms shared against 120 private; one thread is even): cause not found.  A
  Q8_0 4x4 tile was also tried and dropped: 0.91-0.95x at 2048-wide rows, 1.22-1.25x at 8192.
  Batched decode, 4 concurrent requests on SmolLM2-1.7B Q4_K_M, 6 interleaved rounds: about
  1.2-1.35x on a loaded host (sum of the four per-request rates 1.56 -> 2.00 tok/s, 1.18-1.35x
  every round; rv at load 7-16, no A/A, so the size is approximate and the direction holds).
  The four-token dots: test_moe_experts' test_kquant_multi_dots at 11 blocks (past one 8-block
  chunk) and rvv_vlen_check's multi4 check (1..4 tokens, 1..11 blocks) catch the review's plant
  (Q4_K's float update reading blocks 0..7's activations in every chunk; 146/147, 300
  mismatches); VLEN 128-1024 under qemu 0 mismatches.
- Not done: a faster RISC-V prompt GEMM (prefill), the remaining half of 4.4's multi-token item.
  A lane-packed form as NEON's (four tokens interleaved, one load per weight vector) is the next
  thing to try, on a host where the shared-activation slowdown can be profiled (rv has no perf).
- Affected: math/matmul_rvv.c, math/matmul_q4k.c, math/matmul_q6k.c, include/math/matmul_rvv.h.

### 2026-12-01: RVV Q3_K row dot (wip/w8-plat8, ROADMAP 4.4)

- What: `tn_rvv_dot_q3k_q8k` (math/matmul_rvv.c) runs Q3_K's whole row on RVV: the 16 six-bit
  scales come out of the 12 scale bytes as 32-bit words (`q3k_rvv_scales`), and the code's -4 is
  folded into the vector code (0xFC or'd in where the high bit is clear) instead of a scalar
  4 * sum(s * bsums) bias; block sums are stored per 8-block chunk before the float updates, as
  for Q4_K and Q6_K. `tn_rvv_q2plane_block_dot` became `tn_rvv_q2k_block_dot` (Q2_K only).
- Why: the scalar scale decode and bias took about 20% of Q3_K decode on the X100 (perf: 20.2% in
  `tn_dot_q3k_row_q8k` outside the block dot).
- Measured on rv (Ky X1, 4 threads on cores 4-7, 6 interleaved rounds, load 7-10 from a PostgreSQL
  buildfarm animal on the same host): SmolLM2-1.7B Q3_K_M 1.15 -> 1.58 tok/s. Bits equal the
  scalar row dot (test_kq_matmul on rv with clang 20, rvv_vlen_check at VLEN 128-1024 with gcc
  15, clang 21 and clang 20 under qemu 10.2.2). The first A/B, on lixr, is void: lixr reads
  wrong bits from memory under load (a board fault, /scratch/davros/w8-plat8/lixr-fault.md).
- Affected: math/matmul_rvv.c, math/matmul_kq.c, include/math/matmul_rvv.h,
  tests/test_kq_matmul.c, tools/rvv_vlen_check.c.

### 2026-12-01: FreeBSD GPU steps on libxtc's fence wait (wip/w8-plat8, ROADMAP 4.2, 4.6)

- What: `davros_requests_total{status}`, `davros_admission_rejections_total{code}` and the
  `--engines N` families (`davros_engine_slots_busy`, `_queue_waiting`, `_kv_tokens`,
  `_routed_total`, each `{engine="k"}`) are libxtc `xtc_metric_family_*` families (21.6), each
  child made at init, so libxtc renders them with the rest of the registry. The per-engine
  gauges are set before each scrape; `davros_engine_moved_total` is a plain registry counter.
  `metrics_render` writes only `davros_uptime_seconds`.
- Why: Stage 2 uses every libxtc facility that fits; these were hand-written text because
  libxtc had no labels. A family's name is unique in the registry, so one `MetricsState` lives
  at a time (metrics.h).
- Still hand-written: the device, GPU, part, prefill-device and placement blocks. Most are
  `_seconds_total` counters of fractional seconds, and a libxtc counter or gauge is an integer
  with no exposition scale (only a histogram has one): draft gap
  `/scratch/davros/w8-xtc8/libxtc-gap-1.md`.

### 2026-12-02: 16- and 8-bit activations on the --remote-layers wire (wip/w8-api8, ROADMAP 3.13)

- What: `rpc_wire_words/encode/decode` (distributed/tensor_rpc.c) pack a hidden state as f32,
  f16 (dim halves, round to nearest even) or q8 (per 32 values an f32 scale amax/127 and 32
  int8: 36 bytes per 32). The coordinator names its format in the INFO request's arg; the
  worker answers the formats it decodes for the model's width in `RpcInfo.wire` (was
  `reserved0`, 0 from an older worker) and keeps the choice per connection. FORWARD carries
  `rpc_wire_words(dim) + 1` words (the pinned length stays an f32 word) and the reply
  `rpc_wire_words(dim)`, both in that format. `--remote-wire f32|f16|q8` (default f32).
- Why: ROADMAP 3.13's "16- or 8-bit activations on the wire": a 576-wide SmolLM2 step sends
  2.3 KB each way in f32, 1.15 KB in f16 and 648 B in q8.
- Compatibility: an old coordinator sends INFO with arg 0 and gets f32 from a new worker; a
  new coordinator asking f16 or q8 of an old worker (wire 0) refuses to start, naming it.
- Tests: test_tensor_rpc test_wire_formats (sizes; f32 exact; f16 within 2^-11 relative; q8
  within half a step per block; zero block). e2e_remote_layers: f32, f16 and q8 answer the
  golden prompt; f16's greedy text equals f32's; an unknown format is refused.

### 2026-12-02: /agent session save and resume on the KV store (wip/w8-api8, ROADMAP 3.15)

- What: `AgentModel` gains `kv_store`, `sessions_dir`, `save_as` and `resume`. The REPL's
  `/agent` takes leading `--resume NAME` and `--save NAME` (names checked as `/save`'s). A
  resume reads `<kv-disk-dir>/sessions/NAME.agent.json` (`{"version":1,"conversation":...}`)
  and appends the prompt; every round passes `gp.kv_store`, so the first resumed round loads
  the KV the store holds (gen_session_kv_load); a save at the loop's end writes the file and
  puts the prefix cache's KV with `kvstore_put_state(KV_DISK_SESSION)` on the device thread.
  The REPL's verbose `[AGENT] N of M prompt tokens reused` line reports each round's reuse.
- Why: ROADMAP 3.15's open clause "`/agent` save and resume". The agent's conversation is raw
  text (BOS + text, no template), so it is saved as one string, not as chat messages.
- Scope: a conversation shorter than --prompt-cache-min-tokens is saved without KV (the store
  keeps none that short) and resumes by prefilling. Only the REPL's /agent has sessions (no
  --agent CLI flag exists to extend).
- Tests: e2e_repl_session section 5: save, then a new REPL resumes with 61 of 67 prompt tokens
  loaded; a missing session and a path name are refused. Without `gp.kv_store` in the rounds
  (the planted bug) the resume reuses 0 of 67 and the check fails.

### 2026-12-02: steering on served models (wip/w8-api8, ROADMAP 3.14)

- What: ServerConfig keeps the --control-vector paths, scales and layer range; each served model
  runs `steer_set_load` at its own n_layers and dim (skipped for MLA, linear attention,
  nemotron_h and Q2_0 Qwen3.5, main.c's rule) into a SteerSet of its own, freed with the
  model. `ModelView.steer` is the set of the request's model, and `chat_job_steering` looks the
  vector up there. A served model with no fitting set answers a named vector with 400
  ("do not fit this model"). A served model gets no default steering.
- Why: ROADMAP 3.14's scope line. The vectors are per-width data, so the primary's set cannot
  run on another model; loading the same files again at each width is the whole fix.
- Tests: e2e_models section 1e: with the second file as both primary and served model, the
  served model's steered text equals the primary's; a vector of the primary's width is a 400 on
  a served model of another width. Looking the vector up in the primary's set (the planted
  bug) runs a 576-wide vector on a 2048-wide model: garbage text, the check fails.

### 2026-12-02: best_of, mcts and echo with logprobs on served models (wip/w8-api8, ROADMAP 3.14)

- What: `run_exclusive` (http_server.c) reads the model from the job's engine (`job->eng`:
  cfg, w, mc, tok, tp, slot0, slot0_cache, pstore) instead of the primary's ApiContext
  fields, and a served model's engine gets the primary's `run_exclusive` when it starts
  (served_model_start). `chat_job_build` drops the "best_of, mcts and images" and "echo with
  logprobs" 400s for served models; images stay the primary's (the projector is sized to its
  width).
- Why: ROADMAP 3.14's scope line ("batched only"). Every engine's EngineShared already named
  its model; only the exclusive path read the primary's. engine_for_job sends exclusive jobs
  to engine 0, so `--engines N` was unaffected.
- Scope: mcts on a served model scores steps with the server's `--prm` (its own tokenizer), or
  self-scores without one; the vision pipeline in run_exclusive still names the primary, which
  is right because images are refused on served models.
- Tests: e2e_models section 1d: best_of 2 and echo with logprobs answer 200 on a served model,
  best_of's greedy text is the served model's plain text; reading the primary's engine there
  (the planted bug) gives the primary's text and fails.

### 2026-12-02: prompt-lookup drafts on served models (wip/w8-api8, ROADMAP 3.14)

- What: a served model's batch core gets `o.spec_tokens` (--spec-tokens), so a request that
  drafts (--spec ngram, `"speculative": true`) drafts on it by prompt lookup
  (engine/spec_ngram.h). `served_models_spec` adds the served cores' draft counters to
  /metrics (`engine_totals`). A server with `--draft-model` and no `--spec ngram` drafts on the
  primary only: the draft is the primary's (draft_model_load checks it against the primary's
  vocabulary), and the batch core of a served model has no draft.
- Why: ROADMAP 3.14's scope line ("no LoRA/steering/drafts"); before, `spec_tokens` was 0 on a
  served core, so `"speculative"` did nothing there.
- Tests: e2e_models section 1c: a repeating prompt drafts (the /metrics counter rises) and the
  greedy text equals the text without drafts; with `o.spec_tokens = 0` the counter stays 0.

### 2026-12-02: LoRA adapters on served models (wip/w8-api8, ROADMAP 3.14)

- What: each served model (api/served_model.c) has a `LoraRegistry` of its own shape
  (`lora_registry_shape`, moved from cli/main.c), freed with the model. `ModelView.loras` is
  the registry the request's model uses; `api_lora_resolve` takes the registry and the model's
  id. `POST /v1/lora/load` and `/unload` take an optional `"model"` (absent or the primary's id:
  the primary; another unknown name: 404); `GET /v1/lora` lists every model's adapters with
  `"model"`; `/v1/models` lists `<served>:<adapter>`; `chat_job_model` maps
  `"<served>:<adapter>"` to the served model.
- Why: ROADMAP 3.14's scope line ("CPU, batched only; no LoRA ..."). The batch core already
  runs a per-job adapter (`active_lora`), so only the API side was missing.
- Scope: adapters come from `--lora-dir` only (no `--lora` per served model at startup); a
  served model's adapters go when it is unloaded or swapped. `--lora-max` caps each model's
  adapters separately. Device placement, steering, drafts, best_of/mcts and images on served
  models stay open.
- Tests: e2e_models section 1b (3 checks): load for a served model, its text changes by
  `"lora"` and by `"second:sa"`, the primary has no such adapter, unload removes it.

### 2026-12-02: KV events without the paged cache, and medium GPU (wip/w8-api8, ROADMAP 3.25)

- What: `kv_cache/kv_records` describes prefix records (tokens + KvKey) as chains of full
  blocks hashed with `kv_pool_hash`, and publishes the difference from the last published view
  (BlockStored for new blocks, BlockRemoved deepest first, a block several records hold once,
  AllBlocksCleared when the last record empties; `kv_records_update_many` counts every slot's
  new blocks before dropping old ones, so a snapshot the prompt store moves to another index
  publishes nothing). The server gives each non-paged engine a tracker over slot 0, the batch
  core's other slots (`batch_core_slot_kv`) and up to 64 prompt-store entries, updated in
  `on_kv_events`, which the engine now also calls after an exclusive job. `--kv-events` is on
  for every engine (it was off without the paged pool). `kv_events_set_medium`: "GPU" for an
  engine whose batch core steps on device parts.
- Why: ROADMAP 3.25 "Open: contiguous-KV paths, disk checkpoints, medium beyond CPU".
- Disk checkpoints (second commit): `kvstore_events` gives the kvstore proc a kv_records of up to
  1024 checkpoint slots; after each put, load (a rescan or a dropped file) and incarnation it
  diffs the index (`kv_disk_each`, guarded by `kv_disk_generation`, which every index change
  bumps) and publishes through the hub's `KV_EVENTS_STORAGE` tier: rank 0, medium "STORAGE",
  its own held set and the snapshot's "storage" list. A put carries its KvKey, so a salted or
  adapter checkpoint this process wrote hashes as its requests do; one another process wrote
  under a nonzero kv_key is left out.
- Verified (arnold): test_kv_records 25/25, test_kv_events 34/34 (new medium_per_engine);
  e2e_server_io 50/50 with the new `--parallel 1` section (stored and chained, snapshot equal,
  a second prompt keeps the snapshot's blocks, clear is AllBlocksCleared). Planted: the record
  path skipped fails 2 of the new e2e checks; the removed event's medium fixed to CPU fails
  medium_per_engine. `--device vulkan` (UHD 630) `--parallel 1` and `2`: the first request's 7
  blocks are stored with medium "GPU". Disk: test_kv_disk 125/125 (each and generation; the
  bumps removed fail 2), e2e_kv_disk 23/23 with the new STORAGE check (38 blocks of last run's
  checkpoint listed at start; a new prompt's 29 STORAGE blocks have the hashes of its 29 CPU
  blocks); routing the storage tier into engine 0's set fails it.

### 2026-12-02: the empty-free rewrite limited to one-character items (wip/w8-api8, review w8-api8-2)

- What: `resolve_repeats` rewrites S{m,n} as S'{0,n} only when S is one character or nothing
  (`one_char_or_nothing`: each alternative empty, one class, or a reference to such a rule, never
  another repeat's rule); every other nullable repeat keeps the llama.cpp form.
- Why: review F1. Where S' still splits a text several ways (`(\w*\s?)`), each copy is
  non-empty, so the state's set of chain positions changes at every character and the mask cache
  misses at each one: `(\s*\w*\s*[,;]?){0,200}` went from 0.6 to 104 ms a mask. The old form's
  clamped state repeats, so it needs one walk. Limiting the rewrite also removes F3 (no suffix is
  copied for a one-item alternative) and returns F4's deep nested `+` to the base's behaviour.
- Measured (c7i.4xlarge, Qwen3-0.6B vocabulary, prefetch off, 3 rounds, base = this branch
  without 3-38): `(\w*\s?){0,200}` 0.27 to 0.24 ms (1 walk both), `(\s*\w*\s*[,;]?){0,200}`
  0.29 to 0.26 (1), `(\w*,?){0,200}` 0.40 to 0.40 (13), `([a-z]?){0,200}` 0.57 to 0.44 (first
  mask 3.2 to 0.7), `(.?){100}` 50.2 to 5.9, `(.?){0,1000}` 9.3 to 0.82 (first 196 to 6.5).
- Tests: test_gbnf `test_gbnf_nullable_repeat_cost` (walks over the synthetic vocabulary):
  `([ab]?){1000}` 900 positions share a mask (900 walks with the rewrite off), and
  `([ab]* [ ]?){0,200}` 250 positions share one (9 walks with the rewrite on every item). The
  language asset gains `(a?` x 64 `){0,3}b` (F3; the ungated rewrite differs on 5 strings), and
  regex_lang_ref.py uses re.ASCII (F5; the 53 old lines are byte-identical).

### 2026-12-02: repeats of nullable items compiled empty-free (wip/w8-api8, ROADMAP 3.23)

- What: `gbnf_parse.c` defers a repeat of a rule reference (`defer_repeat`, which every group
  and named rule is) until the parse ends, then `resolve_repeats` writes it: as llama.cpp does
  when the item cannot match the empty string, and as S'{0,n} (S'* for {m,}) when it can,
  S' being S's empty-free copy (`write_prime`: per alternative, one alternative per item that
  may be the first non-empty one, the nullable items before it dropped). A placeholder body
  keeps the item's nullability visible until then; `rep_extra` keeps the parse-time size
  guard counting the chain rules the deferred repeats will add.
- Why: a repeat of a nullable item is ambiguous, one stack per split of the text: (.?){1000}
  failed with "too much work per token" and (.?){100} cost 47 ms of mask per position on
  Qwen3's vocabulary. The XGrammar-style precompiled masks the ROADMAP names for 3.23 were
  measured first (row 3-38) and not built: review F7's batch slowdown is gone since the
  prefetch on the blocking pool (2026-11-17). On a c7i.4xlarge at load 0, Llama-3.2-1B
  `--parallel 4`, a plain row ran 34.2 tok/s next to 3 plain rows and 32.7 next to 3 rows of
  F7's 64 x maxLength 1000 schema (F7 measured 31 against 21). Cold time to first token, a new
  schema per request, median of 9 against the same request with none: that schema +14.5 to
  +14.9 ms on Qwen3-0.6B, Llama-3.2-1B and SmolLM2-135M (the conversion and compile, not the
  vocabulary; the worst single request +54 ms), a 12-deep nested schema +0.7 ms. Mask calls on
  the device thread, 4 clients for 120 s (2 of that schema, 1 nested, 1 json_object, T=1):
  Qwen3 16,827 calls, 12 (0.07%) waited for a prefetch still walking, p50 5.1 ms and max
  21.3 ms, the rest under 30 us; SmolLM2 3 waits, max 2.3 ms; Llama-3.2-1B none. The open
  case: a state's first visit can stall the batch by up to about 20 ms on a 150k vocabulary
  when its prefetch is still walking.
- Verified (arnold, clang): test_gbnf 1054/1054, test_grammar_json 71/71, test_regex_gbnf
  329/329 with `language_equals_python`: 53 patterns, 220,436 strings, each grammar's answer
  equal to Python 3.14's re.fullmatch (tools/regex_lang_ref.py writes
  tests/assets/regex_lang/fullmatch.txt; for (.?){1000} and (.?){100}x Python's own
  backtracking takes exponential time, so the reference is the equal .{0,n}). Building S'
  without the alternatives after a nullable first item fails 6 patterns' languages. Masks on
  Qwen3-0.6B's vocabulary, c7i.4xlarge at load 0, pinned, old and new parser linked into the
  same probe, 2 rounds each: (.?){100} 48.1 to 5.7 ms mean per position (.{0,100}: 5.5),
  (.?){0,1000} 1.03 to 0.09 ms (first mask 187 to 6 ms), (.?){1000} refused at run time to
  0.095 ms; the 64 x maxLength 1000 schema document (no nullable repeat) 613 and 612 against
  623 and 622 ms over 694 tokens.

### 2026-12-01: nullable repeats in GBNF and regex (wip/w8-api8, ROADMAP 3.23)

- What: `gbnf_parse.c`'s left-recursion check (`check_rule`, a DFS that refused any cycle of
  left references) became `check_left_recursion`: Tarjan's components over the left
  references (`left_ref_next`), refusing only a left reference that pushes elements (more of
  its alternative follows it) and whose ends share a component. A cycle that pushes nothing
  is what a repeat of a nullable item makes (`(a*)*` is R ::= A R | "" with A nullable), and
  `advance` meets the same interned stack again and stops there. The component search keeps
  an explicit frame stack (one frame per rule at most), so a chain of left references may be
  as long as the rule count: `(a?){0,200}` makes one 200 references long, and the old
  128-deep refusal ("rules are chained more than 128 deep") is gone (review of 865c4751, F1).
- Why: `(a*)*`, `(a|)+`, `(a?b?)*c` were refused with "left recursion in rule '(generated)'",
  and `(a?){0,200}`, `(.?){0,1000}` with the chain depth.
- Verified (arnold, clang): test_gbnf 1053/1053, test_regex_gbnf 187/187, test_grammar_json
  71/71. Accepting every cycle fails test_parse_bad (3 left-recursion grammars), refusing
  every cycle fails the new nullable-repeat cases in both suites; `((a?b?)*c?)*` over 20,000
  characters accepts in under 1 ms. After F1: test_gbnf 1054/1054 (chains of 1000 and 20,000
  rules compile and match), test_regex_gbnf 221/221; the 865c4751 file fails 6 of the new
  regex cases and both long chains. `(.?){0,1000}` on a c7i: 0.1 ms to compile, the first mask
  190 ms and then 1.0 ms mean over 200 positions on Qwen3's 151,936-token vocabulary.

### 2026-12-01: laya's max_len on /v1/systemone (wip/w8-api8, ROADMAP 3.22)

- What: `tools/convert_laya.sh` adds `<arch>.decision.max_len` (rl_agent_config.json's
  `max_len`, laya's default 512) to the F32 and F16 files with gguf-py's
  `copy_with_new_metadata`; `davros --quantize` copies it into the Q8_0 file.
  `EncDecisionHead.max_len` (0 when absent; refused at load when not above max_head_tokens).
  `laya_cut` then cuts the state to `max_len - head - 1` tokens, from the right for a text or
  object state and from the left for an array, then the whole prompt to `max_len`, as laya
  `build_sequence` does; a marker past `max_len` gives laya's refusal as a 400.
- Why: laya cut a state at `max_len` and davros did not (w7-laya: a 1449-token state gave
  0.521 against laya's 0.537). llama.cpp master still writes no such key, so the key is
  davros's own, written by davros's converter wrapper.
- Verified (arnold, the public typed-decisions checkpoint, made-up states): laya 0.4.15 fp32
  against davros on a 2343-token text state, a 2980-token conversation and a short state:
  input_tokens equal (3072, 3072, 109), probabilities within 5.4e-7 (F32, F16) and 8.4e-3
  (Q8_0); before the change 7114 and 9025 tokens and up to 0.15 apart. e2e_encoders 28/28;
  planting a right cut for list states fails the new check (0.431). tests/test_systemone_cut.c
  (review of 865c4751 F2) checks the cut on hand-made ids in every matrix, with no model:
  `api_systemone_laya_cut` exposes `laya_cut` for it.

### 2026-12-01: Qwen3-Reranker on /v1/rerank (wip/w8-api8, ROADMAP 3.21)

- What: a decoder with `pooling_type` rank (llama.cpp's converter writes Qwen3-Reranker as arch
  `qwen3` with `cls.output.weight` = the LM head's "yes" and "no" rows and
  `tokenizer.chat_template.rerank`) loads a rank head into `TransformerWeights.rank`
  (`decoder_rank_load`; `EncRankHead` gains `dim`, `softmax` and `tmpl`). `config_from_gguf`
  refuses rank pooling on any other decoder arch, as llama.cpp builds it for qwen3 only.
  `embed_rank_decoder` runs the causal pass, takes the last row's final-norm state and calls
  `rank_head_out` (cls_out then softmax; `encoder_rank` ends in it too). `api/rerank.c` renders
  each pair through the template (query and document neutralized first) and runs the pairs one
  by one on the server's RunState. Chat routes answer 501, a CLI prompt is refused, and
  `--serve-model` refuses a reranker. `davros batch` sends a causal reranker's lines one at a
  time, as an encoder's (its requests are exclusive jobs; with `--parallel 4` all but one
  line got 429 before, review of 865c4751 F5).
- Why: ROADMAP 3.21 names Qwen3-Reranker; no support existed.
- Verified (arnold): test_gguf_loader_checks 222/222 with a qwen3 reranker fixture (score =
  p(yes) of the last token; mean pooling and a missing softmax planted each fail it);
  e2e_encoders 27/27 with Qwen3-Reranker-0.6B F32 (order and usage equal llama.cpp 7d7f028,
  scores 1.06e-6 from transformers 5.5 fp32, llama.cpp 1.2e-4 away); F16 2.9e-6, Q8_0 8.7e-3.
### 2026-12-02: tiled CPU prompt attention with the row path's bits (wip/w8-cpuk, ROADMAP 3.2)

- What: the rows read phase (`attention_forward_rows`, transformer/attention.c) runs
  `rows_read_tiled` when the step's KV is F32, no row's window has wrapped and the tiles run
  (`tn_attn_tile_ok`: tn_vec_dot is vec_dot_avx512 or vec_dot_avx2, head_dim a multiple of
  16). An item is a
  block of up to 64 consecutive rows of one sequence (score rows in 512 KiB) and one KV group
  (or one head, when blocks x KV heads are fewer than two per thread); it scores all its query
  vectors with `tn_attn_tile_scores` (16 keys at once: 16 FMA chains, then
  `_mm512_reduce_add_ps`'s halving tree for the 16 by shuffles, + 0.0f as vec_dot_avx512's
  unused 8-lane step adds, * scale), runs tn_softmax per row over its own keys, and sums the
  values with `tn_attn_tile_values` (6 queries x 64 columns in registers over 64 keys, the
  same fmadd(p, v, out) per key as vec_saxpy_avx512) for the keys every row sees, then
  tn_vec_saxpy per key for the block's own diagonal. The AVX2 tiles do the same with 8 keys
  (vec_dot_avx2's 128-bit fold and two hadds) and 6 queries x 16 columns.
  math/attn_tile{,_avx2,_avx512}.c, built like gemm_tiled (dispatch defines; the kernel TUs in
  AVX2_TUS and AVX512_TUS).
- Why: rows_one_head read a head's whole K and V once per row and reduced every score on its
  own; attention was 67% of a 4096-token SmolLM2-1.7B prefill on a Xeon (10.9 of 16.2 s), and
  w7-eval's frontier found prefill at half llama.cpp's rate by 16k tokens.
- Bits: test_batched_matmul test_attn_tiles_same_bits (head_dim 64/128/80/16, -0 inputs),
  test_forward_batch test_tiled_rows_match_one_row (80 rows of three sequences in one step ==
  the rows one per step, unpooled, 2 and 5 threads); /scratch/davros/w8-cpuk/probe/reduce_tree.c
  checked the reduction tree for gcc and clang at -O2/-O3.
- Not covered: NEON and scalar builds keep rows_one_head (no tiles written for them); --kv-type
  i8/i4, wrapped sliding windows, MLA, Qwen3-MoE
  (QK-norm) and Qwen3.5 attention keep their own read phases.
- Affected: include/math/attn_tile.h, src/math/attn_tile.c, src/math/attn_tile_avx512.c,
  src/transformer/attention.c, Makefile, CMakeLists.txt, tests/test_batched_matmul.c,
  tests/test_forward_batch.c.

### 2026-12-02: NEON lane tiles for Q4_0 and Q5_0 prompt GEMMs (wip/w8-cpuk, ROADMAP 3.2)

- What: the NEON dotprod lane tile of math/q8_0_act.c (`q8a_lane_tile_t`, 8 rows x 4 tokens
  interleaved as Q8aLanePack) takes a weight type: `q8a_lane_weights` decodes a Q4_0 or Q5_0
  block to the 32 signed bytes the row dot multiplies, and `q8a_lane_run` is inlined into one
  pool task per type (`q8a_lane_task`, `_q4_0`, `_q5_0`). The NEON Q4_0 and Q5_0 row dots now
  sum per block as Q8_0's do (`q8a_fmaf(dw * da, isum, acc)`, block-exact), so the tile has
  their bits; `q8a_fmaf` moved above the NEON helpers. x86 is unchanged (its AVX2 dots
  accumulate per lane and its tiles follow that order).
- Why: ROADMAP 3.2 "Q4_0, Q5_0 and the IQ formats on NEON": prompt GEMMs of Q4_0 and Q5_0 ran
  the row dot per token and row on aarch64. The IQ part needs native IQ dots first (they load
  as F32 copies today: row 5-95).
- Measured: wixa (Cortex-X1C, 8 threads, pp512 chunk 512, 6 interleaved rounds, quiet host):
  SmolLM2-1.7B Q4_0 29.6 -> 129.5 tok/s, Q5_0 26.9 -> 99.3, Qwen2.5-0.5B Q4_0 165.0 -> 544.5,
  Q8_0 control 168.9 -> 169.9, decode level. A first version with one out-of-line tile and a
  type switch per call cost Q8_0 7.5%; the per-type tasks recover it.
- Affected: src/math/q8_0_act.c, tests/test_q8a_tokens.c (test_q45_dot_is_block_fmaf_neon).

### 2026-12-02: AVX-512 VNNI Q4_K prompt unit (wip/w8-cpuk, ROADMAP 3.2)

- What: `tn_q4k_vnni_unit` (math/q4k_amx.c, include/math/q4k_amx.h): the AMX Q4_K unit's
  work (16 rows of Q4K_X8, every token) on AVX-512 VNNI. It decodes the B tiles into the same
  scratch, sums each sub-block by vpdpbusd (unsigned weights 0..15 against signed activations,
  exact int32, so the tile's sums) into the AMX C layout, and runs the AMX unit's
  `finish_block` float steps for up to 16 tokens at a time, so every row has the tile unit's
  bits, which are the AVX2 kernel's. `q4k_x8_amx_run` (math/matmul_q4k_x8.c) takes it from
  4 tokens where AMX does not run (`Q4K_VNNI_MIN_TOKENS`), and for the tokens past AMX's
  last full group of 16. Built where the AMX unit is (Linux x86-64, gcc 11+ or clang 12+);
  runs where `tn_q4k_vnni_unit_ok()` (AVX-512 F/BW/VL/VNNI per `tn_isa_cpu`).
- Why: an AVX-512 VNNI host without AMX (Ice Lake, Cascade Lake, Zen 4) ran Q4_K prompt GEMMs
  on the AVX2 maddubs kernel (ROADMAP 3.2 "the AVX-512 VNNI Q4_K tile").
- Measured: bench_pp c7i (Xeon 8488C) cpus 0-7, 8 threads, 6 interleaved rounds,
  SmolLM2-1.7B Q4_K_M: `DAVROS_AMX=0` pp512 chunk 128 238.0 -> 392.1 tok/s, chunk 512 221.3
  -> 358.3, pp256 chunk 8 193.3 -> 226.4; AMX on, chunk 20 (16 on AMX, 4 on the tail)
  289.9 -> 292.9 (within noise); decode level; one logits hash per case.
- Not covered: Windows and macOS builds (the AMX unit's build guard); AVX-VNNI (256-bit,
  Alder Lake and later clients) keeps the AVX2 kernel (row 4-20).
- Affected: src/math/q4k_amx.c, include/math/q4k_amx.h, src/math/matmul_q4k_x8.c,
  tests/test_q4k_batch_tokens.c.

### 2026-12-02: shared-decode VNNI Q4_K multi dot (wip/w8-cpuk, ROADMAP 3.1)

- What: `dot_q4k_row_q8k_vnni_multi` (math/matmul_q4k.c): one Q4_K row against up to 8
  activation vectors, the scale decode, nibble unpack and scale broadcasts once per block,
  per token dot_q4k_row_q8k_vnni's vpdpwssd sums and float steps, so each result has that
  kernel's bits. `tn_dot_q4k_row_q8k_multi` with `vnni` runs it in groups of 8, then 4, then
  the tail (one vector: the row dot); without the VNNI kernel compiled in, the AVX2 multi4.
  Callers: the MoE expert dots (moe_experts.c `kq_multidot`) and `parallel_matmul_q4k_tokens`.
- Why: the VNNI path looped the row dot per vector, so on AVX-512 VNNI hosts it lost to the
  AVX2 multi4 (w8-batch, c7i, DeepSeek-V2-Lite Q4_K_S: pp256 64.6 VNNI against 80.8 with
  `DAVROS_Q4K_VNNI=0`; perf 58% in dot_q4k_row_q8k_vnni, 44% of it from the multi call).
- Measured: probe (/scratch/davros/w8-cpuk/probe/q4k_multi.c, 1 core, 2048 x 1408): 8 vectors
  100 GOP/s against 63 for the row dot per vector and 82 for the AVX2 multi4. bench_pp c7i 8
  threads, 6 rounds: DeepSeek-V2-Lite Q4_K_S pp256 73.5 -> 86.0 tok/s (AVX2 72.5), tg level;
  SmolLM2-1.7B Q4_K_M level (no multi call); logits hash equal.
- Affected: src/math/matmul_q4k.c, tests/test_moe_experts.c (test_kquant_multi_dots: 1-16
  vectors, the AVX2 and the VNNI kernels).

### 2026-11-30: MoE experts streamed from the model file (wip/w7-ssd, ROADMAP 5.8)

- What: `--expert-stream` reads each layer's picked routed experts from the GGUF into a
  bounded RAM cache (`memory/expert_cache.c`: slots of gate|up|down, CLOCK with a saturating
  use count, pins, LOADING/READY/FAILED) and points the fused expert jobs at the slots
  (`transformer/moe_ffn.c`, one-row and rows paths). Reads are fibers on a private
  one-thread libxtc loop, one per matrix, each in `xtc_aio_pread`; a forward pass waits on
  the slot's `xtc_gate` for at most 2 s, then serves the expert from the mapping. The file
  is opened with `XTC_FS_DIRECT`, and the cache reads direct only when the fd's flags say
  O_DIRECT, which libxtc v2026.11.29 never sets on Linux/glibc (libxtc report 30): every
  measurement so far is of buffered reads. The primary model maps without MAP_POPULATE
  (`mapped_file_set_populate` around its load only), and the tensors the forward pass reads
  from the mapping are moved into anonymous memory at the same address
  (`moe_stream_keeps`, `mapped_file_make_resident`, mremap). `transformer/moe_stream.c`
  builds the table from the GGUF, plans the budget (`xtc_mem_avail` less 20%, the kept
  tensors and the KV; an explicit size that does not fit beside the kept tensors is
  refused) and reports counters. `--expert-cache-mb`, `--expert-prefetch on`, `/v1/config`
  `runtime.expert_stream` {on, slots, direct}. Refused with DAVROS_MOE_FUSED=0.
- Why: models larger than RAM (ds4 §4.1). llama.cpp relies on mmap, and ds4 streams only on
  Metal/CUDA/ROCm.
- Measured (buffered reads): `docs/reports/ssd-experts-2026-11-30.md`. Qwen3-30B-A3B in
  5/7/11 GiB: 1.1-2.3x the mapped run. Qwen3-235B-A22B Q2_K (85.7 GB, 62 GB RAM): 1.8 tok/s
  against 0.7-1.6 mapped and 0.4-0.5 for llama.cpp. A scratch libxtc with O_DIRECT: +29%
  (2 GiB cache) and +13% (8 GiB) on the 30B. Greedy text equal to the mapped run in the
  runs checked; under memory pressure one near-tie token can flip on the mapped path too.
- Affected: memory/{expert_cache,mapped_file}.c, transformer/{moe_stream,moe_ffn}.c,
  core/{weights,src_model}.c, include/core/weights.h (`expert_stream`), cli/{args,main}.c,
  config/davros_config.c, api/api_info.c, tests/{test_expert_cache.c,test_mmap.c,
  e2e_expert_stream.sh}.
- Carried: f73dc808 (wip/w7-place: Qwen3-MoE attention kept quantized, same patch as
  4bb29e92) cherry-picked; without it the 235B loads 26.7 GB of F32 attention. Whichever of
  w7-ssd and w7-place merges second drops it.
- Review fixes (/scratch/davros/reviews/w7-ssd.md): F1 module rebuild in the CHANGELOG, F5
  gate per slot with a bounded wait, F6 DAVROS_MOE_FUSED=0 refused and populate scoped to
  the primary model, F7 direct only when the fd says so, F8 SIGBUS on truncation documented,
  F9 explicit budget refused past the room, F10 a note when a step can pin more than the
  cache, F11 decoded embedding and output tables not kept.

### 2026-11-30 — The MoE split: routed experts on the CPU beside a GPU (wip/w7-place)

- What: `DvPartSpec.host_ffn` and the backend op `host_ffn_supported` (ABI bump, appended
  last); the Vulkan and CUDA parts run each marked layer's attention, read the rows back, and
  call the host (`engine/host_ffn`: `ffn_forward_batch` on the SIMD pool, the CPU's own router
  and experts from the mmap), then upload the rows for the next segment. `--cpu-moe`,
  `--n-cpu-moe N`, auto for a MoE model the GPU cannot hold whole (fewest leading layers'
  experts on the CPU, retrying with more on a failed upload), `features.placement.moe_cpu_layers`
  in `/v1/config`. The Qwen3-MoE loader keeps quantized attention projections as stored
  (`load_proj_typed`; it expanded them to F32). The split's segment waits poll the fence before
  blocking (`vk_submit_wait_spin`).
- Why: ROADMAP 5.4 (placement across CPU and GPU; MoE models larger than VRAM).
- Affected: backend/backend.h, engine/host_ffn.{h,c}, gpu/vk_model.c, gpu/vk.c, gpu/vk_backend.c,
  cuda/cu_model.c, cuda/cu_backend.c, cli/device_setup.c, cli/args.c, config/davros_config.c,
  api/api_info.c, core/gguf_loader.c, tools/bench_serve.py (`--llama-args`), tests
  (test_backend_split MoE part, test_gguf_loader_qwen3moe, e2e_moe_split.sh).
- Measured: [reports/placement-moe-2026-11-30.md](../reports/placement-moe-2026-11-30.md).
  Qwen3-30B-A3B Q4_K_M on floki's RTX 3070 Ti: CUDA `--cpu-moe` 9.4/12.2/15.1 tok/s c1/c4/c16
  against the CPU's 7.9/9.6/10.8 and llama.cpp Vulkan `--n-cpu-moe 36` 16.7/26.8/32.3. Loader
  fix: CPU decode 9.67 to 20.42 tok/s (6 rounds), PPL 10.3639 to 10.3371.

### 2026-11-30: --isolate-engine review fixes (wip/w7-xtc)

- What: the shared step buffers get a fresh name per child, unlinked once the child has mapped
  them (relay_replay re-creates each and maps it over the old one with MAP_FIXED, so the batch
  core's views stay valid), and a start-up sweep removes those of dead pids; a step's reply
  waits --step-timeout + 5 s; dv_isolate_kill_child gives up (exit 70) on a child still running
  10 s after its SIGKILL; every reply's length, output rows and sizes are checked and
  same_kernel_rows is copied into parent memory; the injection point davros.isolate.child_down
  marks the relay's death decision; check-dst links a stub of backend/isolate.h.
- Why: review findings F2, F4, F7, F12, F13, F14 (/scratch/davros/reviews/w7-xtc.md).
- Affected: src/backend/isolate.c, include/backend/isolate.h, src/api/http_server.c,
  include/engine/engine.h, tests/e2e_isolate_engine.sh, tests/test_engine_restart.c,
  tests/dst/isolate_stub.c, Makefile, CMakeLists.txt, docs/WEBUI_GUIDE.md, CHANGELOG.md.

### 2026-11-29: --otlp-endpoint, a span per generation request (wip/w7-xtc)

- What: src/api/otlp.c. A generation request gets an OtlpSpan in its Conn when its route is known
  (ids from the OS random source; a W3C traceparent header joins the caller's trace), its status
  from the first status line the server writes for it, and its timings and tokens at
  request_release, which runs on every exit (faults and kills too); then a bounded queue (1024).
  An exporter thread POSTs OTLP/HTTP JSON batches (64 spans or 1 s) with xtc_net_dial_deadline
  and conn_write_all, one 2 s attempt per batch; /metrics counts spans exported and dropped and
  the batches that failed. It is a thread, not a proc on the app's loop, because the dial
  resolves the host name with a synchronous getaddrinfo (review F1: 3.4-3.7 s loop stalls per
  batch with a name that resolved slowly). server_teardown stops it after the app's loop ended,
  so the spans of requests the drain let finish go out too, in one flush bounded to 2 s.
- Why: ROADMAP 2.15 / 3.26.
- Not done: exporting libxtc's xtc_trace message ring as spans. It records only while tracing is
  on, which libxtc documents as a tax on every message; the request span covers the use.
- Affected: src/api/otlp.c, include/api/otlp.h, src/api/http_server.c (Conn status and span, the
  traceparent header, the exporter child, /metrics), src/api/api_info.c, src/cli/{args,main}.c,
  src/config/davros_config.c, include/api/server_config.h, docs/WEBUI_GUIDE.md,
  tests/test_otlp.c, tests/e2e_otlp.sh, CHANGELOG.md.

### 2026-11-29: --isolate-engine, the GPU module in a child process (wip/w7-xtc)

- What: backend/isolate.c, a proxy DvBackendOps in the parent whose ops are requests over
  libxtc's xproc channel to a child process (this binary re-exec'd by xtc_xproc_spawn_entry),
  which loads the model again and runs the real module. Steps cross through one POSIX shared
  mapping per part. A relay proc (TRANSIENT child of an xtc_sup on a loop thread of its own,
  libxtc 2.4's restart backoff) owns the child; on its DOWN it fails the request in flight,
  kills the engine (the restart answers running requests 503 and keeps queued ones), and the
  next relay spawns a fresh child and re-creates the devices and parts. The hang watchdog kills
  the child under the flag instead of exiting 70; 5 child deaths a minute make the server exit 70.
- Why: ROADMAP 2.14, unblocked by libxtc 2.4's xtc_xproc_parent_send / recv_from (report 21.5).
- Caveats: the child waits for each step's fence itself (no fd passing over xproc, libxtc gap
  G2), so no CPU/GPU overlap under the flag; davros writes its own relay body because
  xtc_xproc_child_body forwards only the drain message (G1); the child polls getppid because an
  xproc child whose root waits on a plain thread outlives its parent (G3). POSIX only; one device,
  decoder models.
- Affected: src/backend/isolate.c, include/backend/isolate.h, src/cli/{main,args,device_setup}.c,
  src/api/{http_server,api_info}.c, src/engine/engine.c, src/config/davros_config.c,
  tests/e2e_isolate_engine.sh, CMakeLists.txt, CHANGELOG.md.

### 2026-11-29 — KV block events and session_id (wip/w7-api, ROADMAP 3.17, 3.25)

- What: the paged pool records a stored event at each kv_pool_register (hash, parent hash,
  tokens, KvKey, the job's session), a removed event when kv_pool_alloc hands a cached block
  out again, and one cleared event per kv_pool_forget_all, in a ring of 4096 per pool
  (overflow counted). The engine drains it with the device idle (collect_core, clear caches,
  recovery: EngineShared.on_kv_events) into api/kv_events, which numbers the batches across
  engines, keeps the newest 4096 as SSE text and mirrors each engine's held blocks.
  `GET /v1/kv_events` streams them (since / Last-Event-ID, a gap event when behind, pings every
  15 s, woken by xtc_pg_send to `davros.kv_events`, in the readers' group so a shutdown ends it);
  `GET /v1/kv_blocks` is the snapshot. `session_id` (body, else X-Session-ID) goes on stored
  blocks and routes `--engines N` before the first-message hash.
- Why: an external router (llm-d, Dynamo, SGLang router) needs to know which server holds a
  prefix. vLLM publishes the same events over ZMQ PUB; davros has no ZMQ, and SSE on the HTTP
  port reuses the server's TLS, API key and connection limits, so a router needs no second port.
- Affected: kv_cache/kv_pool.{h,c}, engine/batch_core.{h,c}, engine/engine.{h,c},
  api/kv_events.{h,c} (new), api/http_server.c, api/json_parse.c, api/chat_request.h,
  transformer/gen_params.h, cli/args.c, config/davros_config.c, api/api_info.c,
  tests/test_kv_pool.c, tests/test_kv_events.c, tests/e2e_server_io.sh (7b).
- Open: contiguous-KV paths (MLA, Qwen3.5, Mamba, device parts) publish nothing; the
  blocks the disk store (--kv-disk-dir) holds are not reported; `medium` is always "CPU".

### 2026-11-29 — regex, choice and GBNF structured outputs (wip/w7-api, ROADMAP 3.23)

- What: sampling/regex_gbnf converts a regex (matched whole, as vLLM) or a choice list to GBNF,
  which the grammar engine compiles and masks as it does json_schema (grammar_ref_from_regex,
  grammar_ref_from_choices; compiled on the blocking pool before admission). The parser reads
  vLLM's `structured_outputs` {regex, choice, grammar, json, json_object} and the older
  `guided_*` fields; one constraint per request; a refusal's `param` is the field that gave it.
- Why: vLLM and SGLang clients send these; OpenAI's response_format has no regex.
- Refused regex features and why: lookaround and backreferences need state the token masks do
  not keep; lazy and possessive quantifiers change which match a search finds, which a whole
  match does not use, so they would be silently the same as greedy; \b, inner anchors and \p
  name sets the grammar cannot spell (\w and \d are ASCII, as Python's re.ASCII).
- Affected: sampling/regex_gbnf.{h,c} (new), api/grammar_ref.c, api/json_parse.c,
  api/chat_request.h, api/http_server.c (pool_grammar, chat_job_grammar), api/api_dialect.c
  (the fields reach /v1/responses and /v1/messages), api/api_info.c, api/openapi.c,
  tests/test_regex_gbnf.c, tests/test_api_server.c, tests/e2e_json_mode.sh.
- Open: XGrammar-style precompiled masks (3.23's second half); not started.

### 2026-11-29 — --host and IPv6 (wip/w7-api, ROADMAP 3.20)

- What: `--host ADDR` (api/bind_addr: the socket family from the address's form, a loopback
  test for 127/8, ::1 and "localhost"); xtc_net_listen with XTC_NET_INET6 for IPv6 (libxtc sets
  IPV6_V6ONLY, so `[::]` is IPv6 only). Off loopback without `--api-key` the start is refused;
  off loopback without `--tls-cert` a warning. Banner URLs and `/v1/config features.host`.
- Why: TLS (3.19) was only useful behind `ssh -L` while the server listened on 127.0.0.1.
- Decision: refuse rather than warn (llama.cpp only warns for CORS "*" without a key): a
  warning in a service's log is read after the port has been reached; the refusal costs one
  flag. A name that resolves off loopback ("myhost") is treated as off loopback.
- Affected: api/bind_addr.{h,c} (new), api/http_server.c (server_setup, print_endpoints),
  cli/args.c, config/davros_config.c, api/api_info.c, tests/test_bind_addr.c,
  tests/e2e_server_io.sh (7, 8), tests/e2e_tls.sh (2b).

### 2026-11-29 — HTTP/1.1 keep-alive (wip/w7-api, ROADMAP 3.20)

- What: a request proc serves several requests on its connection: `handle_connection` answers
  one, `await_next_request` waits up to `--timeout-keep-alive` for the next one's bytes, and
  `read_request` reads exactly one request (bytes past it are kept for the next, so pipelined
  requests are answered in order). Replies say `Connection: keep-alive` while the connection takes
  another request; a stream on such a connection is chunked (`body_write`, the last chunk in
  `request_main`), an HTTP/1.0 one is EOF-delimited as before. Static assets, a request with a
  Transfer-Encoding body, a failed write and a request whose engine job is still out close it.
  A connection waiting between requests is in the readers' group (a shutdown kills it at once)
  and in `davros.requests.idle`; at `--max-connections` the listener sends one member
  `REQ_MSG_IDLE_CLOSE`, so a kept-alive idle connection never holds a place a new client needs.
- Why: every response said `Connection: close`, so clients reconnected (and with `--tls-cert`
  handshook) for every request.
- Affected: api/http_server.c, api/server_config.h, cli/args.c, config/davros_config.c,
  api/api_info.c (/v1/config keep_alive_timeout_s, keep_alive_requests),
  tests/test_server_procs.c (cases 11).
- Open: static assets keep-alive; TLS session resumption across connections.

### 2026-11-29 — CPU prompt GEMMs: NEON sdot lanes, AMX Q4_K and Q6_K, decode prefetch (wip/w7-cpu)

- What: aarch64 prompt GEMMs for Q8_0 (q8_0_act.c `q8_0_lane_tile`), Q4_K (matmul_q4k.c
  `q4k_lane_tile`) and Q6_K (matmul_q6k.c `q6k_lane_tile`) interleave four tokens' activations in
  4-byte groups per call (llama.cpp's q8_0_4x4 / q4_K_8x4 layouts applied to the activations, the
  GGUF rows left in place), so one `vdotq_laneq_s32` gives four tokens' exact sums; NEON forms of
  `quantize_to_q8k` and `tn_quantize_q8_0_act`. AMX tiles for Q4_K (q4k_amx.c: B from the x8
  repack, A the Q8K blocks in place) and Q6_K (q6k_amx.c: A the Q8K 16-byte groups, B the codes
  as q - 32), both from 16 tokens. Plain F32 KV stores (attention.c). 512-row prefill passes in
  generate_ex where AMX runs. A 384-byte prefetch of the four rows in the Q8_0 decode GEMV.
  tools/bench_pp (pp/tg in process, `--batch`, logits hash, TN_STEP_TIMING report).
- Why: ROADMAP 3.2 and priority 7; the CPU trailed llama.cpp in prompt processing on every host.
- Bits: every new kernel gives each result the bits of the kernel it replaces (integer sums are
  exact; the float steps are the old C expression in the old order, in the Q4_K/Q6_K NEON tiles
  deferred per 16-block run because a vector accumulation rounds differently under FMA
  contraction). Tests compare batched with per-token by memcmp, each with a planted bug shown to
  fail it.
- Measured: wixa (Cortex-X1C, 4 threads) pp512 Q8_0 95.2 -> 121.2 tok/s (llama.cpp 143),
  Qwen2.5-1.5B Q4_K_M 52.3 -> 107.2 (109.0). Xeon 8488C (16 threads) pp512 Q8_0 669 -> 734
  (860 in 512-row passes; llama.cpp 874), Q4_K_M 367 -> 691 (781; 887); short-context decode
  Q8_0 55.3 -> 60.7 (llama.cpp 73.5), the prefetch's (plain AVX2 GEMV on floki 26.9 -> 28.3).
  The plain KV stores leave BitNet b1.58 decode unchanged (83.3 vs 83.2 tok/s, 6 rounds).
  Report: docs/reports/cpu-prefill-2026-11-29.md.
- 512-row passes: generate_ex, so the CLI, the REPL, --agent and the server's sequential and
  exclusive jobs; the batch core keeps 128. AMX tests: DAVROS_REQUIRE_AMX=1 fails them when the
  tiles are off.

### 2026-11-30: w7-models review fixes (wip/w7-models)

- What: Llama 4 expert types the fused executor cannot run are refused at load, and a
  refused MoE layer fails the step (`moe_ffn_forward()`, `ffn_forward()`,
  `transformer_layer_forward()` return TernaryError; `transformer_forward()` NULL). The
  absorbed MLA head count and heads x width products are bounded. `run_state_kv_reserve()`
  and `_release()` handle `mla_kv_cache` (`RunState.mla_kv_row`). The MoE-family loaders keep
  the token table in the file (`embd_raw`, `gguf_row_bytes()`) except qwen3moe, and build the
  BF16 copy only as the head. `tn_dense_row_bytes()` sizes BF16. `load_gguf_model()` frees the
  store on a refusal. CFLAGS_DEBUG carries the version define.
- Why: the review of the branch (findings 1 to 7).
- Affected: gguf_loader.c, gguf_reader.c/.h, embedding.c/.h, moe_ffn.c/.h, ffn.c/.h,
  forward.c/.h, batch_core.c, spec_decode.c, dist_worker.c, dist_plan.c, run_state.c/.h,
  mla_run_state.c, model_load.c, dense_matmul_dispatch.h, tools/src_compare.c, Makefile,
  tests/test_gguf_loader_checks.c, test_gguf_loader_qwen3moe.c, test_startup_paths.c.
- Checked: each fix's test fails without it; malformed-file run LSan-clean; Qwen3.5-2B Q4_K_M
  max RSS 1277 MiB (was 4187); 4-chunk PPL unchanged.

### 2026-11-29: DeepSeek split layout, Qwen3.5 quants, Llama 4 (wip/w7-models)

- What: `deepseek2` in the current llama.cpp layout (split `attn_k_b`/`attn_v_b`,
  `key_length_mla`, query LoRA, MTP layers skipped) runs absorbed MLA over a latent cache
  (`RunState.mla_kv_cache`, `mla_absorbed_forward_rows`, the single-token path is the
  rows path with one row); DeepSeek-V3 routing (`exp_probs_b`, expert groups). `qwen35`
  loads every projection in its file's type (`q35_proj`, `q35_ssm_type`) and the linear
  attention clears its state at position 0. `llama4`: chunked RoPE layers with a weightless
  QK norm, NoPE layers with query temperature (`Config.nope_step`, `attn_chunk`,
  `attn_temp_*`, `qk_l2_norm`), interleaved MoE (`MoEConfig.moe_layer_step`) with the
  routing weight on the expert input (`weight_before_ffn`, `MOE_GATING_LLAMA4`) and a shared
  expert loaded zero-copy. The MoE-family loaders and the generic loader's F32 embedding
  look tokens up in F32 rows.
- Why: ROADMAP "Models davros cannot run yet": these families were refused.
- Affected: gguf_loader.c, mla_attention.c, mla_run_state.c, qwen35_attention.c,
  qwen3moe_attention.c, moe_ffn.c, moe_router.c, config.h, moe_config.h, weights.h/.c,
  moe_weights.c, run_state.h/.c, kv_strategy.c, dense_matmul_dispatch.h
  (`tn_dense_row_bytes`), tests/test_gguf_loader_checks.c, test_moe.c.
- Checked: docs/reports/models-2026-11-29.md (PPL within 0.15% of llama.cpp on
  DeepSeek-V2-Lite, GigaChat3.1 and Qwen3.5-0.8B Q8_0/Q4_K_M).
- Left: the `deepseek-v3` and `kimi-k2` pre-tokenizers, FP8 (B15), MTP as a draft (B14c),
  GPU paths, batched Qwen3.5.

### 2026-11-29 — laya for pg.ddx.io: /v1/systemone/batch, davros batch, convert_laya.sh (wip/w7-laya)

- What: `POST /v1/systemone/batch` (laya-serve's route: `states` up to 64, one job, `{results,
  total_usage}`, each result bit-identical to the single route's); `davros batch` accepts
  `/v1/rerank`, `/v1/systemone` and `/v1/systemone/batch` lines; `tools/convert_laya.sh` wraps
  llama.cpp's converter and `davros --quantize` into F32/F16/Q8_0 files with sums; the systemone
  parse runs on the blocking pool.
- Why: pg.ddx.io's request (a laya-serve client posts several states a request to
  `/v1/systemone/batch` for a laya fine-tune; items 2-4: converter, JSON lines, batching).
- Affected: transformer/encoder.c (attention), api/systemone.c/.h, api/http_server.c (route,
  api_batch_route, pool parse), api/openapi.c, cli/batch_cmd.c/.h, tools/convert_laya.sh,
  tests/e2e_encoders.sh, tests/test_openapi.c, docs/WEBUI_GUIDE.md, CHANGELOG.md.
- Measured: laya 0.4.15 fp32 CPU against the F32 GGUF on 300 synthetic states (30-702 tokens):
  every probability within 2.5e-6 and every decision equal, for a laya fine-tune and for
  typed-decisions (60 states, 34 questions); F16 gives the same bits as F32 (laya ships F16
  weights); Q8_0 misses the 1e-3 bar (max 0.016-0.019).
- Encoder attention: P V read V through 64 row pointers 4 KiB apart and gcc kept the
  accumulators in memory (4.6 GFLOP/s a thread); each head's V tile is now packed once per layer.
  Same sums in the same order: 40 encoder replies byte-identical to master. gcc builds, floki 4
  P-cores, 16 states: 300 tokens 0.97 -> 1.22 states/s, 720 tokens 0.31 -> 0.48 (laya fp32
  1.15 / 0.47). clang already kept the sums in registers: flat (0.0-0.7%) on an i7-8809G. A
  four-row Q K^T kernel was dropped in review: no gain under gcc, 30% slower under clang.
- Review fixes (2026-12-01): the batch parse is bounded (413 for a state or question over 50000
  characters and for more than 64 states or questions, as laya-serve; a running token total;
  a stop poll for shutdown and hang-up, `conn_peer_closed` in api/conn_io.c); `davros batch`
  sends encoder lines one at a time and names an over-8 MiB line; convert_laya.sh writes each
  file under a temporary name; a 64-wide-head unit fixture covers the P V tile and both
  half-tiles; `enc_exp_neg`'s signed shift (pre-existing UB) fixed.
- Open: laya cuts a state at its checkpoint's `max_len` (1024) and davros does not (the GGUF has
  no `max_len` key); laya-serve splits a batch over its token budget, davros refuses it (400);
  `conn_peer_closed` does not see a TLS client's hang-up.

### 2026-11-29: libxtc submodule to v2026.11.29 (wip/w7-xtc)

- What: third_party/libxtc moves from d51d9c8a (main, 2026-11-19, ABI 2.3-era) to f51a282c
  (tag v2026.11.29, ABI level 2.4.0, 303 commits past 5329e2e0). No davros call changed: 2.4
  only appends (54 symbols, 5 size-first structs grown). Three adjustments: illumos links
  -lkstat -llgrp (xtc_topology); the MSVC xtc target links advapi32 (xtc_fs_mkdir_mode);
  test_engine_restart expects 3 restarts for max_restarts 3 (a358da69 stopped counting the
  refused restart, report 19/21.10), and test_rt_stats compares the libxtc version with
  xtc_version_string() (the release name is CalVer since 2026.11.23).
- Why: 2.4 carries what davros reported: child-to-parent xproc messages and a supervised
  xproc child (21.5, for --isolate-engine), xtc_par (21.1), xtc_topology and
  xtc_thread_set_cpus (21.2), restart backoff (21.3), xtc_thrd_wait (21.7), RCU domains and
  the report-22/23 RCU fixes, xtc_mem_avail, xtc_net_dial_deadline, the macOS thread-exit TLS
  fix, and the blocking pool's fork reset.
- Affected: third_party/libxtc, Makefile (SunOS LDFLAGS), CMakeLists.txt (MSVC xtc link),
  tests/test_engine_restart.c, tests/test_rt_stats.c, CHANGELOG.md.
- Left as is: model_registry_reclaim's rmu and double synchronize (the report-22 workaround)
  stay correct under 2.4 and can go in a follow-up.

### 2026-11-30 — One device allocation per CUDA part (wip/w7-tp review F7)

- What: cu_model.c's weights, norms, biases, head, RoPE table and step scratch are pieces of one
  `cudaMalloc` (`arena`, 256-byte aligned pieces, `dev_take`), sized by `part_layout`, which
  `cu_tp_fixed_bytes` / `cu_model_fixed_bytes` also return (plus the dequant scratch and the KV
  allocations' rounding, in 2 MiB granules). `device_bytes` counts each allocation at its granule
  cost (`alloc_cost`); the encoder's uploads keep their own allocations.
- Why: one allocation per weight lost up to 2 MiB each to `cudaMalloc`'s rounding (12.7% of
  SmolLM2-1.7B Q8_0), which the count did not see.
- Affected: cuda/cu_model.{c,h}, tests/test_cu_model.c (parts 12 and 13 against cudaMemGetInfo),
  cli/device_multi.c (MULTI_RESERVE's comment).

### 2026-11-30 — Tensor parallel in the CUDA module; N pipeline groups (wip/w7-tp)

- What: `--tensor-parallel N` groups a `--device` list in runs of N; each run is one part made
  by the new op `part_create_tp` (ABI 12, after `part_fixed_bytes`; also `tp_supported`,
  `tp_fixed_bytes`, `tp_kv_bytes_per_pos`). In cu_model.c a rank holds whole KV-head groups
  and FFN rows in 32s (`tp_shape`), weights sliced in GGUF blocks (`tp_slice`; K-quant column
  slices off 256 held as F16 for Q4_K/Q6_K, Q8_0 for Q5_K/Q3_K/Q2_K: `tp_slice_type`); `tp_out` all-reduces after wo and w2 with
  `cu_tp_allreduce` (publish to host-mapped memory, 1-thread spin on flags, rank-order sum:
  identical bits on every rank; device-memory counter so graphs replay). `CuTp` steps every
  rank, rank 0's stream waits on the others' end events (one fence). Without a graph for
  every rank the ranks' launches interleave per layer (a full launch queue cannot starve a
  spin). Rank 0 alone holds the classifier. The batch core runs one pipeline group per part
  (`BATCH_CORE_MAX_GROUPS` 16, rebalance to the group with the fewest).
- Why: the 72B over four T4s ran a 4-stage relay with at most two stages busy.
- Affected: backend.h, every ops table, cu_model.c/.h, cu_kernels.cu/.h, cu_backend.c,
  cu_compat.h, to_q8_0.h (`dv_q8_0_block`), device_multi.c (`group_runs`, `part_on`,
  `kv_per_pos`), device_setup.c, args, davros_config.c, api_info.c, batch_core, engine.c, DST
  fake core and shapes, test_engine, test_cu_model part 13, test_args, e2e_multi_gpu.sh.
- Not done: TP on Vulkan and HIP (HIP builds the code, untested), NCCL, peer copies, the
  classifier split by vocabulary, a Q4_K/Q6_K tensor-core GEMM (the 72B's batched steps run on
  the GEMVs because no F16 copies fit).

### 2026-11-30 — owned embedding and head buffers keep their pages (wip/w7-formats review)

- What: `GGUFTensor.owned` is 1 when a Hugging Face SrcModel's tensor points into a buffer the
  SrcModel owns (src_tensor_add tests the address against the shard mappings); the loader's
  `release_converted()` leaves those pages alone where it used to call `mapped_file_release()`
  on token_embd and output unconditionally. hf_config.c no longer refuses a misaligned
  embed_tokens or lm_head (it is copied, as other misaligned tensors are).
- Why: FP8 embed_tokens/lm_head (F16 copies) and GPTQModel lm_head=True heads made those two
  tensors owned buffers, against src_model.c's NB that they always point into a shard. The
  release then ran MADV_DONTNEED on heap memory: harmless only because nothing read the buffer
  again (review finding 8).
- Affected: core/gguf_reader.h, core/src_model.c, core/gguf_loader.c, core/hf_config.c.

### 2026-11-30 — Q4_0 / Q5_0 prompt tiles (wip/w7-formats)

- What: parallel_matmul_q8a_tokens runs Q4_0 and Q5_0 weights as 2-row x 4-token tiles on
  AVX2 (`q4_0_tile`, `q5_0_tile`) and on VNNI for Q5_0 (`tile_q5_0` in q8_0_act_vnni.inc): each
  weight block is decoded once per 4 tokens instead of once per token. Each pair keeps the
  single-token dot's own accumulator and expressions, so results keep its bits.
- Why: AWQ and GPTQ checkpoints load as Q5_0 and Q4_0; their prompts ran 2.3-2.5x slower than
  Q8_0's (which had a 4x4 tile) on floki.
- Affected: math/q8_0_act.c, math/q8_0_act_vnni.inc.

### 2026-11-30 — FP8 checkpoints read as F16 (wip/w7-formats)

- What: safetensors.c accepts F8_E4M3 (as `ST_DTYPE_F8_E4M3`, not a GGUF type); hf_quant.c reads
  `quant_method` `fp8` (`weight_block_size`) and compressed-tensors `float-quantized`
  (tensor/channel/block strategy) and converts each E4M3 linear with its `weight_scale_inv` or
  `weight_scale` to F16 (`hf_fp8_to_f16`, `tn_e4m3_to_f32` in core/fp8.h); `input_scale` is
  dropped; FP8 MoE experts are refused.
- Why: ROADMAP 5.10/5.15 "FP8". F16 holds every E4M3 value times a BF16 scale within F16 rounding
  (relative RMS 1.3e-4), so no new kernel is needed for correctness; an FP8 kernel would halve the
  bytes again (not started).
- Affected: core/fp8.h, core/hf_quant.{c,h}, core/hf_config.c, core/safetensors.{c,h}.

### 2026-11-29 — AWQ and GPTQ checkpoints repacked at load (wip/w7-formats)

- What: core/hf_quant.c reads `quantization_config` (awq gemm, gptq / gptq_v2, 4 and 8 bits) and
  repacks each linear's `qweight`/`qzeros`/`scales`/`g_idx` into GGUF blocks: AWQ and asymmetric
  GPTQ 4-bit to Q5_0 (code q - z + 16), symmetric GPTQ 4-bit to Q4_0, symmetric 8-bit to Q8_0, all
  exact; act-order (a `g_idx` that mixes groups inside 32 inputs) and asymmetric 8-bit are
  requantized to Q8_0. hf_config.c names the result `<base>.weight` and runs it through the llama
  row permutation; AutoGPTQ's all-zero biases are dropped; the packed parts' pages are released.
  safetensors.c accepts I32.
- Why: ROADMAP 5.10/5.15 "AWQ, GPTQ": vLLM and SGLang serve these checkpoints directly.
- Affected: core/hf_quant.{c,h}, core/hf_config.c, core/safetensors.{c,h}, CMakeLists.txt.

### 2026-11-29 — BF16 projections kept as BF16 (wip/w7-formats)

- What: `WEIGHT_TYPE_BF16`: the dense loader and `load_proj_typed` keep BF16 projections in the
  mapped file; one row runs `parallel_matmul_bf16` (AVX-512/AVX2/NEON/scalar), several rows
  `tn_matmul_bf16w_batch` (the F16 batch path with BF16 rows: `tn_vec_dot`'s bits at any row
  count, the tiled GEMM from 8 rows); the Vulkan and CUDA uploads convert to F16; OpenVINO
  reads it through `gguf_dequant`.
- Why: ROADMAP 5.10/5.15 "BF16 kept as BF16 instead of F32": every Hugging Face BF16
  checkpoint was 2x its size in RAM and decoded at half speed.
- Affected: core/gguf_loader.c, core/weights.h, math/parallel_matmul.c,
  math/batched_matmul_f16.c, math/gemm_tiled*.{c,h,inc}, transformer/dense_matmul_dispatch.h,
  gpu/vk_model.c, cuda/cu_model.c, backend/to_q8_0.h, ov/ov_graph.c, quant/fit_measure.c.

### 2026-11-29 — Device-list context from exact part bytes (wip/w7-tp)

- What: backend op `part_fixed_bytes` (ABI 12, appended last), implemented by the CUDA module
  from the upload's own size functions (`plain_bytes`, `tr_layout`); `device_multi.c` rooms are
  free memory less 512 MiB for such a backend (85% otherwise), `layers_cap` and `fit_ctx` count
  part bytes, the measured split lowers its probe context until the caps hold the model, and
  `placement_fit_ctx` takes the largest multiple of 256 that fits.
- Why: the 72B over four T4s got 256 tokens a request (mistakes 2026-11-29).
- Affected: backend.h (ABI 12), every ops table, cu_model.c, device_multi.c,
  placement.c; tests test_placement (test_context_72b), test_cu_model (part 12).
- Merge note: rebased over w7-vk's ABI 11 (`DvHost.kv_type`, no ops), so this op and the four
  tensor-parallel ops are ABI 12; w7-place's op follows as 13.

### 2026-11-27 — Windows beyond the build: every test, e2e under Git Bash, ARM64 NEON (wip/w5-win)

- What: the MSVC test build compiles the library once (an object library: 28,526 steps became
  under 1,000); all 147 tests build and pass with MSVC on x64 (wini) and ARM64 (wina), with
  POSIX-only parts skipped by name; config/cache saves, --kv-offload and the update check work
  on Windows; MSVC ARM64 runs the NEON kernels (TN_HAS_NEON from _M_ARM64) and the hardware
  profile reads cores, caches and free RAM there; tests/windows/e2e_env.sh runs the e2e
  scripts under Git Bash.
- Why: ROADMAP Stage 4 items 3 and 6 (Windows tests, e2e, CPU A/B).
- Affected: CMakeLists.txt, runtime/file_io (davros_mkdir_parents), config/davros_config.c,
  core/bw_cache.c, update/update_check.c, memory/file_backed.c, kv_cache/kv_disk.c,
  core/platform.h, math/cpu_features.c, threading/cache_probe.c, core/hardware_profile.c,
  core/isa_need.c, api/http_server.c (test faults), tests/*.
- Review fixes: the process opts out of Windows power throttling (EcoQoS) at start-up; the
  update check's curl.exe inherits only its pipe and NUL; stdout flushed on the Windows
  --server path; the ISA check counts BMI1/BMI2 for MSVC /arch:AVX2; the banner names a VNNI
  tier only when the build has its kernels; the Git Bash kill/wait wrappers are gone.
- Measured (wini, Core Ultra 7 258V, 8 threads, High performance plan on AC, benchlock, 3
  rounds alternated): SmolLM2-1.7B Q8_0 decode 34.3 tok/s against llama.cpp b12211 cpu-x64
  30.6 and 14.4 without the opt-out, prefill 119 against 98 and 44; Q4_K_M decode 46.8 against
  44.9 and 16.8, prefill 147 against 202 and 64. Serving --parallel 16: Q8_0 c1/c4/c16 19.3/
  28.0/30.0 against 17.4/24.9/27.1, Q4_K_M 25.0/33.4/36.9 against 28.7/42.4/49.4. Every
  earlier Windows x64 CPU number (the 14.3 vs 27.0 A/B, its serving rows, the 68 tok/s
  one-thread figure, the OpenVINO report's CPU columns) measured the throttling, not the
  kernels: the MSVC VNNI Q8_0 kernels gained nothing when prototyped. wina (Snapdragon 8cx Gen
  3) 1.7B Q8_0 decode 15.2-15.4 tok/s against master's scalar 5.1; EcoQoS applies there too
  (14.7 with the opt-out against 12.6 without).

### 2026-11-26 — GGUF models on x86 CPUs without AVX2 (wip/w5-avx)

- What: `core/isa_check.c` (built for plain x86-64) refuses before main when the build's global
  flags use a feature the CPU lacks (`core/isa_need.c`), naming it; `TN_CPU_DISABLE=a,b` hides
  features for tests and masks `tn_cpu_features_detect()`. The direct-call kernel TUs
  (`KERNEL_TUS`) follow `-march` in release and debug (no forced `-mavx2`); `make dist` and
  `cmake -DDAVROS_DIST=ON` compile them three times (baseline, AVX2, AVX-512; renamed by
  `include/math/kernel_copies.h`) and `src/math/kernel_dispatch.c` calls the copy the CPU runs,
  fixed before main (`davros --version`: `Model kernels: ...`). Below AVX2: the Q8_0 dot's block
  fmaf is formed inline (glibc's software `fmaf` cost 42 ns a call), SSSE3 Q8_0 dots and
  activation quantizer, a `target("avx,f16c")` F16 GEMV.
- Why: on meh (Xeon E5-2697 v2) every GGUF model died with SIGILL; the release binary could not
  run below AVX2 at all.
- Verified: release kernel objects identical to master on AVX2 and AVX-512 hosts (objdump, all 19
  TUs); meh golden_regression 29/29 (release) and 32/32 (dist) on Q8_0 and F16, e2e_completions,
  the `--placement auto` probe with a Tahiti GPU; t4 gcc/clang matrix; t4 dist golden with each
  copy. meh decode, SmolLM2-1.7B Q8_0 12 threads: 2.1 to 10.8 tok/s; SmolLM2-135M F16: 12.7 to
  65 tok/s.
- Review fixes (`/scratch/davros/reviews/w5-avx.md`): rebased on master 74dcfea0 (w5-gemm's
  `gemm_tiled_avx2` in the reduced `AVX2_TUS`, `gemm_tiled_avx512` in `AVX512_TUS`; neither in
  `KERNEL_TUS`); CMake links `${DAVROS_KCOPY_OBJS}` into dst_engine, ov_probe and ov_prefill and
  builds isa_check.c without SSE3 and up; RELEASING.md says MSVC needs AVX2; the F16 GEMV test
  runs at n = 91; a v2-only build that refuses says the CPU is below x86-64-v2. Also master's
  CMake dst_engine links again (batch_cmd.c left out, as the Makefile does). Verified: arnold
  clang matrix and release objdump against master (18 of 19 kernel TUs and the gemm_tiled TUs
  identical; matmul_f16 differs only in parallel_matmul_f16); meh make dist golden, the AVX2
  copy under qemu Haswell, `cmake -DDAVROS_DIST=ON -DDAVROS_DST=ON`.

### 2026-11-26 — w5-mgpu review fixes (F1-F5, F7, F8, F10)

- What: rebased on master d1b84ae0 (the HIP backend): `device_item_ok` takes `hip` and `hip:N`,
  e2e_multi_gpu finds HIP devices (F4). Then rebased on master 0ba80e27 (w5-place): the branch
  adds no backend op; it uses placement's ABI 8 `device_free` through `device_room`, which
  `size_rooms` now shares, so an integrated GPU in a list is sized by free RAM too; the fake
  "old" module plants `device_free` past its table as well as `device_driver` (F2, review
  item 10 of w5-place). An earlier GPU part's fence is waited with `dv_fence_wait_ms(fd, -1)`
  (F3). One `--gpu-layers N` with a list is refused (F5); duplicates are found by backend and
  index (`vulkan:00`, F7);
  test_placement pins the tie rule (F8); `/v1/config` `gpu_layers` with a list is the GPU parts'
  total (F10). e2e_multi_gpu runs the defaults (measured split, auto, default batch, no
  environment) against the first device alone: one request on every backend, 8 concurrent on
  Vulkan; the report and CHANGELOG say concurrent CUDA replies can differ (F1).
- Why: `/scratch/davros/reviews/w5-mgpu.md`.
- Verified: t4 e2e_multi_gpu 11/11 on two and on four T4s, e2e_engine_restart pipeline 19/19 on
  three T4s; meh e2e_multi_gpu 12/12 three times (8 concurrent default replies over the
  pipeline equal one HD 7970's); test_placement 95/95 (the planted tie bug fails it),
  test_backend_load 34/34, test_args 59/59, test_engine 93/93. After the rebase onto w5-place:
  arnold clang test_placement 153/153, test_backend_load 40/40, test_args 61/61, test_api_info
  43/43, test_engine 93/93; e2e_gpu_split 18/18 on the UHD 630 (`E2E_DEVICE=vulkan:0`); meh
  e2e_multi_gpu 12/12; t4 e2e_multi_gpu 11/11 on cuda:0,cuda:1.

### 2026-11-25 — Layers over several GPUs (wip/w5-mgpu, ROADMAP 5.6)

- What: `--device` takes a comma list (`cuda:0,cuda:1`, `vulkan:0,vulkan:1`, `cpu` first then
  GPUs; `args.c device_spec_ok`), `--gpu-layers n1,n2,...` one count per device
  (`layer_list_parse`). `src/cli/device_multi.c device_setup_multi`: opens each device, sizes each
  by `device_room` (w5-place's: `DvBackendOps.device_free`, free RAM for an integrated GPU),
  probes two layer ranges per device for a cost line and splits with
  `placement_split_n`; the pipeline's start from `placement_pipe_min_n`. `batch_core_run` leaves
  only the last part's stage for the engine's fence (earlier GPU parts wait on their device
  thread). `ENGINE_MAX_DEVICES` 17, `API_MAX_PARTS` 16, device tag 5 bits; `start_devices` one
  thread per part (gpu0..gpuK). `/v1/config features.placement.parts`, per-GPU `/metrics`.
- Why: one model on several GPUs (owner direction; ROADMAP 5.6).
- Verified: test_placement 93/93, test_args 56/56, test_backend_load 31/31, test_engine 93/93
  (three-part fenced phase), e2e_multi_gpu 9/9 on 2 and 4 T4 and on two HD 7970; serving A/B in
  `docs/reports/multi-gpu-t4-tahiti-2026-11-25.md` (c16 two T4 1.6x one, four 2.2x on 7B; two
  Tahiti 1.7x).

### 2026-11-26 — w5-fit review fixes: expert prior, Q2_K/Q3_K embeddings, measurement names (wip/w5-fit)

- What: `fit_proxy_prior()` matches `_exps`/`_shexp` names (279e00c2); the generic loader decodes
  Q2_K/Q3_K token embeddings and `--fit` may plan them for an untied embedding (9dd09326);
  `--fit-measure` files are named by source, codes, imatrix, text, chunks x ctx and
  FIT_MEASURE_VERSION 1, and `--fit` takes the newest (4011facb); `--fit-sens` labels davros's
  own files "measured+proxy", the floor survives a resume with nothing left, the dead abort field
  is gone (8ab58300); the reference pass is sized with `tn_size_mul*` and checked against free
  RAM, only names `slot_of()` maps are measured, Phi-3's fused ffn_up keeps the proxy (97c056a8);
  `--fit-calib` only for trellis plans, refused on MoE, warns on a short text, `davros.fit.ldlq`
  for `/v1/config` (cdf52635). Report re-scored. FIT_QUANT_VERSION stays 7.
- Why: review `/scratch/davros/reviews/w5-fit.md` (F1-F3, items 4-9).
- Verified: Qwen3-MOE-4x0.6B now beats llama.cpp's mixes at Q4_K_M/Q3_K_M/Q2_K size (KL 0.0541,
  0.2318, 0.7175 against 0.0613, 0.2351, 0.7760); TinyMixtral fits all below stock; e2e_fit 27/27,
  test_fit 98/98, test_fit_measure 31/31, test_gguf_loader_checks 176/176; t4 matrix.

### 2026-11-26 — --fit-measure, MoE sources in --fit, per-expert imatrix, --fit-calib (wip/w5-fit, ROADMAP 5.12, 5.17)

- What: `quant/fit_measure.c` (`--fit-measure`): LookAtMyQuant's per-tensor KL protocol on the
  CPU, a layer-major reference pass storing each layer's input rows, reruns from the tensor's
  layer through `transformer_forward_layers` (new: a layer range on absolute layer indices),
  the tensor swapped into the loaded weights and run by its own kernel; records in
  LookAtMyQuant's shape next to the source, `.partial` after every tensor (resumable); `--fit`
  uses it (cache key covers it). MoE in `--fit`: `FitItem.also` folds ffn_up_exps into
  ffn_gate_exps (one type), the proxy samples every expert with its own imatrix weights and
  weighs it by routed rows, shared-expert floor Q6_K. `--imatrix-collect` measures each routed
  expert (moe_experts.c calls `tn_imatrix_hook` per use) and shared experts. The fused expert
  executor takes Q5_K/Q3_K/Q2_K and F32/F16/BF16 experts. `--fit-calib` passes a TrhSource to
  `fit_write` (block LDLQ). `--fit-sens` reads davros's own files. FIT_QUANT_VERSION 7.
- Why: brief w5-fit (5.17 own measurement; MoE sources; LDLQ for trellis).
- Verified: docs/reports/fit-moe-measure-2026-11-26.md (rho 0.909 against LookAtMyQuant; KL
  below the proxy at 3 budgets on SmolLM2-360M; MoE results); e2e_fit 25/25, e2e_quantize 22/22
  with a MoE source; test_fit_measure, test_fit, test_moe_experts; t4 matrix.

### 2026-11-26 — w5-ov review fixes (wip/w5-ov, ROADMAP 5.7)

- What: rebased on master ea30dbfc (prefill ops ABI 10, after w5-place's 8 and w5-gpuenc's 9).
  Text: the CHANGELOG, design doc and report say the gap is mostly the CPU's 8-bit activations
  (the review's KV cosines and 5-of-5 runs), with a caveat in `--help` and the start-up line.
  Prefix cache with a prefill device (`batch_core.c`): reuse only up to a multiple of the chunk
  (`dev_align`), only blocks a cold run fills alike go to the block cache (`Slot.canon`,
  `Slot.chain`), a preempted job's prompt recompute runs on the device, `KvKey.dev` (module,
  device, driver line, chunk) in every cache key and the disk store's. Q4_K x8 read back to rows
  (`dv_q4k_unpack_x8`). Own graph cache (`<cache>/openvino/<key>.ovblob`, export/import; loads
  at normal priority, compiles at idle; logs cache hits; warns on an unwritable directory).
  Shutdown hands a compiling thread its part. Device names refused when unknown, any case;
  the model's refusal before the KV's; `bk`/`bv` refused. A stuck chunk retires its graph; a
  failed begin runs on the CPU; the declined counter counts the CPU's rows. `--engines` above 1
  runs one engine. The IR is freed after compiling except on the CPU plugin; `part_memory`
  reports what the module holds; graphs capped at half the free RAM.
- Why: the review of wip/w5-ov (`/scratch/davros/reviews/w5-ov.md`, items 1-12, 16).
- Verified: test_prefill_dev 60/60 (arnold clang ASan, wixa gcc, wini MSVC), a fake device with
  skewed KV catching each reuse rule; wini NPU: repeat 4/8 -> 8/8, warm 1.7B start 17.4 s for 5
  graphs (was 805 s); arnold CPU plugin: SIGTERM mid-compile exits in 0.25 s.
- Not done: a cache size cap; `prefill.ready` in `/v1/config` (needs an op); the preemption and
  cancel cases in test_prefill_dev (review 15); F32-activation prefill on the CPU (measured, not
  kept: 2 of 4 against 1 of 4 at 3-3.6x the CPU's prefill time).

### 2026-11-25 — the NPU through OpenVINO: davros-openvino, prefill-only placement (wip/w5-ov, ROADMAP 5.7)

- `tools/ov_prefill` profiles a graph per op; RoPE as a rotation matmul and attention as one
  SDPA op made a 256-row SmolLM2-135M chunk on the NPU 275 -> 27 ms.
- `src/ov/ov_graph.c`: a dense decoder's prompt chunk as one OpenVINO graph with the KV cache as
  input and output, positions as inputs (RoPE tables, mask), from `TransformerWeights`.
- `src/ov/ov_backend.c` (`davros-openvino.dll`/`.so`): prefill parts, graphs per past length
  compiled on a thread into the davros cache; ABI 10 appends `prefill_begin`/`prefill_end` to
  `DvBackendOps` after placement's (8) and the encoder ops (9) (`DV_BACKEND_ABI_MIN` 7: older
  modules of the same build still load).
- `src/engine/prefill_dev.c` + `batch_core.c`: a step's oldest prompt chunk runs on the device
  while the CPU runs the step's other rows; the KV goes through `kv_get`/`kv_put` into the
  slot's `RunState` (contiguous or paged). `tests/test_prefill_dev.c` (a fake device with the
  CPU's arithmetic: text identical; a dropped or misplaced KV row fails it).
- `--device openvino[:NPU|GPU|CPU|N]`, `/v1/config` `features.device.prefill`, `/metrics`
  `davros_prefill_device_*`.

### 2026-11-25 — --placement auto: a stable rule, a cached decision, memory per mode (wip/w5-place, ROADMAP 3.18)

- What: `placement_pick_stable`: 3 probe rounds, up to 7 while a deciding gain is within 2 median
  absolute deviations + 1% of its bar (`placement_more_rounds`); each mode rated on the best round
  (every step time at its least over the rounds, each drag the least step beside the other
  device over that least step alone); a challenger wins above a fixed bar,
  margin + `PLACEMENT_NOISE_FLOOR` (13%); the simplest choice is one device; after 7 rounds a
  gain over the bar by less than its band (2 deviations + 1%, at most 3%) is a tie and goes to
  one device (`placement_tie`).
  `engine/placement_cache` (decision per model content id, CPU model, SIMD backend and classifier,
  device name, backend and driver line, threads, `--parallel`, rows, `--gpu-layers` and the
  rule's constants; `--placement-reprobe`; a loaded entry is checked field by field; a decision
  taken with data left out for RAM is not stored); `/v1/config` `features.placement.auto`.
  `DvBackendOps.device_driver`, `device_host_memory`, `device_free` (ABI + 1); modules of
  `DV_BACKEND_ABI_MIN` .. the current ABI load (`dv_op_has`). Memory: `device_room` (the
  device's free bytes; free RAM for a host-memory device), `placement_heap_room`,
  `placement_fit_positions` (a mode whose weights and 256 positions a request do not fit is
  refused; auto's own split whose CPU layers' KV does not fit serves on the CPU alone),
  `tn_cgroup_mem_room`, `data_room`; FreeBSD free RAM from vm.stats (own commit). An older-ABI
  module that refuses every offer is reported by its non-ABI reason (another build).
- Why: two starts of one server could pick data or one device from one noisy probe and serve
  different text; auto could choose parts the host's RAM, a cgroup limit or the GPU's heap could
  not hold (arnold's UHD 630 OOM-killed; nuc's Vega M went down twice).
- Tried and replaced: a bar of margin + half the rounds' range (flipped 8/2 on a quiet T4, where
  the range moved more than the gain, and on arnold where one burst-hit round raised the bar to
  240%); the median gain (a burst in two of three rounds moves it); each drag at its least over
  the rounds apart from the step it divides (a burst in one round's alone phase read as no drag,
  and extra rounds pushed near-bar gains over: 135M on the T4 took data 2 of 10, review F1).
- Verified (T4 at --parallel 16, load 16-31): 135M Q8_0 and 1.7B Q4_K_M the GPU alone on 10 of
  10 reprobed starts each (master data 10 of 10); before the tie rule, 135M was data 7 of 10 with
  gains of 12.2-13.8% against the 13% bar. arnold UHD 630, MemoryMax=3G, 1.7B Q8_0 at 16
  requests: auto serves on the CPU alone (16/16 replies, peak 1047 MiB).
- Not done: a wall-clock budget for the extra rounds (review item 8).
- Not cached: the layer split and its pipeline probe (plan_split, plan_pipeline).

### 2026-11-25 — nouveau runtime-PM warning; the NVK "trellis trap" explained (wip/w5-misc, ROADMAP 5.12)

- What: `vk_runtime_pm_risk()` (gpu/vk.c) reads the opened device's sysfs entry (found with
  VK_EXT_pci_bus_info): bound to nouveau with power/control `auto`, vk_open prints one warning
  with the fix. test_vk_model runs parts 5/6 and 10's CPU references after their GPU steps.
- Why: arnold's GTX 1050 Ti failures (gr TRAP SKED, read fault at 0, job timeout) were nouveau
  runtime-suspending the GPU during and between steps; not a davros shader, not trellis.
- Affected: `src/gpu/vk.c`, `include/gpu/vk.h`, `tests/test_vk_ops.c` (planted sysfs tree),
  `tests/test_vk_model.c`, `docs/QUANTIZE.md`.

### 2026-11-25 — pipeline worker freed after a coordinator power loss (wip/w5-misc, ROADMAP 3.13 F1)

- What: `dist_plan_connect()` retries a start-up connect that fails or is refused (Busy) with
  `reconnect()`'s backoff, within `--remote-retry-s` (a different model or range stays final);
  the worker sets TCP keepalive (idle 4 s, interval 1 s, 6 probes) and TCP_USER_TIMEOUT 10 s on
  each coordinator connection through `xtc_net_apply_tcp_opts`.
- Why: libcmc 2.3 finding F1: after a coordinator died without a FIN, the worker kept the slot
  until `--client-timeout`, and a new coordinator was refused and exited at once.
- Affected: `src/distributed/dist_plan.c`, `src/distributed/dist_worker.c`, `--help`,
  `davros_config.c`, `tests/e2e_remote_layers.sh` (a SIGSTOPped coordinator, and one whose
  packets nft drops inside `unshare -rn`). Windows keeps the OS keepalive timings (libxtc applies
  only SO_KEEPALIVE there).
- Review fixes (2026-11-26): each reconnect attempt gets at least 1 s and the backoff caps at
  1 s (a worker freeing its slot as the window ended was never reached); the start-up wait is
  35 s unless `--remote-retry-s` is given; one deadline covers the start-up from the first
  attempt (a SYN-dropping host held it about 130 s, a hung peer for good) and "gave up after N s"
  says when it ran out; a wrong handshake magic is named and final. e2e: the 3 s tie, a hung
  worker at start-up, an SSH-banner peer, the keepalive case under `sudo -n ... setpriv` where
  user namespaces are blocked, a TCP_USER_TIMEOUT check (nft drops the ACKs of a reply), and
  the skip count in the summary line.

### 2026-11-26 — w5-xlmr review fixes: embeddings budget, gcc 13 vectorization, tokenizer refusal

- What: encoder `/v1/embeddings` counts all of a request's inputs against
  `--encoder-max-tokens` (400 naming the total, the cap and both remedies; Breaking: a batch of
  short inputs over 8192 tokens was 200) and stops at half of `--step-timeout` with 503
  (`src/api/embeddings.c`, two commits below the branch: a master bug, one request could make
  the watchdog exit 70); `enc_exp_neg` clamps its input by the
  float's bits, so gcc 13 vectorizes the attention exp and the bert GELU loops; `main.c`
  refuses an encoder or Unigram model whose tokenizer fails to load; the CHANGELOG's stale
  "XLM-R rerankers are not supported yet" is gone.
- Why: the review of wip/w5-xlmr (F1-F4, `/scratch/davros/reviews/w5-xlmr.md`).
- Verified (t4, Xeon 8259CL AVX-512, gcc 13.3): `-fopt-info-vec-optimized` reports both loops
  vectorized (before: "control flow in loop"); the bit clamp equals the float clamp on every
  float from -inf to 88 (0 of 3.26e9 differ; gcc 13 and clang 18). A/B against master's tanh
  GELU, benchlock, 6 rotated rounds, 6 threads on idle cores: bge-small F32 16 inputs 0.900 s
  to 0.436 (-51.5%), bge-reranker-v2-m3 F32 16 documents 7.653 to 5.781 s (-24.5%), faster in
  6 of 6 rounds; the erf GELU before the clamp sat between (0.634 s, 6.670 s). wixa
  (Cortex-X1C, gcc 14, which vectorized both loops already; benchlock from load 0.76, then
  5.4-7.3 from the run's own 6 threads): bge-small 0.510 to 0.451 s (-11.5%, 6 of 6 rounds),
  bge-reranker-v2-m3 20.14 to 19.85 s (-1.4%, sd 1.07, 4 of 6). These replace the arnold
  figures in the entry below, which were taken at load 4-14 and are noise. t4 matrix (gcc and
  clang release/test/debug, 142 test binaries each, golden 28/28, every e2e), e2e_encoders
  23/23 with all five models (the embeddings budget, deadline and tokenizer refusal included)
  and e2e_embeddings 18/18 on the t4 and wixa.

### 2026-11-25 — encoder layers on Vulkan and CUDA (wip/w5-gpuenc, ROADMAP 5.13)

- What: backend ABI 9 adds `enc_create`, `enc_free`, `enc_memory` and `enc_run` after ABI 8's
  `device_free` (`DvEncStep`: rows, sequence bounds, positions, layer range, abort poll), and
  `DvHost` gains `encoder_size` and `enc_layer_size` at its end, which `dv_host_refused`
  compares as it does `DvBuild`'s sizes (`DvBuild` itself is unchanged). The loader takes an
  ABI 7 or 8 module only from the same build (the build id check); `dv_op_has` finds no encoder
  ops in one, and `encoder_setup` then refuses `--device` for an encoder model (the server
  exits 1), naming the flag to drop; nothing falls back to the CPU. `EncRun.dev`
  (`EncDevice`) makes `encoder_hidden` and `encoder_decide` hand their layer loops to the device;
  embeddings, final norm, pooling and the heads' scorers stay on the host. `device_setup`
  routes an encoder to `encoder_setup` (no parts, no KV; `ApiContext.enc_dev`). Vulkan:
  `gpu/vk_encoder.c` on the decoder's matmul shaders (`vk_weight_upload` split out of the
  upload) plus `enc_ln`, `enc_ew`, `enc_rope`, `enc_attn.comp`. CUDA: `cuda/cu_encoder.c` on
  cuBLAS (Sgemm for F32, GemmEx over F16 copies from `cu_weight_upload_f16`) plus `cu_enc_*` in
  `cu_kernels.cu`. Both submit about 1e10 (Vulkan) or 4e10 (CUDA) flops at a time and poll the
  abort between. `tests/test_enc_device.c` drives either module through `dv_backend_load`;
  `e2e_encoders.sh` and `e2e_embeddings.sh` take `E2E_DEVICE`. Rebased on w5-xlmr: bert's FFN
  GELU on the device is the CPU's erf (`enc_gelu_erf_vec`, `enc_exp_neg`, clamped with max where
  the CPU clamps the bits); `cu_encoder.c` goes through `cu_compat.h`, so davros-hip.so carries it.
  Under `E2E_DEVICE` the XLM-R rerank check against transformers takes 1e-4 (CPU 1e-5); the
  device-against-CPU checks carry the GPU's correctness.
- Why: ROADMAP 5.13 (the encoder ran on the CPU even with `--device`).
- Verified (rebased on 00792b85): test_enc_device 56/56 over 9 models (bge-m3 and
  bge-reranker-v2-m3 included) on the UHD 630 and the T4; e2e_encoders 28/28 and e2e_embeddings
  18/18 with E2E_DEVICE on both (device against CPU: embeddings within 2.4e-7, rerank 2.3e-5,
  systemone 2.6e-5; a tanh GELU planted on the device fails both); before the rebase 2x HD 7970
  (23/23 each, F32/F16) and Vega M (43/43, 7 models); HIP compiles for gfx90a, gfx942, gfx1100
  with no warnings and no spills, not run; A/B on nuc and the t4 in the commit messages and notes.
- Review fixes (2026-11-26, rebased on 74dcfea0, w5-place's ABI 8): the encoder ops follow
  `device_free` as ABI 9 and use `dv_op_has` (the branch's own `DV_HAS_OP` and loader change are
  gone); the encoder sizes left `DvBuild` for `DvHost`'s end. `embed_ids_batch` takes the
  `EncDevice`, so `/v1/embeddings` keeps master's 64-input batches on the device, and
  e2e_embeddings requires `davros_gpu_submits_total` to grow across a request under
  `E2E_DEVICE` (a NULL device there fails only that check). A failed CUDA allocation or launch
  no longer poisons later runs (`cudaGetLastError` on every failure path of `cu_enc_run` and in
  `cu_enc_create`), and each failed run logs one line, on Vulkan too; test_enc_device forces a
  scratch failure (`DAVROS_TEST_ENC_OOM`) and needs the next 9-row run to equal the CPU. The
  CUDA rows go up and down with `cudaMemcpyAsync` on the device's stream. The docs give the
  quantized-file gaps (Q8_0 rerank scores up to 5e-2 between GPU and CPU) and the UHD 630 Q8_0
  case. Verified: arnold UHD 630 test_enc_device 82/82 over 10 models, e2e_encoders 28/28,
  e2e_embeddings 19/19; meh 2x HD 7970 (F32/F16) 41/41, 15/15, 19/19 on each; CUDA (pip nvcc
  13.5, sm_75 + sm_89) and HIP (gfx90a, gfx942, gfx1100) modules build with 0 warnings, not
  run: the CUDA runs and the real out-of-memory reproduction are owed.

### 2026-11-25 — SentencePiece Unigram tokenizer and XLM-RoBERTa encoders (wip/w5-xlmr, ROADMAP 5.13, 3.21)

- What: `src/tokenizer/tokenizer_ugm.c` (GGUF tokenizer model `t5`: llama.cpp's
  `llm_tokenizer_ugm`, precompiled charsmap, Viterbi, `<unk>` runs merged); unknown tokenizer
  models refused at load (were SentencePiece with a warning); bert FFN GELU erf instead of
  tanh; XLM-R section of `tests/e2e_encoders.sh` with assets in `tests/assets/encoder_ref/`.
  XLM-R itself needed no new graph: llama.cpp's converter writes it as arch `bert` with the
  position rows already shifted past the padding offset.
- Why: bge-m3 and bge-reranker-v2-m3 were refused or tokenized wrong (ROADMAP 5.13).
- Verified (arnold): ids equal llama.cpp `/tokenize` on 97 texts; bge-m3 embeddings 1.5e-7 and
  bge-reranker-v2-m3 scores 8.1e-6 from transformers float32 (F32 and F16 files); e2e_encoders
  15/15, e2e_embeddings 18/18 (also wixa gcc). The vectorized erf GELU against the old tanh one,
  6 interleaved rounds, 6 threads, benchlock: nuc (i7-8809G) bge-small 16 inputs 0.785 to
  0.482 s, bge-reranker-v2-m3 F32 64 documents 36.0 to 28.2 s; wixa (Cortex-X1C, gcc) 0.511
  to 0.453 s and 16 documents 20.29 to 19.79 s; arnold (load 4-14 from other workers, noisy)
  medians 0.879 to 0.720 s and 57.3 to 50.4 s, erf faster in 10 of 12 paired rounds. t4 matrix
  (AVX-512): every leg passes but test_mamba2, which fails on master too (AVX-512 exp).

### 2026-11-25 — RVV kernels for every quant type, at the X100's cost model (wip/w5-rvv)

- What: `src/math/matmul_rvv.c` gains Q4_0, Q4_1, Q5_0, Q5_1 row dots (one shared row loop,
  `rvv_row_q8a`) and Q5_K, Q3_K/Q2_K block dots (`tn_rvv_q5k_block_dot`,
  `tn_rvv_q2plane_block_dot`, called from matmul_kq.c's block-sum helpers). Every kernel stores
  its block reductions to a stack array (vse32) and runs the float updates after them, and runs at
  the smallest LMUL its data fills, strip-mined for VLEN 128 (Q6_K stays at m1, vl 16).
  `tools/rvv_vlen_check.c` checks every integer dot at any VLEN under qemu.
- Why: brief w5-rvv; Q5_0 took 67% of a davros-quantized Q4_K_M's decode. perf put 55% of the
  Q4_0 dot on the stall after `vmv.x.s`, and a microbenchmark showed the X100 costs an op by LMUL,
  not vl (e8 m2 vl 32: 0.40 s; m1 vl 32: 0.20 s; mf2 vl 16: 0.15 s).
- Verified (lixr): unit tests bit-exact against scalar, planted bugs fail; rvv_vlen_check 0
  mismatches at VLEN 128-1024 (gcc and clang, x86 qemu 10.2.2); A/B 6 rounds against master,
  8 threads: SmolLM2-1.7B Q4_K_M 5.90 -> 7.43, Q4_0 3.29 -> 7.51, Q5_K_M 1.87 -> 6.87, Q3_K_M
  1.52 -> 5.87, Q2_K 1.25 -> 6.41, Q8_0 5.97 -> 7.75; 1.6x to 2.6x llama.cpp 7d7f028's RVV build.
  Report: docs/reports/rvv-2026-11-25.md.

### 2026-11-25 — Tiled F16/F32 GEMM from 8 rows; batched /v1/embeddings (wip/w5-gemm, ROADMAP 5.13)

- What: `src/math/gemm_tiled.c` (`tn_gemm_tiled_f32` / `_f16`): 4 weight rows x 3 tokens of
  register accumulators, row blocks of about 64 KiB (F16 converted once per block into per-thread
  scratch), token blocks of about 96 KiB, called by `tn_matmul_f32_batch` / `tn_matmul_f16_batch`
  from 8 rows when `tn_vec_dot` is `vec_dot_avx2`, `vec_dot_avx512` or the NEON `vec_dot` (each
  pair summed in that function's order: same bits as before at any row count). The tiles are
  per ISA (`gemm_tiled_avx2.c` in AVX2_TUS, `gemm_tiled_avx512.c` in AVX512_TUS,
  `gemm_tiled_neon.c`); `gemm_tiled.c` stays at the baseline ISA with TN_FORCE_DISPATCH_ALL in
  `make dist`, so the released binary runs the AVX-512 tile too. `embed_ids_batch()` and
  `encoder_embed_seqs()`: `/v1/embeddings` gives an encoder up to 64 inputs / 4096 rows per pass.
  The encoder's FFN activation and LayerNorms, and the decoder's batched SwiGLU activation (8+
  rows), run on the pool by rows.
- Why: the w4-enc review traced F16/F32 rerank at 2.5-3x llama.cpp to the row-at-a-time batched
  kernels (two loads per FMA); after the GEMM, a profile put the remaining gap in single-threaded
  activations (bge GELU 703 of 1030 ms) and LayerNorm.
  The AVX-512 tile follows `vec_dot_avx512`'s order (16-lane chain, one 8-lane step, tail),
  tested on the t4's Xeon 8259CL. The decoder's batched activation runs one row per call, so
  silu_avx512's scalar tail does not make a row's bits depend on the row count. The encoder's
  attention tiles each sequence's keys from its own first row, so a batched input or rerank
  pair gets the bits it gets alone (before, a tile grid from the batch's row 0 moved values by
  up to 2.1e-7).
- Not covered: `--simd scalar` on x86 keeps the row kernel (on ARM `tn_vec_dot` is always the
  NEON `vec_dot`, so the tile runs there too, with the same bits); fewer than 8 rows keep it
  (measured mixed on wixa, 0.56-1.55x); decoder embedding models still run one input per pass.
  Rows wider than 8192 lose half the rate: from n = 4096 a row block is 4 rows and every block
  streams all of x (t4, 16 threads, F16, 512 tokens: 600-650 GFLOP/s up to n = 8192, 286 at
  n = 28672, master 88); blocking over n with the vector accumulators carried between blocks
  would keep the bits. `/v1/embeddings` batches keep the encoder scratch they grow (up to 4096 rows, about 145 MB at
  dim 384 and ff 1536) for the device thread's life.
- Verified: test_batched_matmul (bits against `tn_vec_dot` per pair, two token blocks, plus a
  double-sum tolerance), test_gguf_loader_checks (batched embeddings and rank scores equal one
  at a time, bit for bit); embcmp 16/16 identical on bge-small, modernbert-embed and bge-m3;
  e2e_encoders with the same max diffs from llama.cpp; a 9600-shape bit sweep on the
  dist objects (AVX-512 and AVX2 tiers) and on NEON; nuc and wixa A/B 6 rounds against master
  and llama.cpp 7d7f028 (see the commit messages; summary in the CHANGELOG line).

### 2026-11-25 — HIP/ROCm module from the CUDA sources (wip/w5-hip, ROADMAP 5.5, 5.14)

- What: `include/cuda/cu_compat.h` maps the CUDA runtime and cuBLAS names the module uses to
  HIP's and hipBLAS's under `DAVROS_HIP`; `make HIP=1` (`HIP_ARCH`, `ROCM_PATH`) and CMake
  `-DDAVROS_HIP=ON` build `build/davros-hip.so` from `src/cuda/` with hipcc; `--device hip[:N]`,
  `--list-devices`. Shuffles go through `CU_SHFL_XOR`/`CU_SHFL` at width 32 (the kernels' warps
  are 32 lanes; a wave64 holds two), `cu_dp4a` maps to sdot4/sudot4 or `v_dot4c`, the mma.sync
  kernels report unusable on HIP (`CU_TENSOR_CORES` 0) and trap if launched. `src/cuda/hip_module.map`
  exports only the entry (hipcc ignores -fvisibility for kernel handles).
- Why: one source of truth for NVIDIA and AMD; a hipify-perl copy would be a second kernel tree.
- Verified: hipcc (ROCm 7.2.4, podman on arnold) gfx90a, gfx942, gfx1100: module and the three
  test_cu_* binaries 0 warnings, no register spills (make; the CMake build at -O3 since the review); nvcc 13.5 sm_75 + sm_89: 0 warnings, PTX
  identical to the base. No AMD GPU: nothing has run under HIP.

### 2026-11-24 — CUDA decode GEMV on int8 tensor cores, FA2 prompt attention (wip/w4-cuda, ROADMAP 5.5)

- What: `gemv_q8_mma_kernel` (mma.sync m16n8k32 s8, 16 weight rows x 8 or 16 input rows per
  block) for Q8_0 chunks of 9-16 rows, the float sums in `gemv_q8_kernel`'s order so the bits
  match (`cu_gemv_q8_mma_rows`, `DAVROS_CU_Q8_MMA`); `attn_rows_kernel` rewritten in
  FlashAttention-2's shape (Q, S, P, O in mma.sync m16n8k16 fragments, ldmatrix.trans for V,
  18/34 KiB of shared memory); `tests/test_cu_ops.c`; `e2e_gpu_split.sh` caps
  CUDA steps at 7 rows (`--max-batched-tokens 7`). A V prefetch in the decode attention was tried and
  reverted (294 to 316 us per layer).
- Why: the L4 c16 gap to vLLM (brief w4-cuda): the dp4a GEMV was issue bound (59 us per
  dispatch), prompt attention 28% of prefill (640 us per layer).
- Verified (L4): test_cu_ops 111/111; test_cu_model 310/310 (three Q8_0 models), 174/174 (F16,
  Q4_K_M); GPU step A/B 6 rounds against 5c5a9012: prefill 512 -13.1% / -14.5%, 16-row decode
  -9.9% / -9.7%, 1-8 rows +0.3-0.9%; e2e_gpu_split cuda 10/10 in its
  `DAVROS_CU_GEMM_ROWS=17` form (the 7-row form not yet run on a GPU); bench_serve 3 rounds.

### 2026-11-24 — FreeBSD, riscv64 and illumos builds; RVV kernels (wip/w4-plat)

- What: Makefile per-OS block (`OS_DEFS`: `__BSD_VISIBLE` + `_XOPEN_SOURCE=700` on FreeBSD,
  `__EXTENSIONS__` on SunOS; `-lrt` / `-lrt -lsocket -lnsl`; `MARCH_NATIVE` = rv64gc on
  riscv64; `SAN` = UBSan trap mode on SunOS; FreeBSD `VK_HEADERS`/`VK_LOADER` = /usr/local).
  `tn_parse_double()` in chat_template.cpp (FreeBSD libc++ deletes float `from_chars`).
  `file_backed.c` ftruncate fallback on ZFS. Vulkan fence waiter on FreeBSD (`VK_FENCE_WAITER`).
  `src/math/matmul_rvv.c` (Q8_0, Q4_K, Q6_K bit-identical to scalar; F16), `tn_cpu_use_rvv()`
  and riscv_hwprobe detection in cpu_features.c, `TN_ARCH_RISCV`. `tests/lsan.supp` (riscv64
  LSan does not scan TSD). Test and e2e portability fixes.
- Why: ROADMAP Stage 4 items 2 and 4 (brief w4-plat).
- Verified: see docs/reports/platforms-2026-11-24.md (nuc, lixr, lixi, arnold).

### 2026-11-24 — Windows again: MSVC, the Arc, the NPU through OpenVINO (wip/w4-win)

- What: MSVC builds master again (MappedFile.fd, strtok_r without compat.h, nanosleep, the MSVC
  libxtc target defines XTC_TLS_BACKEND_NONE so tls_none.c links, MSVC conversion warnings);
  test_vk_prefill on xtc_clock_mono, test_vk_model part 11 skipped on Windows (no fence fds);
  seven tests' temp dirs through tn_test_tmp; test_q4k_x8_matmul's fp16 helper. NPU:
  `tools/ov_ir.c` (IR v11 writer), `tools/ov_probe.c` (Q4_0 matmul), `tools/ov_prefill.c`
  (a dense model's prefill as one static graph), CMake `-DDAVROS_OPENVINO_DIR`;
  `docs/design/npu-openvino.md`.
- Why: ROADMAP Stage 4 items 3 and 6, 5.7 (brief w4-win).
- Verified: wini MSVC davros 0 warnings, Paris; ctest 104/142 before the test fixes (+5
  after); `--quantize` Q4_K_M/Q8_0/TR3 bytes equal arnold clang's; Arc 140V test_vk_ops
  148/148, test_vk_model 1.7B Q8_0 476/476 and Q4_K_M 270/270; NPU SmolLM2-135M Q8_0 whole
  model last-row argmax ' Paris' as the CPU (logits cosine 0.999995).

### 2026-11-24 — encoder request bounds and tiled attention (wip/w4-enc review F2)

- What: `encoder.c` attention in 16-query x 64-key tiles with an online softmax, K transposed
  once per layer, inline exp; `EncRun` (pool + abort poll) replaces the `ThreadPool *` of
  `encoder_embed/rank/decide`, polled between layers and per attention block.
  `engine_job_limit_run` / `engine_job_should_stop` (engine.h): a deadline of half
  `--step-timeout` for exclusive work. `--encoder-max-tokens` (args, `--help`,
  `davros_config.c`, `/v1/config` `encoder_max_tokens`, server_config) checked in
  `api_systemone_parse` / `api_rerank_parse`; a stopped run answers 503.
- Why: review /scratch/davros/reviews/w4-enc.md F2 (one request hit the 300 s watchdog).
- Verified: e2e_encoders 9/9 on arnold (budget 400 at once, 503 at 3 s with `--step-timeout 6`,
  hang-up frees the engine within 2 s, server up); planted bugs fail it.

### 2026-11-24 — ModernBERT, /v1/systemone, /v1/rerank (wip/w4-enc, ROADMAP 5.13, 3.21, 3.22)

- What: `src/transformer/encoder.c` split into `encoder_hidden()` plus `encoder_embed()`,
  `encoder_rank()` and `encoder_decide()`; ModernBERT layers (pre-norm, fused QKV, NEOX RoPE,
  symmetric windows on every layer but each `sliding_window_pattern`-th, their own RoPE base,
  fused GLU up projection, output_norm), the laya decision head (`EncDecisionHead`: pre-norm
  blocks with biases and ReLU, the question type's token_types row, the scorer read only at the
  marker rows) and the classifier head (`EncRankHead`). `gguf_loader.c`: `enc_modern_layers`,
  `enc_decision_load` (decision.type laya, block_count, max_head_tokens, temperatures, mask/sep,
  the whole systemone template), `enc_rank_load`, `enc_bert_layers` (the old bert loop),
  `enc_qkv_load` shared. New `src/api/systemone.c` and `src/api/rerank.c`; `exclusive_wait()` in
  http_server.c shared by embeddings, systemone and rerank; `architecture` in /v1/models;
  `Config.add_sep_token`.
- Why: the owner runs laya's typed-decisions model and a fine-tune of it; rerankers were the
  other missing encoder route.
- Verified: against llama.cpp 7d7f028 with `-fa off` on F32 GGUFs (tests/assets/encoder_ref):
  modernbert-embed-base embeddings 6e-7, gte-reranker-modernbert-base scores 2e-6, laya
  typed-decisions probabilities 2e-6 (log-prob 2e-5) over 12 requests including the truncation
  paths and 7 error messages; test_gguf_loader_checks 163/163 (fixtures for the window, the
  rank head and the decision head, three planted bugs caught); tests/e2e_encoders.sh 5/5.

### 2026-11-24 — disk KV store hardening (wip/w4-kvfs)

- What: `kv_disk.c` `open_regular()` (lstat + `O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC` + fstat; Windows
  attributes), shape/vocab/`payload_off` checks and `KV_DISK_MAX_DIM` 4096 caps
  (`KvDiskModel.vocab`), `.tmp-*` older than an hour removed and younger counted
  (`tmp_bytes`), rescan + evict after each rename (injection point `davros.kv_disk.put`);
  `davros_file_replace` fsyncs the directory (`davros.file.dir_synced`); `kv_pool_each_chain` and
  `batch_core_each_cached` so a paged core's drain writes every cached sequence.
- Why: review /scratch/davros/reviews/w2-io.md F5, F6, F7, F8, F10, F12.
- Verified: test_kv_disk 112/112, test_kv_pool 69/69, test_config_writer 22/22,
  e2e_kv_disk 22/22 (arnold, clang).

### 2026-11-23 — trellis codes on Vulkan and CUDA, faster CPU decode (wip/w3-trgpu, ROADMAP 5.12)

- Vulkan (`gpu/vk_model.c`, `shaders/trellis_{rht,mv,dq}.comp`): DV_TRELLIS matrices uploaded
  as stored (one buffer: signs, Paley B^T, per group codes/scales/map/table). A phase's input
  is rotated once per sign set into its own xr region (q/k/v share one when the signs match);
  up to 16 rows trellis_mv (table in shared memory, 2 weight rows per x load, <= 256
  workgroups looping over row blocks), more rows dequantize to F16 into one scratch matrix and
  take matmul_cm. `same_kernel_rows` covers WT_TR through mm_kernel. Refusal removed.
- CUDA (`cuda/cu_kernels.cu` cu_tr_rht/cu_tr_gemv/cu_tr_dequant_f16, `cu_model.c`): the same
  layout; GEMV below gemm_rows (table via __ldg, 2 rows a warp), cuBLAS on F16 copies above.
- `quant/rht.h`: tr_rht_factor and tr_paley_t are inline so the modules build the same B.
- CPU (`math/matmul_trellis.c`): one unaligned 64-bit load per 8-column chunk (bounded read for
  the first 1-4 chunks), states by one 32-bit variable shift, two rows a pass on the one-token
  AVX2 path. Same bits as before.
- Tried and not kept: F16 table on AVX2 (25-50% slower), 4 rows a pass, mixed gather + scalar
  loads, table from global memory on Vulkan, staged table on CUDA, NC 16 in trellis_mv.

### 2026-11-24 — --fit review fixes (wip/w3-fit)

- What: `fit_files_id` (every `--fit-sens` file in the key); one device route for `--fit
  <size>` and `auto` (`FIT_GPU_ALL`, `fit_items_split`, `fit_items_check`; no trellis when a GPU
  is in the run); auto budget steps (`fit_budget_step`, `FIT_AUTO_STEPS` 16) with a neighbour
  lookup; `fit_file_check` and rebuild; readable cache names with `davros.fit.key`;
  `--fit-cache-mb` LRU eviction; imatrix via temp + rename, versioned name; no F16 in RAM/VRAM
  plans; units in any case; `DAVROS_TEST_FREE_RAM` for the e2e. FIT_QUANT_VERSION 5.
- Why: review /scratch/davros/reviews/w3-fit.md F1-F4 and its low items.
- Verified: test_fit 77/77, e2e_fit 21/21 (+2 with `FIT_DEVICE=vulkan:1` on arnold's 1050 Ti).

### 2026-11-23 — The fit mode, --fit (wip/w3-fit, ROADMAP 5.12 step 2)

- What: `src/quant/fit_plan.c` (LookAtMyQuant's knapsack), `fit.c` (items, prices per target
  and device, floors, cache key, the file via requant's new `pick`/`meta` hooks, --fit-show),
  `fit_proxy.c` (importance-weighted relative error x priors from `fit_priors.inc`, fitted by
  `tools/fit_priors.py`), `fit_sens.c` (LookAtMyQuant JSON), `fit_calib.c` (built-in
  calibration text), `src/cli/fit_cmd.c` (the mode: budget, cache, imatrix, plan, write),
  `device_fit_budget` in `device_setup.c`, `features.fit` in /v1/config.
- Why: the owner made load-time fit-to-host quantization required (docs/design/fit-quantization.md).
- Verified: test_fit_plan (same choice as LookAtMyQuant's knapsack() on its SmolLM2-360M data),
  test_fit, e2e_fit 14/14; measurements in docs/reports/fit-2026-11-23.md.

### 2026-11-23 — --quantize reads SrcModel (wip/w3-fit)

- What: `quant/requant.c` opens its source with `src_model_open` (core/src_tensor.h), so a
  Hugging Face directory quantizes; `quant/qsrc.[ch]` removed. Tensors are converted in slabs of
  at most 16M F32 elements (whole experts for a 3-D tensor) through `gw_tensor_part`. The GGUF
  writer takes a `general.alignment` key as its layout. `imat_load` refuses negative sums of
  squares, negative `.dat` ncall and non-finite or negative GGUF counts (w3-quant review F2, F4,
  F6).
- Why: the fit mode quantizes HF sources at load in bounded memory.
- Verified: HF directory -> Q4_K_M tensors equal llama-quantize's from the BF16 GGUF (SmolLM2-360M,
  tiny Qwen3-MoE, tiny GPT-OSS); GGUF sources still byte-identical (Q3_K_M/Q6_K/Q8_0/Q4_K_M/Q2_K);
  slab size 3000 elements still byte-identical (SmolLM2-135M, tiny Qwen3-MoE).

### 2026-11-23 — LookAtMyQuant trellis codes on the CPU (wip/w3-trellis, ROADMAP 5.12 step 3)

- `quant/trellis.{h,c}`: the four fitted tables (`trellis_tables.inc`, from the .pt files by
  `tools/trellis_tables.py`, float32 bit patterns), pack_trellis's row layout, and the
  `GGUF_TYPE_DV_TRELLIS` (1000) record: header, sign bits, up to 8 row groups (k, rows, optional
  row map, codes, F32 scales, built-in or own table). One self-describing type, not DV_TR1..4:
  LookAtMyQuant's files mix k and tables inside one matrix.
- `quant/rht.{h,c}`: hadamard_factors' n = 2^a p (Sylvester x Paley), plans cached per width.
- `quant/trellis_enc.c` (per-row Viterbi, float32 in torch's order) and `quant/trellis_ldlq.c`
  (block LDLQ, width 16 look 8, lazy 128, 1% damping): both give LookAtMyQuant's exact states.
- `math/matmul_trellis.c`: GEMV (8-column chunks from one 64-bit window, AVX2 gather, NEON lane
  loads), batched rows decode once; `WEIGHT_TYPE_TRELLIS` (16) in the loader and the dense
  dispatch. GPU modules refuse it (not in their map_type).
- `--quantize --type TR1..TR4`, `--calib`, `--calib-chunks` (quant/requant.c,
  quant/trellis_hessian.c measures H through tn_imatrix_hook, a layer range at a time).
- `quant/lamq_artifact.c`: opgraph-packed-1 grouped trellis matrices into TrMatrix
  (tests/assets/lamq_tiny, written by LookAtMyQuant's own code). No converter to GGUF yet.

### 2026-11-23 — HF directories: review fixes (wip/w3-src)

- `src_model_id()`: the disk KV weights id from the SrcModel (GGUF: `kv_disk_file_id` of the
  file; directory: every shard plus config.json, tokenizer.json, tokenizer_config.json,
  tokenizer.model, chat_template.jinja, added_tokens.json). main.c's id read a zeroed
  MappedFile after the rebase (every model the same id).
- `hf_tokenizer.c` `pre_name()`: the whole pre_tokenizer + normalizer as a signature
  (`pre_sig`/`norm_sig`), matched exactly against `k_pipelines`; anything else refused.
- `src_hf_shards()`: the shard list for the loader and `src_path_bytes()` (no directory glob).
- `served_model.c`: charge `lm.src_bytes`, estimate `src_path_bytes()`; `--models-dir` resolves
  `<name>.gguf` else `<name>/` with a config.json; reg_name drops trailing slashes.
- `src_regular_file()` before every open (FIFO); `HF_MAX_VOCAB` and embedding-row check;
  rope_scaling factor checks. `xtc_fs_stat` replaces stat/S_ISDIR (Windows).
- Tests: test_safetensors 98 (model id, pipeline refusals, consolidated shard, FIFOs, vocab,
  rope); e2e_models HF leg (`E2E_MODELS_HF`, `E2E_MODELS_HF_GGUF`).

### 2026-11-22 — Hugging Face safetensors directories as model sources (wip/w3-src, ROADMAP 5.10)

- `include/core/src_tensor.h`: `SrcModel` (a .gguf or an HF directory) presented as the GGUF
  convert_hf_to_gguf.py would write: a GGUF-shaped `GGUFHeader` (`src_model_header`), tensors as
  `SrcTensor {name, dtype, n_dims, dims[4], data, size_bytes}` (`src_model_tensor`). The loader
  (`load_gguf_model`) and the fit-mode quantizer read models through it. `LoadedModel` /
  `DraftModel` hold `SrcModel *src` instead of a `MappedFile`.
- `core/safetensors.c`: header parser (trust boundary: 100 MB cap, overflow-checked shapes and
  ranges, F32/F16/BF16, U8 for MXFP4, I64 skipped). `core/src_model.c`: plumbing, GGUF backend.
  `core/hf_config.c`: config.json -> `<arch>.*` keys per converter class, HF -> GGUF names,
  norms/1-D as F32, llama q/k permute, rope_freqs (llama3), expert stacking (qwen3_moe,
  mixtral), Gemma norm +1 and vocab trim, Phi-3 LongRoPE tables, GPT-OSS MXFP4 repack and
  gate/up de-interleave, BERT/nomic names and pooling. `tokenizer/hf_tokenizer.c`:
  tokenizer.ggml.* from tokenizer.json (BPE, WordPiece) or tokenizer.model (SentencePiece
  protobuf); the BPE pre-tokenizer is named from the split regex, not llama.cpp's id hash.
- Data that is copied: permuted q/k, stacked experts, MXFP4 blocks, F32 norms, misaligned
  matrices; everything else points into the mapped shards (so BF16 runs with the GGUF path's
  BF16 handling, unchanged).
- Check: `tools/src_compare.c` (`make src-compare`) compares headers key by key and tensor by
  tensor, tokenizer ids on 8 texts, and greedy logits; `tests/e2e_safetensors.sh`.

### 2026-11-23 — --engines priority check: the real bound (wip/fix-engprio)

- What: `engine_for_job()` logs a `[route]` debug line per pick (`--log-level debug`);
  `tests/e2e_parallel.sh`'s `--engines 2` priority check asserts place <= 2 (before the two
  queued on the urgent job's engine) instead of <= 1, and its queued jobs ask for 24 tokens.
- Why: routing logs under load showed every pick a correct tie on current counts; place 2
  comes from the other engine freeing its slots first, which the router cannot predict.
- Verified: see the commit.

### 2026-11-22 — Quantizers, --quantize and --imatrix-collect (wip/w3-quant, ROADMAP 5.12 step 1)

- What: `src/quant/kquant.c` (llama.cpp's Q4_0..Q8_0 and Q2_K..Q6_K quantizers, ported
  text-for-text, built with `-ffp-contract=off`), `quant_mix.c` (llama-quant.cpp's type mixes),
  `gguf_write.c` (gguf.cpp's layout), `imatrix.c` (GGUF and .dat imatrix files),
  `requant.c` (llama_model_quantize_impl's order), `imatrix_collect.c` (a hook in
  `tn_dense_matmul_dispatch_batch`, NULL outside the mode), `qsrc.c` (the source reader, the
  calls of core/src_tensor.h on wip/w3-src; to be replaced by it), `src/cli/quantize_cmd.c`.
- Why: the fit mode (docs/design/fit-quantization.md) needs to write every K-quant with
  importance weights; bit-identity with llama-quantize makes the quantizers checkable.
- Verified: whole output files byte-identical to llama-quantize for 15 types x mix/pure on
  SmolLM2-135M, 3 on SmolLM2-1.7B, 6 each on Llama-3.2-1B and Qwen3-0.6B, with and without
  imatrices (llama-imatrix's GGUF and .dat, and davros's own); test_kquant (golden SHA-256s
  from llama.cpp), test_imatrix, tests/e2e_quantize.sh.

### 2026-11-22 — Disk KV checkpoints: review fixes (wip/w2-io)

- `kv_store_setup` turns the store off with device parts (`ctx->n_parts`), with a notice.
- Keys: `kv_disk_file_id()` (size, GGUF header/metadata/tensor infos, 64 sampled 4 KiB pages)
  replaces the basename; `kv_disk_model()` hashes it with the shape and every RoPE field that
  rotates K (theta, scaling, YaRN, layout, partial rotary, freq factors, LongRoPE choice).
  Per checkpoint `kv_key` (header field) = `kvstore_key(KvKey)` of the adapter hash and salt;
  steered KV has none (not written or loaded). Every put passes its rows' key (prefix record,
  snapshot on spill, slot at shutdown, REPL session); served-model jobs skip the store.
- The rendered-text match is gone (kvstore_text, kv_disk_match_text, stored text,
  `text_hits`); KV_DISK_ABI 3 (header 96 bytes: model_key, kv_key, shape, tokens, chunks).
- `KvStore.inflight` / `KVSTORE_INFLIGHT_CAP` (1 GiB): puts beyond it are put_drops.
- `--repl-single-turn` (config `repl-single-turn`): one prompt per REPL line.
- Tests: test_kv_disk 67, e2e_kv_disk 20 (salt, same-name model, "\n\n" turn 2, --device
  leg), e2e_repl_session 15.

### 2026-11-22 — Served models: round-2 review fixes (wip/w2-mm)

- Unload no longer waits: `ModelLoaderOps.unload` may return MODEL_UNLOAD_DEFERRED; the
  served-model unload sends the engine its stop and parks the model on
  `ApiContext.models_retired`; the engine's clean DOWN (root `on_child_down`) wakes the
  keeper, whose sweep frees it (`served_models_collect`) and calls `model_registry_unloaded`.
  Bytes stay counted (`used_bytes`, `pending_bytes`) until then; a load waiting for room
  waits up to 10 s off the loop, calling `ops.collect`.
- On-demand loads (`chat_job_model`) run on the blocking pool. The keeper is a TRANSIENT app
  child ("models-keeper"); `ApiContext.models_gate` covers every model load/unload/sweep on
  the pool and is drained in `server_teardown` before any model is freed.
- Routing: a file in --models-dir that fails to load answers its 409/422; with served models
  an unknown name is a 404 (`features.models.unknown_model`); token ids are checked against
  the resolved model (`request_ids_check`).
- `/load` models_running / models_waiting; dialects copy the chat route's extensions.
- Tests: e2e_models 20 (budget-for-one eviction, SIGTERM during swaps xN, failed loads,
  ids, /load), test_model_registry deferred unload, e2e_dialects extension 400s.

### 2026-11-22 — Several models in one server (wip/w2-mm, ROADMAP 2.13 / 3.14)

- `api/served_model.{h,c}`: model_registry's loader. A model = LoadedModel + its tokenizer +
  one CPU batch core (--parallel slots, KV for one context each, at most 8192) + pool +
  device thread + EngineShared; the engine is a dynamic TRANSIENT xtc_sup_add_child under
  "model.<file>.<seq>", started by the first request that needs it. Unload (after the RCU
  grace period): XTC_APP_SHUTDOWN_MSG to the engine, wait for its name to go, join, free.
- Requests: `chat_job_model` resolves "model" before anything reads the model; ChatJob holds
  `mref` and a `ModelView` used for templates, tool formats, control-token neutralising,
  logprob token text and the reply's "model"; the job goes to the model's own engine.
- Flags `--serve-model` (pinned), `--models-dir`, `--keep-alive` (models-keeper proc, sweep on
  the blocking pool), `--models-memory-mb`; `POST /v1/models/load|unload`; `/v1/models`
  state/active/bytes; `/v1/config` features.models.
- Not a repeatable `--model`: the config file's `model` is merged before argv, so the CLI's
  would add a model instead of replacing it.
- Scope: CPU, batched only; no LoRA/steering/drafts/best_of/mcts/images on served models.
- Tests: tests/e2e_models.sh (13), test_args served-model flags.

### 2026-11-22 — wip/w2-mm on master: one KV cache key, routing on every route

- `kv_cache/kv_key.h` KvKey {lora, salt, steer}; `gen_params_kv_key()`. PrefixCache.key,
  PromptStoreEntry.key and the kv_pool block key (hash, register, lookup) replace the
  separate salt/lora_id fields and the XOR mixes; cache_salt no longer carries steering.
- api_dialect copy_extensions carries `model` and `lora` (Messages, Responses).
- Draft rows (wip/w2-spec) use the slot's RunState, so they run under the job's adapter and
  steering; e2e_lora covers `--spec ngram` and `--draft-model` with mixed adapters.

### 2026-11-21 — Multi-LoRA review fixes (wip/w2-mm)

- `lora_registry_refuse`: a server whose forward passes apply no adapter (device parts,
  nemotron_h_moe) refuses every load, startup and `POST /v1/lora/load` alike (409).
- `--lora-max N` (default 32) caps loaded adapters; `--lora` adapters are pinned
  (`LORA_REG_PINNED`, unload 409). `lora_registry_load` takes `LORA_REG_*` flags.
- `LoRAWeights.id` = first 8 bytes of the file's SHA-256 (`.sha256` kept, `GET /v1/lora`
  reports it): stable across restarts and load order, so persisted KV can key on it.
- `model_registry_reclaim` serialised on `rmu` (xtc_rcu_synchronize loses epoch advances
  under concurrent callers: libxtc report 22, measured ~1.6% lost at 4 threads);
  `table_evict` claims the table's reference with a CAS so a racing acquire cannot cause a
  second eviction.
- `"model"` equal to the served model's id runs the base model; adapters are freed on the
  blocking pool when the last reference drops on a libxtc proc.

### 2026-11-21 — Multi-LoRA per request (wip/w2-mm, ROADMAP 3.8)

- `engine/lora_registry`: named, refcounted adapters (`--lora name=path`, `POST /v1/lora/load`
  from `--lora-dir`, `/v1/lora/unload`, `GET /v1/lora`). A request resolves its adapter in
  `chat_job_build` (`api_lora_resolve`: `lora` field, then `model` "<x>:<name>" or "<name>",
  then the default) and holds the reference until `chat_job_free`; `GenerationParams.lora`
  carries it to the batch core (`start_job` sets the slot's `RunState.active_lora`) and to
  exclusive jobs.
- Batched forward passes: `SpecBatchScratch.row_lora[k]` from each row's RunState;
  `lora_apply_rows` (math/lora_matmul.c) groups rows by adapter, one A and one B pass per
  adapter, each B row read once for the group. Same per-row dot products as `lora_apply`.
- KV reuse keyed by adapter: the block hash `extra` is the job's adapter id (was slot 0's),
  `PrefixCache.lora_id` and `PromptStoreEntry.lora_id` record the adapter KV was computed
  with; `gen_session_start` resets a record from another adapter, `pick_slot` counts no match.
- Tests: test_forward_batch mixed-adapter multi step, test_lora_registry, tests/e2e_lora.sh
  (10 checks on SmolLM2-135M with seeded random adapters).
- `engine/model_registry` (not wired yet, waits for wip/w2-pool's engine routing): named models
  through loader callbacks, lock-free lookups on an RCU-published immutable table, refcounted
  entries retired with `xtc_rcu_retire`, a memory budget with LRU eviction of idle unpinned
  models, swap (`MODEL_REG_REPLACE`) and keep-alive expiry. xtc_rcu on floki: read-side 2.8 ns
  on an OS thread; synchronize under 1 us without long readers, the length of a reader's step
  with one (it spins). test_model_registry 43/43, including 4 reader threads during 300 swaps.


### 2026-11-21 — `--engines N`: engines side by side, routed by prefix hash (wip/w2-pool)

- `src/api/http_server.c`: `ApiEngine` (EngineShared + run state, prefix cache, prompt store,
  SIMD pool, device thread cpu<k>) for engines 1..N-1, each a TRANSIENT child named
  `engine<k>`. `engine_for_job()` picks the engine per job (batched: `engine_by_prefix`, the
  first user message's hash; exclusive: engine 0); the request keeps it in `ChatOut.esh` for
  cancels and restart waits. /ready, cancel-by-id, cache clear and memory pressure visit
  every engine; restarts sum. CPU models served batched only.
- `src/engine/engine.c`: `g_core_submit` moved into `Engine` (one cpu0 per engine);
  `EngineShared.reg_name` names the engine (`engine_name()`), the fence waiter
  `<name>.gpu-fence`.
- `tests/dst/engine.c`: two engines in half the seeds. `tests/dst/fake_core.c`: only the fake
  core that scheduled an fd's readiness withdraws it (fd numbers reuse across engines).
- Measured on single-socket hosts: no throughput gain (floki c16 60-76 vs 66-117 tok/s,
  SmolLM2-135M); its case is a NUMA host, not measured here.

### 2026-11-22 — w2-pool review fixes (wip/w2-pool)

- `src/threading/thread_pool.c`: poll budget 300 us (`TP_SPIN_US`); a thread whose clock
  jumps by more than 200 us between two polls marks the pool contended (`contended_until`)
  and every poll is 50 us for 1 s. Quiet decode level with master; busy core 93% of quiet.
- `src/math/ternary_matmul_packed_{avx_vnni,dotprod}.c`: `_quant` + `_preq` halves,
  published as `tn_ternary_packed_quant` / `tn_ternary_packed_preq`;
  `parallel_ternary_matmul_packed` quantizes once per dispatch (BitNet).
- `src/api/http_server.c`: `engines_plan()` (thread split, `engine0_tp`, KV budget / N,
  refusal); `engine_for_job()` returns an index and charges `engine_load`, hashed engine
  while it has room, else least loaded; `engine_unroute()` in `request_release`;
  `/metrics` sums plus `davros_engine_*{engine="k"}`; `/v1/prompt_cache/clear` asks every
  engine. `/v1/config`: `engine_threads`, `kv_budget_tokens_total`.
- `src/cli/main.c`: no thread split; a failed server start exits 1.

### 2026-11-21 — SIMD pool: chunk claims, join gate, spin then park (wip/w2-pool)

- `src/threading/thread_pool.c`: every dispatch is about 8 chunks per thread claimed from
  one counter (`threadpool_dispatch` is the chunked form with the default size). A gate word
  (epoch, closed bit, joined count) lets the dispatcher wait only for workers that joined;
  a late worker skips a closed dispatch. Workers poll 50 us then park on their own
  `xtc_notify`; the dispatcher parks on `done`. `DAVROS_POOL_CHUNKS`, `DAVROS_POOL_SPIN_US`
  for A/B. ROADMAP 3.11 met: busy-core test keeps 81% (arnold 1.7B) to 100% (135M) of quiet,
  90% on floki Qwen2.5-1.5B; quiet speed within noise at 1/4/8 threads.
- `xtc_barrier` not used: mutex + condvar per arrival, no spin; a barrier is the problem.

### 2026-11-21 — Draft rows keep every row's GPU kernels (wip/w2-spec review fixes)

- `gpu/vk_model.c`: `plan_attn_rows` ends a run after a row that wants logits (prompt chunks
  keep attn_rows, decode and draft rows take attn); `mm_kernel` names the matmul kernel per
  weight type and row count, and `vk_model_same_kernel_rows` reports how far a step may grow
  without changing any; the automatic GQA split uses fixed `attn_chunk` positions per model
  (`DAVROS_VK_ATTN_SPLIT=k` keeps the count-based split); the split-K step is cacheable now.
- `backend.h`: `DvBackendOps.same_kernel_rows` (ABI 6 -> 7); every part gets the step's want
  mask. `engine/batch_core.c`: `spec_row_limit` replaces the fixed 16-row device cap; no drafts
  on a device step with a prompt chunk; CPU logits sized once at create (R8); the policy
  buckets and credits drafting requests only (R9). `api/http_server.c`: `--spec-tokens` above
  8 clamps with a notice (R7).
- Cost of full invariance instead (RTX, Q4_K_M): f32 matvec at all decode rows -57% at c16;
  coopmat at all rows -56% at c1. Not taken.
- Verified: test_vk_model part 12; e2e_gpu_spec on RTX and llvmpipe (Q8_0, Q4_K_M, F16,
  Q5_K_M); RTX identity probe 0/96 at c1 for Q8_0 off/ngram/auto and Q4_K_M off/ngram.

### 2026-11-21 — Speculative decoding in the batch core (wip/w2-spec, ROADMAP 3.7)

- `engine/batch_core.c`: a decoding job may add draft rows after its decode row in a step
  (positions pos+1..pos+d, every row wants logits). When the step is consumed a draft row
  counts only while its token is the one the session just sampled at that position; the first
  that is not ends the job's rows, and its KV past the session's position is written over
  later. So the session's own sampler runs on every row: same text, greedy or sampled, with no
  draft probabilities needed (accept_reject.c's rule would keep the distribution, not the
  tokens). Paged: drafts take only free blocks while one stays free per running job (never
  preempt), and blocks past the next row go back after the step (`spec_trim`). Drafts never
  pass max_tokens or the slot's (or draft model's) KV positions; Mamba gets none.
- Proposers: `engine/spec_ngram.c` (longest of the last 4..2 tokens seen earlier; what
  followed) and a draft model (`BatchCoreOptions.draft_*`): per-slot draft RunState + prefix
  record, catch-up and proposal passes batched over the drafting slots before plan, argmax.
  The draft model needs the SIMD pool to itself: CPU core only (no device parts).
- `engine/spec_policy.c`: draft depth per step from measured tokens/s per (request-count
  bucket, depth), untried depths first, a neighbour every 32nd step. A fixed row cap and a
  fitted step-time line both mispredicted on floki's CPU. On device parts drafts stop at 16
  rows a step (the Vulkan same-bits guarantee).
- Flags: `--spec auto|ngram|off` (auto: ngram with device parts), `--spec-tokens` (= the
  CLI's `--spec-length`, 1..64), `--draft-model` with `--server`; request `"speculative"`;
  `/v1/config` features.parallel spec/spec_tokens/draft_model; `/metrics`
  davros_spec_{proposed,accepted}_total. `tools/bench_serve.py --prompt-set code --extra-body`.
- Measured (floki, benchlock): docs in the CHANGELOG entry; raw in
  `/scratch/davros/w2-spec-bench/` on floki.

### 2026-11-21 — Responses by id, Anthropic thinking budget, exact tool-call replay (wip/w2-serve, ROADMAP 3.12)

- resp_store keeps the response object beside the conversation (`dialect_out_response_json`,
  the non-streamed body's shape); `GET /v1/responses/{id}` reads it under the owner rule.
- `map_thinking` (api_dialect.c): Anthropic thinking -> `reasoning_budget_tokens` in the chat
  body; a request's own `reasoning_budget_tokens` comes later in that body and wins.
- api/tool_replay.{h,c}: a ring (1024 turns, 16 MB) of {owner, sampled text, content shown,
  calls}. ChatChoice collects the 'T' pieces (raw) and the content the ToolStream released;
  chat_out_choice_done puts a turn with calls. chat_job_tools swaps each assistant message
  whose calls (id, name, compact arguments) and content match a turn of the same owner for
  {"role": "assistant", "content": raw} before the template renders. ds4 keeps an id map per
  call; matching the whole turn instead keeps the substitution exact (the sampled text holds
  the turn's other text too) and needs no new id format.
- tests/test_tool_replay.c (10), tests/e2e_replay.sh (10, Qwen2.5-1.5B on floki); planted:
  replay off, the 2-call check fails (365 instead of 406 cached).

### 2026-11-21 — Activation steering (wip/w2-serve, ROADMAP 3.16)

- transformer/steering.{h,c}: llama.cpp control-vector GGUFs (`direction.N` F32 1-D, N 1..n_layers,
  applied after 0-based layer N as llama.cpp's build_cvec), a SteerSet (each file unscaled plus
  the scaled sum = the default), SteerUse {vector, scale, add|project, layer range}.
  `y -= scale * d * dot(d, y) / dot(d, d)` for project (ds4's form, normalised so any d works).
- forward.c: `steer_apply` after each layer in transformer_forward, _forward_batch and
  _forward_multi_rows (per row, from that row's RunState.steer). A null or scale-0 use returns
  before touching the row. RunState.steer is set by gen_session_start/_rebind from
  GenerationParams.steer and cleared by gen_session_end.
- Server: request `"steering"` resolves against ServerConfig.steer by name
  (chat_job_steering); `steer_use_key` is XORed into cache_salt, so steered KV never serves an
  unsteered prompt (prefix record, snapshots, block cache all key on the salt).
- Refused where the CPU forward pass does not run every layer: --device, --remote-layers, MLA,
  linear attention (Qwen3.5), Q2_0 Qwen3.5, Nemotron-H.
- Decode A/B on floki (SmolLM2-1.7B Q8_0, 8 pinned threads, 6 rounds): 25.84 sd 0.64 master vs
  25.91 sd 1.24 tok/s with the hooks and no vector.
- tests/test_steering.c (32), tests/e2e_steering.sh (11); planted: the batched per-row apply
  removed, the --parallel and CLI checks fail.

### 2026-11-21 — Server operations: timings, /load, priority, cache_salt, davros batch (wip/w2-serve, ROADMAP 3.17)

- `timings` (RespTimings in sse_stream.h): from the request proc's ENGINE_STARTED and first/last
  piece times; prompt_n excludes cached tokens.
- `GET /load` (http_server.c handle_load): EngineShared in_use/waiting/kv_committed and the
  parallel KV budget; 503 when waiting > max_waiting or the queue is full. Open like /ready.
- `priority`: EngineJob.priority; engine.c queue_push inserts after every job of the same or a
  lower value (tail check first, so all-0 traffic is the old FIFO). The DST's I4 is now "by
  priority, FIFO within one" using EngineJob.admit_seq (new, same counter as grant_seq); half the
  seeds draw priorities 0-2 (a hash of the seed, so the APP draws stay put). Planted bug 11
  (priority ignored) is caught; 300 seeds pass.
- `cache_salt`: SHA-256 of the string, first 8 bytes (GenerationParams.cache_salt). The live
  PrefixCache records the salt that wrote it (gen_session_start resets it on a change), prompt
  snapshots match only their own salt, and the block cache mixes the salt into its exact-compared
  extra key (cache_extra) so blocks never cross salts; pick_slot only counts a slot's prefix
  under the same salt.
- `davros batch` (cli/batch_cmd.c): main sets up the server as for --server, then
  api_server_start on port 0 (the kernel's free port, read back with getsockname) and
  --parallel client threads POST the lines over loopback; outputs in input order. Reusing the
  HTTP path keeps every endpoint's validation and shape identical to the server's.
- tests/e2e_ops.sh (9 checks); planted: priority forced to 0, the salt checks removed: the
  priority and both cache_salt checks fail.

### 2026-11-21 — HTTPS with libxtc xtc_tls (wip/w2-serve, ROADMAP 3.19)

- Makefile: libxtc configured `--with-tls=openssl` when `pkg-config openssl` finds it (`TLS=auto`;
  `TLS=0` off, `TLS=1` required); the libdir goes in the rpath (Nix). `make dist` keeps
  `--with-tls=none` (`DIST_TLS=0`) so the release binary needs no libssl.
- conn_io: a table of `xtc_tls_t` by fd. `conn_read_some`/`conn_write_all` go through the session
  when one is attached, so the SSE writers and static assets (blocking pool) need no change;
  `conn_tls_accept` runs the handshake on the request proc with the `--client-timeout` deadline,
  parking with `xtc_proc_wait_fd` on the direction `xtc_tls_wants_write` names.
- http_server: the context is made in server_setup (bad pair: start fails), each request proc
  handshakes before reading; the session is freed before the fd closes, on the normal path and
  through `xtc_proc_recovery_track` after a fault or kill. Keep-alive stays off (Connection: close),
  so each request pays a handshake.
- tests/e2e_tls.sh (11 checks). main.c: a failed start exits 1.

### 2026-11-21 — Valid UTF-8 in every streamed chunk (wip/w2-utf8)

- `TnUtf8Hold` / `tn_utf8_hold_emit` (tokenizer/unicode.c): incremental detokenization that
  holds an incomplete trailing character back. `gen_session_consume` feeds each token's piece
  through it before the stop matcher (`session_text`), `gen_session_end` flushes it; the
  CLI's `--draft-model` loop (spec_decode.c) does the same. One place for every route.
- `jb_str` writes U+FFFD for malformed UTF-8; logprobs token text shares `tn_utf8_sanitize`.
- `davros_tokens_generated_total` counts the sessions' tokens, not text pieces (a held token
  sends none).
- Test: test_unicode (every split point, byte tokens, invalid bytes, partial tail, jb_str),
  `tests/e2e_utf8.sh` (strict decoding of chat/completions/messages/responses streams,
  max_tokens 1..24, logprobs bytes, a CJK stop string) on SmolLM2-1.7B and Qwen2.5-1.5B.

### 2026-11-22 — CUDA module review fixes (wip/w2-cuda)

- Rebased on master 0f7c8ed1 (ABI 7). `cu_model_same_kernel_rows`: the GEMVs hold until the
  first weight's cuBLAS switch (`gemm_from`: 8 rows, Q8_0 on 8-bit activations 17; no copy
  and no wtmp room: never), split attention to 16 rows; `plan_attn_rows` ends a run after a
  row that wants logits. test_cu_model part 9 at that row count (Q8_0 16, K-quants 7);
  `tests/e2e_gpu_spec.sh` E2E_DEVICE=cuda (8 draft tokens).
- `make_f16_copies`: budget free/2 - 512 MiB, `DAVROS_CU_F16_COPIES_MB`; a `[GPU]` line per
  part (weights, copies of all, KV and scratch); `cu_model_memory()`.
- `cu_attn_rows_setup(optin)` at `cu_dev_open` (`CuDev.attn_rows`), `DAVROS_CU_SMEM_LIMIT`
  for tests (part 10), `cu_model_run_blocks()`; the per-process `attr_set` static is gone.
- `f32_to_f16_kernel` clamps (part 11). `cu_kernels_check()` + compute >= 7.0 at open;
  `#error` below sm_70; `CUDA_ARCH_FLAGS`. e2e_engine_restart pipeline mode: E2E_DEVICE.
- SmolLM2-1.7B Q4_K_M prefill 512 on the RTX 3070 Ti: all copies 100.7 ms, capped 102.1,
  none 113.

### 2026-11-21 — CUDA backend module, davros-cuda.so (wip/w2-cuda, ROADMAP 5.5)

- `src/cuda/`: `cu_backend.c` (the module's `DvBackendOps`, ABI 6, no ABI change),
  `cu_model.c` (device, waiter thread, upload, step recording, CUDA graphs),
  `cu_kernels.cu` (nvcc). `make CUDA=1 [CUDA_HOME=..] [CUDA_ARCH=sm_89]`, CMake
  `-DDAVROS_CUDA=ON`; `--device cuda[:N]`; `--list-devices` lists CUDA after Vulkan.
- Weights: F16 and Q8_0 as stored (Q8_0 split into int8 quants then f16 scales), Q4_K and
  Q6_K as the Vulkan module keeps them, Q4_0/Q4_1/Q5_0/Q5_1/Q5_K/Q3_K/Q2_K converted to Q8_0
  (`backend/to_q8_0.h`, the header form of `vk_to_q8_0` with `DvHost.dequant` passed in). F16
  copies of every quantized weight for cuBLAS while device memory allows (else dequantized per
  GEMM into a scratch).
- Projections: Q8_0 on 8-bit activations (dp4a, Vulkan matvec_q8's shape, 8 warps per block,
  batch invariant) up to 16 rows, cuBLAS GemmEx (f16 in, f32 accumulate) from 17; other types
  a f32-activation GEMV below 8 rows, cuBLAS from 8.
- Attention over an F16 KV cache: decode rows one block per (row, KV head), split-K in fixed
  chunks per model (max_seq / 32, >= 128) for steps up to 16 rows; prompt runs (>= 4 rows of one
  slot at consecutive positions, the Vulkan plan) on a wmma flash kernel in 64-row blocks (head
  widths 64 and 128).
- Completion: a waiter thread per device in `cudaEventSynchronize` on the step's end event
  signals an eventfd, the fence the device worker waits on. Steps of up to 64 rows replay a
  CUDA graph per (rows, wanted rows, run blocks, rest rows).
- L4, 512 in / 128 out, c1/4/16, same run (30f3a1f0, 2 rounds): SmolLM2-1.7B Q8_0 CUDA
  103/300/540 vs Vulkan 101/286/530, Llama-3.2-1B Q8_0 146/459/932 vs 142/428/871. Against
  vLLM BF16 (b9954728, 1 round): SmolLM2 103/302/550 vs 67/228/591, Llama 147/459/947 vs
  95/343/1057. Both builds `-dirty`; what was uncommitted is not recorded.
  Report docs/reports/serve-l4-cuda-2026-11-21.md, data benchmark_results/serve_cuda_2026-11-21.
- tools/bench_serve.py: a `davros-cuda` server kind.

### 2026-11-21 — Files through libxtc, disk KV checkpoints, a multi-turn REPL (wip/w2-io)

- ROADMAP 2.12: `runtime/file_io.c` (whole-file read and atomic replace with xtc_fs + xtc_aio)
  serves `--static-dir` files from the request proc (no blocking-pool hop; `pool_static` gone)
  and the config saves, which now run on the "config" xtc_svr's own proc with kills masked per
  save; `g_save_lock` is gone (the restarted-server overlap it guarded cannot happen when the
  killed server finishes its save before it unwinds). The save fdatasyncs before the rename.
- ROADMAP 3.15: `kv_cache/kv_disk.c` (one file per checkpoint: header with KV_DISK_ABI 1,
  text, tokens, per-64-position hashes, F32 rows position-major; decaying hit counts, 6 h
  half-life; shared-directory safe via temp+rename and mtime rescans) and `kv_cache/kvstore.c`
  (the "kvstore" xtc_svr that owns it; static app child that waits for the engine's DOWN on a
  drain). Hooks: gen_session (load in start for contiguous states, checkpoint once the prompt's last row is computed), batch_core
  (`slot_load_disk` after the block-cache match on a paged slot), PromptStore eviction
  spill, `EngineShared.on_drained` for shutdown checkpoints. Flags `--kv-disk-dir`,
  `--kv-disk-mb`. Tests: test_kv_disk (51), tests/e2e_kv_disk.sh (16).
- REPL: multi-turn (chat template renders the history, a prefix cache keeps the KV across
  turns, `/clear`, oldest turns left out to fit the context with a notice), `/save` and
  `/load` on the same store. tests/e2e_repl_session.sh (13).

### 2026-11-20 — CPU kernels: ARM NEON for every hot quant, native K-quants (wip/w1-cpu)

- aarch64 (wixa, Cortex-X1C, dotprod): NEON row dots for Q4_K, Q6_K, Q8_0, Q5_0, Q5_1, Q4_0,
  Q4_1, Q5_K, Q3_K, Q2_K and F16, multi-token forms for Q4_K, Q6_K and the Q8_0 4x4 tile; the
  thread pool's CPU_RELAX is `isb` (was empty: workers slept between dispatches); the F16
  scales convert with fcvt. Every integer kernel keeps the scalar path's bits. Decode at 4
  threads against llama.cpp tg (same host): Qwen2.5-1.5B Q4_K_M 2.6 -> 24 (26.1), SmolLM2-1.7B
  Q8_0 13.3 -> 16.5 (14.75), SmolLM2-135M F16 22.8 -> 58.5 (87.9), Qwen2.5-0.5B Q4_0 19.3 ->
  62.5 (78.5). Prefill (501-token prompt) of the SmolLM2 1.7B Q8_0 file: 39 -> 82 tok/s
  (llama.cpp pp512 120).
- The Q4_K x8 repack happens only where `tn_q4k_x8_has_simd()` (run-time AVX2 check) says
  its SIMD kernel runs; elsewhere the row kernel runs on the raw bytes. The portable x8 kernel
  flushed subnormal fp16 scales (junk Qwen2.5 Q4_K_M output on ARM): fixed and tested.
- `make dist` carries the VNNI forms of the Q8_0-activation kernels (target attributes,
  q8_0_act_vnni.inc), picked at run time.
- GPU: the upload converts the projection types the shaders do not read (Q4_0, Q4_1, Q5_0,
  Q5_1, Q5_K, Q3_K, Q2_K) to Q8_0 (`vk_to_q8_0`; Q4_0/Q5_0 exact, the others requantized from
  `DvHost.dequant`), so keeping them native on the CPU does not take them off the GPU;
  `DV_BACKEND_ABI` 5 -> 6. Q5_K (zero-copy on master since w1-models) runs matmul_kq.c's
  integer kernel; `parallel_matmul_q5k` has no caller left.
- Q4_0, Q4_1 (q8_0_act.c) and Q5_K, Q3_K, Q2_K (new math/matmul_kq.c) stay zero-copy instead
  of an F32 copy at load (`WEIGHT_TYPE_Q4_0/Q4_1/Q5K/Q3K/Q2K`): SmolLM2-1.7B Q2_K 7.4 -> 1.1 GB
  RSS and 8.8 -> 46.7 tok/s on floki (llama.cpp 51.1).
- x86: the Q8_0 activation kernels use AVX-VNNI (VEX vpdpbusd) on CPUs without AVX-512
  (floki), and the Q8_0 tokens GEMM claims its tiles in chunks.

### 2026-11-20 — Embeddings: encoders, pooling, /v1/embeddings, --embed (wip/w1-models)

- `bert` / `nomic-bert` load into `TransformerWeights.enc` (`weights_from_gguf_encoder`),
  run by `transformer/encoder.c` (one batch per sequence, full attention, LayerNorm, GELU or
  SwiGLU, mean/CLS/last pooling). `transformer/embed.c`: tokenize with [CLS]/[SEP] or EOS
  (`Config.sep_token_id`, `add_eos_token`), encoder or decoder (`Config.pooling`, batched
  causal pass with head 0, final norm), L2 norm.
- `POST /v1/embeddings` (`api/embeddings.c`): parsed and tokenized on the request proc, all
  inputs one exclusive engine job (run_exclusive dispatches on `job->request`), reply
  built on the request proc; base64, dimensions (renormalized). `--embed` in cli/main.c
  through `cli_job_run`. `tests/e2e_embeddings.sh` (needs `DAVROS_EMBED_MODEL` for more
  than the 501 check).
- 2026-11-21 review fixes: an encoder refuses generation (501 in `handle_chat_completions`,
  CLI exit 1); `EMBED_MAX_TOKENS` (65536 or the context) per request; `handle_embeddings`
  polls the socket with `xtc_proc_wait_fd` and cancels on hang-up, and `embed_ids` takes an
  abort callback polled between the decoder's 128-row passes (a 1000-token Qwen3-Embedding
  input took 12 s on a busy floki, so between-input checks alone were not enough).

### 2026-11-20 — GPT-OSS (wip/w1-models)

- `gpt-oss` on the generic loader + wide-head attention: Q/K/V and output biases, attention
  sinks (`q3_softmax_sink`), SWA on even layers, `post_attention_norm` as the FFN norm, NEOX.
  MoE: router bias (`MoERouterOpts.logit_bias`), `MOE_GATING_SOFTMAX_WEIGHT` (softmax over the
  selected logits), expert biases (`TnMoEExpertJob.b_gate/b_up/b_down`), `act_type` 3
  (clamped SwiGLU). MXFP4 (GGML 39): reader sizes, `tn_dequant_mxfp4`,
  `tn_dot_mxfp4_q8_0` (new `src/transformer/mxfp4_dot.c`, llama.cpp's AVX2 shape).
- YaRN amplitude now follows llama.cpp's general formula (see mistakes.md).
- PPL against llama.cpp run with F32 KV (`-ctk f32 -ctv f32 -fa off`, as davros keeps it):
  +0.27 % (ctx 256), +0.63 % (512), −1.7 % (1024). llama.cpp's default F16 KV scores 2-7 %
  lower than either at those lengths on this model.
- Follow-up: llama.cpp's own PPL on this model moves 2.6 % with its ubatch size (ctx 512, 2
  chunks: 233.87 at -ub 512, 227.90 at -ub 1; davros 229.05). Top-5 log-probabilities after
  127, 128, 129, 300, 600 and 1000 tokens: same top token everywhere, davros within about the
  spread between llama.cpp's -ub 1 and -ub 512 runs, nothing that changes at the 128-token
  window boundary. Treated as rounding (MXFP4 x Q8_0 activations, F32 accumulate order), not
  a missing operation.

### 2026-11-20 — Phi-3/3.5/4 and the gpt-4o pre-tokenizer (wip/w1-models)

- `phi3` runs on the generic loader and the wide-head attention (`arch_wide_attention`):
  `fused_rows()` gives row views of `attn_qkv` (Q, K, V) and `ffn_up` (gate, up) to the new
  `LOAD_PROJ_T`; `Config.rope_dim` rotates the first dims only (`q3_rope_partial`); LongRoPE
  picks `rope_factors_long` for a state whose context passes the original
  (`qwen3moe_run_state.c`); `rope.scaling.attn_factor` scales RoPE for every arch.
- `PRETOK_GPT4O` (`split_tekken_ex`, contractions and 1-3 digit runs): Phi-4-mini's
  prompt ids differed from llama.cpp's before it. `WEIGHT_TYPE_Q5K` keeps Q5_K zero-copy.

### 2026-11-20 — Gemma 2 and Gemma 3 (wip/w1-models)

- `gemma2`/`gemma3` leave `k_refused_archs`; they load through the generic dense loader
  (`arch_is_gemma`) plus `post_attention_norm`/`post_ffw_norm`, and always take the
  independent-head-width attention (`qwen3moe_attention.c`), which now reads the query scale,
  attention soft-cap and sliding window from `Config` (`config_layer_is_swa`) and rotates
  sliding layers with `TransformerWeights.rope_freq_swa`. `ffn.c` gains GeGLU (`act_type` 2) and
  the post-FFN norm; `forward.c` the final soft-cap and `transformer_embed_token()` (the
  sqrt(dim) scale on every embedding path, `dist_plan.c` included). A Q8_0 token table stays in
  the mmap (`embd_raw`) and is the tied head as it is.
- Checked: `test_gemma_matches_reference` (scalar reference, single token and batched), PPL
  within 0.3 % of llama.cpp 7d7f028 on both, prompt ids equal, greedy ids equal until a
  near-tie on most prompts (see notes).

### 2026-11-20 — Vulkan: more models on the GPU, faster prefill (wip/w1-vk)

- K-quants (Q4_K, Q6_K; kquant.glsl) in matvec, matmul and matmul_cm; Q4_K_M files run whole on
  the GPU. Qwen3 QK-norm (qk_norm.comp) and independent head width. Routed-expert MoE layers
  (moe_route, moe_sort, moe_mm grouped expert matmul, moe_combine), no shared experts.
- `DV_BACKEND_ABI` 4 -> 5: `DvPartSpec.mc` and `kv_bytes_per_pos(..., mc, ...)`.
- device_setup: auto placement with a model the CPU parts refuse serves the GPU alone.
- Prefill: attn_rows.comp (16 prompt rows per workgroup share K/V tiles), matmul_cm 128x128
  tiles with 64-wide k slices. L4, SmolLM2-1.7B Q8_0, 512-row step 90.2 -> 72.7 ms GPU; TTFT
  c1 104 -> 89 ms (llama.cpp Vulkan 129, CUDA engines 43).
- test_vk_prefill (DAVROS_VK_BENCH=1) times a prefill step; test_vk_model part 10 (mixed runs).
- Review fixes (2026-11-21): the fence waiter waits without a cap and a failed wait fails the
  step (vk_submit_collect -1, end NULL); vk_model_create_range refuses a MoE or wide-head Qwen3
  model without its MoEConfig; the waiter blocks process signals; attn_rows threshold per model;
  test_vk_model checks the Q4_K x8 unpack against the loader's repack.

### 2026-11-21 — Review fixes on wip/w1-cli

- One Ctrl-C stops a prefill and `--perplexity`: `GenerationParams.abort` and
  `PplOptions.abort` (the job's cancel, set by `cli_job_run`) are read before every forward
  pass; a cancelled perplexity prints no estimate and exits 130. `tests/e2e_cli_cancel.sh` 4/4.
- `/agent` feeds the conversation as token ids with BOS first (`prompt_ids`), as its own loop
  did; without BOS (add_bos_token false on Qwen2.5 and SmolLM2) rounds no longer stopped where
  master's did. `golden_regression` checks one round's text.
- `davros_rt_init()` runs before the hardware probe, so the probe's use of the blocking pool no
  longer fixes the pool's size before `DAVROS_BLOCKING_POOL` applies. `golden_regression`
  checks it.
- Probe on floki under the bench lock, 6 rounds: master 61.7 GB/s, branch 59.4 GB/s (-3.7%).
  CLI decode A/B Qwen2.5-1.5B: 30.06 vs 29.96 tok/s (noise).

### 2026-11-19 — Every CLI mode on a libxtc app with the engine (ROADMAP 2.8, wip/w1-cli)

- `src/cli/cli_app.c` (new): the CLI's xtc_app on the main thread, with the supervised `engine`
  proc, a cpu0 device worker and (TTY runs) the "update" xtc_svr; the mode runs on a request
  proc and every forward pass is an exclusive engine job (`cli_job_run`, `cli_job_emit`).
  `--prompt` (plain, best-of, MCTS, speculative), the REPL (stdin on the blocking pool),
  `/agent`, `--perplexity` and the `--image` prefill all go through it.
- Ctrl-C during a CLI generation cancels it through the engine (`ENGINE_CANCEL`) and keeps the
  text; a second press ends the process. `tests/e2e_cli_cancel.sh`.
- `/agent` lost its own forward-and-sample loop: each round is a `generate_ex` job with a
  prefix cache, cancelled at a closed tag; tool output and memories are appended as text.
- `update_cli.c` and its loop thread are gone; `generate()`, `generate_with_callback()`,
  `generate_params()` and `speculative_generate()` are gone (no callers).
- `--server` on POSIX: `api_server_run` runs the app on the main thread with
  `xtc_app_drain_on_signal`; main's `pause()` loop is gone (`AppStart` stays for Windows and
  the tests' `api_server_start`).
- `--perplexity` batches each chunk through `transformer_forward_multi_ex` (64 rows, scored rows
  only): Qwen2.5-1.5B Q8_0 4 x 256 on floki 8 threads 43.6 s -> 22.9 s, same PPL.
- The DRAM bandwidth probe runs on the blocking pool (48 thread creations per probe -> 0).

### 2026-11-20 — Where the GPU's step gap goes; top-p in fewer passes (ROADMAP 5.2, 3.6, wip/w1-gpu-sched)

- The c16 GPU gap on floki's RTX (SmolLM2-1.7B Q8_0, 3.2-3.5 ms at a clean host) was sampling
  and submit: `DAVROS_STEP_TRACE` (now also the sessions' summed sampling time) gave consume
  2.2-2.4 ms (16 sessions x ~514 us of top-p on a 4-thread pool), begin 0.4-0.6 ms, boundary
  0.05 ms, plan 0.003 ms. Planning step N+1 while step N runs cannot save more than 0.1 ms, and
  its decode rows need step N's tokens, so it was not built.
- Top-p (c65067b, dc91c03): one bucket pass instead of up to nine threshold passes, buckets
  counted in the exp pass from each weight's exponent bits, branch-free filter, vectorised max.
  The token is the full sort's (test_top_p_matches_full_sort, 1200 draws). 49152 logits, one
  core: 456-578 -> 121-211 us per call.
- L4 (g6.xlarge, 58-59 C, 2040 MHz): c1/c4/c16 101.3/280.5/517.3 tok/s against master's
  99.9/276.3/506.9; c16 TPOT 28.6 vs 29.1 ms; consume per step 1285 vs 1956 us. The L4's
  driver (595.112) exports no SYNC_FD fence (only OPAQUE_FD), so every step there waits on the
  gpu0 thread and `davros_gpu_step_gap_seconds` stays empty; the GPU is 92-94% busy at c16
  and the host is about 2 ms of a 28 ms step. The rest of the gap to the CUDA engines
  (22-24 ms TPOT) is the GPU kernels.
- TTFT tail: the c16 p99 equals the first burst's prefill. On the L4, 16 x 512 prompt tokens
  at once with 2 output tokens: p99 1735/1519/1460/1432 ms at `--max-batched-tokens`
  256/512/1024/2048 for SmolLM2-1.7B, 7627-8139 ms for Qwen2.5-7B (prefill compute-bound,
  ~1.07k tok/s at every size). The mixed c16 run's p99 (1799 ms at 256) is within 4% of the pure
  burst, so prefill-first admission can win at most that; not built. A larger step helps the
  small model (512: c16 p99 1799 -> 1534 ms, TPOT 28.6 -> 27.7, tok/s 517 -> 531) and not
  the 7B.
- arnold (GTX 1050 Ti on NVK, slower than the CPU): `--placement auto` serves on the CPU alone
  for SmolLM2-1.7B (probe GPU 240/1291 ms at 1/16 rows, CPU 67/256 ms), equal to `--device`
  unset within noise (c1/c4/c16 7.1/10.9/10.7 vs 6.5/10.8/10.9 tok/s, load 8-10).

### 2026-11-19 — L4 and c7i benchmark on libxtc 2.2 (docs/reports/serve-l4-c7i-2026-11-19.md)

- AWS "breakfast" account, us-east-2: g6.xlarge (L4) then c7i.8xlarge, one at a time, both
  terminated after the runs (about 1 h 30 and 35 min); key pair and security group deleted.
- L4 output tok/s c1/c4/c16: davros 96.9 / 258.6 / 429.3 (2026-11-16: 95.0 / 246.7 / 400.3),
  llama.cpp 98.7 / 214.3 / 281.3, vLLM 67.4 / 229.0 / 592.3, SGLang 67.4 / 227.5 / 583.4,
  TensorRT-LLM 66.4 / 229.6 / 603.7.
- c7i: davros 40.8 / 83.0 / 111.5 against llama.cpp 47.7 / 73.9 / 89.8, in 2.6-6.2 GB against
  14-18 GB.

### 2026-11-19 — libxtc main d51d9c8a: v2.2.0 plus the 2.3 receive mark

- `third_party/libxtc` moves from `2e2e10b0` (the commit tagged v2.2.0) to libxtc main `d51d9c8a`:
  v2.2.0 plus a receive mark (`xtc_recv_mark`, `xtc_recv_match_since`), a selective receive that
  sees the sender and a library-sent flag (`xtc_recv_match_ex`, `XTC_MSG_SYS`), DOWN decoding of
  NOCONNECTION, library receivers that ignore forged DOWNs, and test and MSVC-gate fixes. No
  renames; davros built unchanged.
- `engine_call` waits from a mark taken before its monitor and send, so it no longer walks the
  caller's queued messages, and counts a DOWN only when libxtc sent it: a DOWN's layout is
  public, so a peer could forge one and end the call. `test_engine_restart` forged_down_test.

### 2026-11-19 — The engine's DST runs the real device workers (report 06, wip/x22-dst)
- `device_worker.c`: each job's completion goes through libxtc 2.2.0's external completions:
  `device_worker_submit` calls `xtc_sim_external_begin` (one lane per worker, so a worker's
  DONEs keep their order), and the device thread hands its DONE delivery to
  `xtc_sim_external_complete`. Outside a simulation run the token is NULL and the delivery runs
  at once on the device thread, as before (RTX c16 A/B: 1265.9 vs 1260.7 tok/s, spread 19;
  idle gap p50 <= 10 us, p99 <= 25 us both). A completion fiber now awaits its predecessor's
  future, so the delivery never blocks (under a run it runs on the simulator's own thread).
  The fallback without a loop waits for the previous fiber at most `DEVICE_DONE_WAIT_NS`, then
  sends its DONE first (not at all while stopping). Injection points `davros.device.submitted`
  and `davros.device.completed` mark the hand-over; the DST's wait at the first fails the run
  with its seed after 60 s of real time.
- `engine.h`/`engine.c`: the `EngineDeviceOps` seam (`device_ops`, `device_ctx`) is gone; the
  engine always drives `EngineShared.device[]`.
- `tests/dst/engine.c`: cpu0 and gpu0 are `device_worker_start` threads, their completion
  fibers on the engine's loop as in the server. The engine fiber waits at each submit until the
  device thread has run the job, so the device's work lands at one point of the schedule; the
  job's DONE arrives at its seeded due time. The fingerprint folds `xtc_sim_state_hash`, and a
  run fails if a worker is still busy at the end. `fake_core.c`: a device job holds its group
  until its worker is idle again (I7 checks that), and stages take no virtual time. Because
  of that a cancel always reached an exclusive job after its pieces; `run_exclusive` now sets
  the job's cancel at a seeded piece for three in four requests that cancel or leave, and the
  summary counts the mid-run stops (60 in 300 seeds, as many as the simulated devices gave).
- The GPU fence path under the DST: `EngineShared.loop` is set, so `fence_path()` is on, and in
  about half the runs (`fake_core_fence_on`, a seeded draw per run) the fake core leaves part
  1's stage in flight with a pipe as its fence, made readable a seeded 1-3 ms later by
  `xtc_sim_fd_ready_at`; the other runs take the pipeline without fences (llvmpipe, no accel),
  where planted bug 10 (`kick_device` rotating per call) starves a group. The engine's real `gpu-fence` waiter parks on it in
  `xtc_accel_wait_fence`; the chaos proc kills the waiter in about a third of its strikes. New
  invariant I9: no stage collected or reset before its fence was due; planted bug 9
  (`DST_BUG_FENCE_SKIPPED`: collect at the DONE, no fence wait) fails I9 at the first seed.
  The sim libxtc is configured `--with-accel=auto` on Linux (a `conf.stamp` reconfigures it
  when the options change): without accel `xtc_accel_wait_fence` is `XTC_E_NOSYS`.
- Build: the DST's sim libxtc is installed (`make install`) into `build-dst/xtc-inst` and the
  DST compiles and links through `pkg-config --static xtc-sim` against that prefix only: no
  `-isystem third_party/libxtc/src/inc`, so libxtc's internal headers (`sim_int.h` with the
  runtime's own hooks) are out of reach; no davros file includes one today. CMake
  `-DDAVROS_DST=ON` does the same (`xtc_sim-inst`); its `dst_engine` target linked the real
  `batch_core.c` instead of `tests/dst/fake_core.c` since 2026-11-16 and now builds again
  (ctest `dst_engine` passes).
- Found on the way, each fixed in its own commit (see mistakes.md): `kick_device` rotated its
  first group per call, which still starved group 1 on the GPU (seed 0x8441b84bf696f904); a
  restart waited forever for a fence report that died with the old engine (seed
  0x81af155174ccb26a).

### 2026-11-19 — Diagnostics through libxtc's logger (wip/x22-log, report 09)
- `core/log.c`: one `xtc_log_t` (1024 records of 1024 bytes) set as libxtc's default, a
  drainer thread (`davros_rt_thread_create`, 5 ms) writing it to stderr through davros's sink
  (one `write(2)` per record, leading newlines moved before the `[s.ns] LEVEL` prefix),
  `davros_log_stop()` from `davros_rt_shutdown()` and `atexit`, `davros_log_flush()` before the
  `--step-timeout` `_exit(70)`. `DLOG_ERROR/WARN/INFO/DEBUG` wrap `xtc_logf` with
  `__extension__` (`_Generic` under `-std=c99`). The header comment holds the rule for which
  output goes through it; `--log-level` (args, `--help`, `davros config`, `/v1/config`
  `features.log_level`), `/metrics` `davros_log_dropped_total`.
- CLI mode (every run but `--server` and `--rpc-worker`): a record is written before `DLOG_*`
  returns, as its bare text, so the CLI's stderr reads as it did (golden_regression and
  regression_bench parse `[gen]`).
- Converted: `src/api` (22 sites), `src/distributed` (8), `src/transformer` and `src/kv_cache`
  (10), `src/multimodal` (21), `core/run_state.c` (2). Kept on stdio: `src/cli`, the model and
  adapter loaders (`gguf_*`, `lora_load`, `tokenizer_gguf`, `calibration`), `safe_alloc` (before
  `abort()`), `chat_template.cpp` (C++: no `xtc_logf`), and the CLI-only `speculative`,
  `reasoning`, `rag`, `agent` code. `src/engine` waits for wip/x22-dst.
- Measured (floki, 6 rounds each, benchlock): CPU c16 SmolLM2-1.7B 67.3 tok/s vs master 67.2
  and an A/A copy of master 67.2; GPU c16 Qwen2.5-1.5B 787 vs 774; 1000 requests that each log
  a WARN: 0 loop stalls, 0 dropped, wall time as master.

### 2026-11-18 — libxtc 2.2.0: the supervision tree (wip/x22-sup)
- Names by the supervisor (report 12, 08.1): the engine and listener specs carry `reg_name`;
  libxtc names each incarnation and drops the name when it dies. `xtc_app_start` runs the
  registry's reaper, so the `reg-reaper` child, `reaper_main`, `ApiContext.reaper_pid`, the
  listener's kill of it and `engine_register_name` go. The fence waiter (not a child) keeps an
  `xtc_reg_put(XTC_REG_MONITOR)`, deleting a dead waiter's name before its successor's put.
  `e2e_engine_restart.sh` checks that a give-up still exits 1.
- Waits without timers (report 08.1-08.2): `engine_wait_restart` parks in
  `xtc_reg_whereis_wait` (the DST now gives the engine the app registry and `reg_name`); a
  hand-back refused by a full request mailbox asks `xtc_send_notify` for one ROOM message and
  is resent on it, replacing `n_undelivered`, `retry_deliveries` and the 2 ms receive timeout.
  A restart resends every finished job (the old engine's ROOM died with it). DST planted bug 8
  (ROOM ignored) is caught at seed 1. A ROOM clears only the notification of the job that
  asked for it (review F3): `test_engine` `full_mailbox_test`, 8 jobs of one request to a full
  4-message mailbox, draws 16 ROOM messages (64 when a ROOM cleared all 8).
- The device thread's completion fiber sends DONE with `xtc_send_wait` to the owner pid (no
  1-10 ms retry sleeps); a DONE to a dead owner is dropped, since its successor polls for idle.
  `xtc_reg_send_wait("engine")` was not used: the owner pid already follows restarts
  (`device_worker_set_owner`), and the GPU A/B showed no difference between the two forms.
- The spec's knobs (report 05): the engine and listener get their class from `sched_class` on
  the child spec (their own `xtc_proc_set_class` goes, and the fence waiter's: it is spawned
  with the class already), and `davros_engine_restarts_total` reads
  `xtc_sup_child_restarts(xtc_app_supervisor(app), KID_ENGINE)`; `EngineShared.restarts` goes.
  No `mailbox_watermark_*`: admission back-pressure is the engine's own FIFO and
  `--queue-size`, and jobs travel through `EngineShared.inbox`, not the mailbox.
- Services subtree (report 15): `runtime/svr_child.c` (the keeper) goes. A TEMPORARY "services"
  child (`xtc_sup_child_main`, 10 restarts a minute, its own registry) runs the update and
  config servers as `xtc_svr_child_main` children named "update" and "config"; clients wait
  for the name (`xtc_reg_whereis_wait`) and `xtc_svr_call` it. The keeper's backoff is gone
  (libxtc restarts at once), which is why the subtree is TEMPORARY: past its budget it stops
  and the root never spends its own on the services. `update_svr_fini`/`config_writer_fini`
  and the update server's `on_stop` (report 17's destroy now waits for the check) go.
  Each exit of a server is logged by the subtree's `on_child_down` (`[services] update server
  crashed (signal 11)`), the give-up by the root's (`[services] the update and config servers
  stopped (more than 10 crashes in a minute); ...`); `/metrics` has `davros_services_up` and
  `davros_services_crashes_total`, and once the subtree is gone `/v1/update` and config saves
  answer 503 at once instead of after their 2 s / 10 s wait (review F2). `e2e_engine_restart.sh`
  plants `DAVROS_TEST_FAULT=update` (a fault in the update server's init on every start): 15
  checks, 3 of them fail with the hooks unset.
- `engine_call` ends its monitor with `xtc_demonitor(ref, XTC_DEMONITOR_FLUSH)` on every path
  (report 10): a long-lived caller no longer collects a stale DOWN per call.
- Crash handler and guard in any order (report 02): the "crash handler first, once per process"
  rule and `save_altstack`/`restore_altstack`/`g_prev_altstack` go (the guard keeps ASan's
  alternate stack and chains an uncontained fault to the crash handler). `e2e_crash_dump.sh`
  adds `DAVROS_TEST_FAULT=segv`: a SIGSEGV on the device thread now writes the dump (8 checks).
  The fault is a store to page 1, not to NULL: gcc's UBSan stopped the null store before it
  faulted, so the segv case failed 4 of 8 in a gcc debug build with the guard forced on
  (review F1); now 8/8 there and under clang.
- PSI listener unprivileged (report 11): the "root only" comment and message go; the message
  names libxtc's error; `/metrics` gains `davros_memory_pressure_listener` (1 while it runs),
  checked by `e2e_server_io.sh` as a normal user. Report 17: `xtc_app_destroy` waits for the
  loop's offloads, so the `xtc_blocking_shutdown()` before it goes in `api_server_stop`,
  `update_cli.c`, `dist_worker.c` and `test_config_writer`.

### 2026-11-18 — `make XTC_SCHED_POLICY=1`; the option measured on and off (report 18 step 1)
- Makefile: `XTC_SCHED_POLICY=1` appends `--enable-sched-policy` to libxtc's configure line
  (default 0); the variant stamp records it (`sched=`), so a switch rebuilds every object; the
  simulated libxtc of `check-dst` builds in `build-dst/sched` with the same flag. CMake is
  unchanged. Nothing in davros uses `xtc_batch` or a lane policy yet.
- Measured on floki (docs/reports/libxtc-sched-policy-2026-11-18.md): with no policy set the
  option adds about 2 ns to a libxtc loop step (fiber_switch 61.5 -> 63.9 ns, timer_set_fire
  +2.5%; other micro cells flat); moving `struct xtc_sched_state` from the head of
  `struct xtc_loop` to the tail does not remove it. GPU server c16 366.6 vs 366.7 tok/s over 6
  rounds, same TTFT/TPOT/idle-with-work; the CPU server legs are inside the shared host's noise.
- Decision: the batch core stays davros's. `xtc_batch_recharge`/`xtc_batch_preempt` work
  only from the group's own loop (libxtc `batch.c` `batch_owner()`), while the core grows KV
  and preempts in `plan_blocks()` on the device thread; moving `plan()` into the group's
  `submit` would rewrite the engine's dispatch. Shared prefix blocks against additive charges
  and the two-device chained step are livable. Written up as libxtc report 20
  (`/tmp/libxtc-reports/20-batch-fit-for-a-paged-kv-scheduler.md`, with the measurement as the
  answer to libxtc's 18.4); the make option stays to reproduce the numbers.
- Checked: arnold clang and floki gcc matrices with the option on (release, 119 test binaries,
  debug, Paris, golden 26/26, every e2e script, check-dst 100 seeds).
- Checked: arnold clang matrix with the option on (release, 119 test binaries, debug, Paris,
  golden 26/26, every e2e script); `make check-dst CC=clang CXX=clang++ XTC_SCHED_POLICY=1
  DST_SEEDS=100` 100 seeds.

### 2026-11-18 — /metrics histograms through libxtc 2.2.0 (report 04, wip/x22-metrics)
- Every davros histogram is a fixed-bound `xtc_hist` (`xtc_hist_create_bounds`,
  `davros_hist_create` in `runtime/rt_stats.c`) in libxtc's registry with its help text
  (`xtc_metrics_set_help`); `/metrics` appends `xtc_metrics_write_prometheus`'s page.
  `include/core/hist.h`, `src/core/hist.c` and the `_p50/_p99/_max/_samples_total` rendering
  are gone. Nanosecond record sites (hand-off, pool wait) use `xtc_hist_set_scale(1e-9)`.
- `davros_device_step_seconds` measured the same span as `davros_step_seconds`; the engine
  records the step once, into `davros_step_seconds`.
- The registry counters and gauge (tokens, cancels, prompt tokens, prefix-cache queries/hits,
  active connections) are rendered by libxtc. The labelled families (`davros_requests_total
  {status}`, `davros_admission_rejections_total{code}`) are plain atomics `metrics_render`
  writes: libxtc's exposition has no labels.
- The Vulkan module reports each GPU step gap through `DvHost.step_gap` (the host records it);
  `DvBackendOps.step_gaps` and `DvBuild.hist_size` go, `DV_BACKEND_ABI` 3 -> 4.
- vLLM's bounds: prompt/generation tokens are the 1-2-5 series to 1M (were powers of two to
  8192), `davros_iteration_tokens` adds 16384. TTFT, ITL, TPOT, E2E and queue time already
  held every vLLM bound.
- `davros_uptime_seconds` is typed `gauge` (promtool lint: a counter needs `_total`). The page
  passes `promtool check metrics` (Prometheus 3.16); `tests/e2e_server_io.sh` runs it when
  promtool is found (`$PROMTOOL`).

### 2026-11-18 — Device threads in libxtc's traces; a `step` tail event (report 03)
- `engine/device_worker.c`: the device thread calls `xtc_thread_register(name)` at its first
  job (the server enables the tail after it starts the threads, and the SPAWN record carrying
  the name is written only while the tail is on). Its `xtc_send`s carry the pseudo-pid
  `{XTC_LOOP_FOREIGN, n, 1}`; `/debug/trace` names it `thread`.
- `engine/batch_core.c`: `xtc_tail_app(1, rows)` ("step", named at create) where a step is
  planned on the device thread (`step_cpu`, `batch_core_run`'s boundary). `debug_tail_start`
  enables `XTC_TAIL_APP` with SCHED and MSG.
- Not joined in the trace: a batched step's DONE to the engine is sent by the `xtc_dispatch`
  completion fiber (`report_done`), not by the device thread, so its SEND has no named
  sender. Exclusive jobs' pieces (`engine_job_piece`, on the device thread) do carry it:
  arnold `--parallel 1`, 4 requests: 24 SEND/RECV pairs `<4294967294.1.1>` -> request proc.
  `--parallel 4`: 25 step events (rows 128, 27, 4 x22, 1), SPAWN `cpu0` in the dial9 dump.
- Tests: `test_rt_stats` `test_device_thread_identity` (fails with the register call removed);
  `e2e_server_io.sh` checks `cpu0` in `/debug/tail` (25/25).
- Cost (arnold, benchlock, load 3.2 at start; `taskset -c 0-7`, `--threads 8 --parallel 16`,
  SmolLM2-135M Q8_0, 16 requests x 128 tokens, 6 interleaved rounds): tail off 364.0 tok/s
  (330.4-388.0), `XTC_TAIL_ENABLE=all` 352.0 (333.5-365.6); paired difference -11.9 tok/s, sd
  21.1, t = -1.38: not separable from the run-to-run spread at 6 rounds. That is every tail
  source (a mutex per record); the step event alone is 3.5 ns per call with the tail off and
  30.8 ns on (one per step of about 40 ms).

### 2026-11-18 — `/debug/procs` names and labels from libxtc (report 03)
- `api/debug_endpoints.c`: each proc's `name`, `label` and `crit_depth` come from
  `xtc_proc_info_t` (2.2 fields, read behind `XTC_FIELD_OK`); `/debug/trace` names a pid with
  `xtc_proc_info` (`self_name`, `peer_name`; a plain thread's pseudo-pid is `thread`). The
  pid-to-role tables are gone: `role_of`, `ApiContext.listener_pid`, `EngineShared.fence_waiter`.
  The `role` key is renamed `name` (client-visible, CHANGELOG Changed).
- `http_server.c`: a request proc calls `xtc_proc_set_label(public id)` once the request is
  parsed. `test_server_procs` case 1 checks names, the label and `crit_depth` (fails 1 check
  with the call removed); `e2e_server_io.sh` checks a streaming request's label (24/24).

### 2026-11-18 — conn_io waits are mail-blind (`XTC_WAIT_FD_ONLY`, libxtc report 07)
- `api/conn_io.c` `wait_ready` passes `XTC_WAIT_FD_ONLY`: a request proc writing to a slow
  client while the engine sends it pieces parks until the socket is ready, instead of
  returning at once for the queued mail and sleeping 1 ms (the back-off is gone).
- Other `xtc_proc_wait_fd` callers keep waking for mail: the HTTP listener and the
  `--rpc-worker` listener wait for the shutdown message (and request DOWNs), and the chat
  loop waits for engine messages or the client hanging up. Request reads, the RPC worker's
  frame reads and every reply write go through conn_io and get the flag.
- `tests/test_conn_io.c`: a proc with 21 messages queued writes to a full pipe drained after
  200 ms: 1 run and 0.47 ms of loop CPU (arnold clang). The old back-off: 178 runs; the wait
  without the flag and without the back-off: 199.75 ms of CPU (the loop spun).

### 2026-11-18 — Dialect streams fail in their own shape (api-more review F4)
- `dialect_out_error()` (api/api_dialect.c): Responses writes `error` (`code`, `message`,
  `param`, a sequence number) then `response.failed` with the response object, `status:
  "failed"` and its `error`; Messages writes `event: error` with
  `{"type":"error","error":{"type","message"}}`, the chat type mapped to Anthropic's
  (`invalid_request_error`; `rate_limit_error`/`engine_restarted` -> `overloaded_error`; else
  `api_error`). Neither ends with `[DONE]`.
- http_server.c `dialect_stream_error()` is called by every failure after the headers went out
  (grammar limit and grammar budget in `chat_out_grammar_failed`, a failed generation in
  `chat_out_finish`, no engine after a restart, an engine rejection); chat and completions keep
  their error chunk and `[DONE]`. Errors before the headers are still OpenAI-shaped JSON with
  the right status (review nit: Anthropic SDKs read the status).
- Checked: test_api_dialect test_stream_errors (event order, sequence numbers, fields);
  test_server_procs dialect_stream_errors (the fake engine's grammar failure mid-stream on both
  endpoints; planted: dialect_stream_error a no-op, 2 failures).

### 2026-11-18 — chat_template_kwargs neutralised; refused under --no-request-template (api-more review F3)
- `chat_template_render()` runs the sanitizer over `extra_json` (the request's
  `chat_template_kwargs`) as it does over messages and tools, so a kwarg string the template
  prints (or `tools` supplied through a kwarg) cannot carry control-token text into the prompt.
- `--no-request-template` now refuses `chat_template_kwargs` with 400 naming the field; the
  operator who forbids request templates also forbids variables that steer the model's one.
- Checked: test_chat_template_corpus test_structured_input (a kwarg "a<b" renders "a_b" through
  the test sanitizer; planted: no sanitize, 1 failure); test_server_procs (400 naming the field
  under --no-request-template; planted: no refusal, 1 failure).

### 2026-11-18 — A queued mask prefetch is claimed, not waited for (api-more review F2)
- `GbPrefetch` (sampling/gbnf.c) has `pending` (submitted, not started) and `walking` (a pool
  job owns the state). `pf_wait()`, the first step of every public call, clears `pending` and
  waits only while `walking`: a sampling thread that needs a mask the pool has not started walks
  it itself instead of waiting behind unrelated work in libxtc's FIFO. A job that starts with
  nothing pending returns at once. `gbnf_state_free()` claims the same way, so ending a session
  never waits for the prefetch submitted after its last token.
- A claimed job can still be queued when the state is freed, so the job's argument is the
  `GbPrefetch`, reference-counted (the state's reference plus one per submitted job); the state
  returns the prefetch mask to the grammar budget at free, and the last reference frees the
  struct.
- Checked: test_gbnf test_prefetch_claimed_when_queued (blocking pool pinned to 1 thread, held
  by a job: the mask and the free take 0.1 ms; planted the old wait, 2.2 s and a failure);
  test_gbnf under TSan 1050/1050, no races.

### 2026-11-18 — Stored responses: random ids, scoped by API key (api-more review F1)
- Request ids (`make_id`, http_server.c) are 128 bits from `tn_os_random()` (new
  `core/os_random.{h,c}`: getrandom(2) on Linux, /dev/urandom on other POSIX, BCryptGenRandom on
  Windows, `bcrypt` linked in CMake) as 32 hex digits, for every endpoint (`chatcmpl-`, `cmpl-`,
  `resp-`, `msg-`). They were `<hex time>-<counter>`, so the previous response's id was the
  current one minus one.
- The `/v1/responses` store keeps an owner per entry: `auth_request_owner()` (api/auth.c), the
  SHA-256 hex of the request's Authorization value when the server has `--api-key`, "" when it has
  none (`Conn.owner`, set after the auth gate). `resp_store_get(id, owner)` matches both.
  `previous_response_id` that is unknown, dropped or another key's gets one answer: 404
  `invalid_request_error` with `param: previous_response_id` (OpenAI answers 404 for an unknown
  response). It was 400.
- Checked: test_api_dialect test_store_owner (planted: no owner check, 1 failure);
  test_server_procs responses_ids_unguessable (two ids, 32 hex digits, differ in >= 16; an id one
  digit off gets 404; planted time+counter id, 1 failure).

### 2026-11-17 — One grammar memory budget for the server (review F8)
- `gbnf_memory_limit_set()` / `gbnf_memory_used()`: every persistent buffer of a GbnfState
  (nodes, seen marks, sets, pool, hashes, transitions, ASCII tables, cached masks, the prefetch
  mask) is allocated through `st_realloc`/`st_calloc`, charged to the state (`st->bytes`) and to
  one atomic process total. Past the limit an allocation fails with "the server's grammar memory is
  full (--grammar-memory-mb); retry the request"; a cached mask or a prefetch over the limit is
  just not kept. Freeing a state returns its `st->bytes` at once.
- `--grammar-memory-mb` (default 1024, 0 = no limit), set in main before the server starts; the
  failure maps to 429 `rate_limit_error` (retryable) instead of the 400 a request's own grammar
  limit gets, at compile time (the probe state) and during generation.
- Checked: test_gbnf test_memory_budget (a second state past the limit fails naming the flag; 0
  bytes held after the frees; planted bug, the free not returning st->bytes: 3 failures); a server
  with `--grammar-memory-mb 1` answers a 64 x maxLength 1000 schema with 429 whole and an error
  event + [DONE] streamed, and with 1024 serves it.

### 2026-11-17 — /v1/responses and /v1/messages (ROADMAP 3.12)
- `api/api_dialect.{h,c}`: each body is translated to a chat body (JsonValue in, JsonBuf out) and
  then runs through `handle_chat_completions` unchanged; `ChatOut.dl` (a `DialectOut`) takes the
  reply's parts where the chat path would write chunks: reasoning (after `ReasonSplit`), text,
  completed tool calls (after `ToolStream`), and the end, and writes each API's own body or
  events. Ids are `resp-...` / `msg-...` (`ChatJob.dialect`).
- Streaming: the opening events (`response.created`/`in_progress`, `message_start`) are put in
  front of the first part by the DialectOut itself, so sequence numbers follow the order sent.
  Tool calls stream as one complete call (added, arguments delta/done, done), as the chat path
  streams one `delta.tool_calls` entry per completed call.
- `previous_response_id`: a ring of the last `RESP_STORE_MAX` (256) conversations, at most
  `RESP_STORE_MAX_BYTES` (64 MB), mutex-guarded; each finished stored reply is kept as the chat
  messages it was given plus its own output (`dialect_out_as_messages`). Instructions are not
  carried over, as OpenAI documents. Unknown id: 400 `param: previous_response_id`.
- Not done: exact tool-call replay (the sampled bytes of a call kept by id), `n`, built-in tools,
  Responses background mode and `GET /v1/responses/{id}`.
- Checked: test_api_dialect (translations, event order and names, sequence numbers, store
  bounds), tests/e2e_dialects.sh on Qwen3-0.6B 14/14.

### 2026-11-17 — Reasoning content and template kwargs (ROADMAP 3.10)
- `api/reasoning_split.{h,c}`: splits a streamed reply into the `<think>` block (without the tags
  and the whitespace next to them) and the rest; a reply that does not open with the block is
  all content. `ChatChoice.rs` on the request proc feeds it before the tool-call parser, so
  tools see the answer only. `reasoning_content` in the whole message, `delta.reasoning_content`
  in chunks (sse_stream.c). `/v1/completions` is untouched.
- `--reasoning-format none|deepseek` (default deepseek, as llama.cpp's auto for these
  templates) and the request's `reasoning_format`; `chat_template_kwargs` goes to the template as
  `ChatTemplateInput.extra_json` (`GenerationParams.template_kwargs`), which needs the structured
  render path, so the messages are passed as JSON (`tool_messages_json`).
- A prompt ending inside an open block (DeepSeek-R1) is detected in the session from the last
  8 prompt tokens (`think_prompt_open`, reasoning/thought_filter.c) and announced to the reader
  with an `R<tag>` piece before the first token.
- `--reasoning-budget N` / `reasoning_budget_tokens`: the session counts thinking tokens and then
  writes the tokens of `</think>` in place of samples (gen_session.c reasoning_budget_step); not
  under a grammar. The tags are matched in one decoded piece (single tokens in Qwen3/R1).
- Checked: test_reasoning (split at piece sizes 1-3 and whole; planted bug, the close tag kept,
  fails 20 of 73), tests/e2e_tools.sh `reasoning` on Qwen3-0.6B (6 checks) and on
  Llama-3.2-1B (content only). The tool checks now send `enable_thinking: false`, because
  Qwen3 spent their 40-80 tokens in reasoning once reasoning left the content.

### 2026-11-17 — Grammar masks off the device thread (review F7)
- `gbnf_state_prefetch()`: after each accepted token the next position's mask is walked on
  libxtc's blocking pool (`xtc_blocking_submit`) while the next forward step runs; every call on
  the state waits for the job first (`pf_wait`), so the state keeps one owner at a time.
- Bounded repetitions `S{m,n}` expand into a chain `r_i ::= S r_(i-1) | ()`; the parser records
  each chain rule's index (`GbnfGrammar.rep_index`, `elem_rule`), and the mask cache keys a state
  by its stacks with every index above the trie's depth clamped to it (`canon_state`): a token of
  at most d bytes cannot tell i from j items left when both are at least d. All the positions of
  `char{0,1000}` but the last d then share one mask: one trie walk instead of one per position.
- Checked: test_gbnf masks equal brute force at every byte through one state, with and without
  prefetch, including the last positions before a bound; 20 positions of `[a-z0-9 ]{0,30}` cost
  1 walk. Planted bugs (stale prefetched mask kept; clamp at 1) fail 10 and 4 checks.


### 2026-11-18 — libxtc 2.2.0: the submodule pin and the renamed calls
- `third_party/libxtc` moves from v2.1.2 (`e73ec7bb`) to 2.2.0 on libxtc's main (`2e2e10b0`).
  libxtc's reply to reports 01-18 is `/scratch/davros/libxtc-reply-2026-11-17.md`.
- The calls libxtc 2.2 renamed use their new names: `xtc_runtime_set_stack_size`,
  `xtc_runtime_set_blocking_threads`, `xtc_runtime_set_stack_reclaim(4096)` (2.1's
  `xtc_stack_reclaim_enable(0)` meant one page), `xtc_future_create`, `xtc_promise_destroy`,
  `xtc_thrd_sleep_ns`, `xtc_scope_enter/leave`, `xtc_pg_subscribe/unsubscribe`, `xtc_reg_get/del`,
  `xtc_gate_shutdown`, `xtc_slab_pressure_create/destroy`, `XTC_PROC_PARK_*`, `XTC_*_INIT`.
- CMake's MSVC libxtc adds `src/xtc_deprecated.c` (2.2's bridges for the old names).
- The DST draws from `xtc_sim_rand`, not the internal `__xtc_sim_rng_range`.
- Stack reclaim stays on in sanitizer builds (report 16 fixed in 2.2.0: the SP comes from
  libxtc's own frame, bounded to the fiber stack); `asan_fake_stack()` and the test's skip go.
- `/debug/runtime` takes libxtc's findings through `xtc_runtime_tuning_check_ex` (report 14):
  the capture logger, its mutex and the "[tuning]" filter go; `findings` adds probe, current
  and recommended values.

### 2026-11-18 — Windows build and run with MSVC (ROADMAP 4.3, wip/windows)
- CMake builds libxtc from its own sources under MSVC (its compat pthread/unistd/sched shims and
  hand-written xtc_config.h, MASM or armasm64 fcontext) instead of configure/make; C11 with
  /experimental:c11atomics, /utf-8, /STACK:8 MiB.
- Portability through libxtc where it has the API: clocks and sleeps (xtc_clock_mono,
  xtc_sleep_ns), CPU count (xtc_ncpus), temp files and directories (xtc_fs_*), RPC connect
  (xtc_net_dial), threads (its compat pthread over SRWLOCK/CONDITION_VARIABLE, so the SIMD pool
  runs unchanged). Own code where it has none: core/compat.h (strcasecmp, strtok_r, setenv,
  gmtime_r, strcasestr, mkdtemp), davros_rt_thread_create (runtime/thread_mask.c: the
  fault-signal-keeping mask on POSIX, a plain create on Windows), core/x86_cpuid.h (__cpuidex,
  _xgetbv), conn_io Winsock helpers, LoadLibrary for modules, SetConsoleCtrlHandler for
  --server shutdown, mapped_file_willneed (posix_madvise / PrefetchVirtualMemory),
  dv_fence_wait (one copy of the fence wait).
- Off on Windows: the agent exec tool (no fork, no /bin), saving the config file (no mkdir -p /
  atomic rename port yet), sync_file fences (Vulkan waits in submit).
- Verified: wina (ARM64) Paris and --server; wini (x64) Paris (AVX-VNNI, 68 tok/s 1T 135M),
  --server chat + SSE, Ctrl-Break exit 0 in 63 ms; wini ctest 91/118 with 26 POSIX-only tests
  not built yet. Linux: floki gcc release/test/debug 128 binaries, arnold clang release/debug,
  e2e suites as before (two e2e failures shared with master on floki).
- tools/npu_roundtrip.c: Level Zero VPU command-queue round trip -> persistent waiter ->
  xtc_future (not inference).

### 2026-11-17 — The block cache keys by a LoRA adapter's id, not its address
- `LoRAWeights.id` (core/lora.h): `lora_load` hands out a process-wide counter from 1; the batch
  core's `cache_extra` keys the block prefix cache by it (0: no adapter). A pointer can be reused
  by the next adapter loaded at the same address (review of wip/paged); today one adapter is set
  at startup, so this matters once adapters change per request or at run time.

### 2026-11-17 — `--kv-offload` with `--parallel`: the KV pool on disk
- `KvPoolSpec.offload_dir`: the pool's K/V (and scale) arrays are carved from one
  `file_backed_alloc` mapping in the directory, as `kv_offload_carve` does for a contiguous
  cache; blocks are not committed up front (the page cache decides). The batch core passes
  `kv_strategy_offload_dir()` and no longer turns paging off for it, so `--kv-offload` servers
  get the block cache and preemption. Before, each slot carved a whole context of its own on
  disk.
- Checked: `test_kv_offload` `test_pool_offload` (F32 and i8 pools inside the mapping, a row
  written through a block table reads back, a missing directory refused with nothing left
  allocated); `tests/e2e_parallel.sh` gains a `--kv-offload` server (16-token blocks in
  `/v1/config`, the mapping in the directory, the sequential text), which fails with paging off
  again.

### 2026-11-17 — Qwen3's QK-norm cache on the KV pool (ROADMAP 3.3 open item)
- `kv_pool_create` takes a `KvPoolSpec` (head width, blocks, block size, row type); the batch
  core gives a QK-norm model F32 rows of `attn_head_dim`. `qwen3moe_run_state_alloc_ex(...,
  with_kv 0)` allocates the scratch and RoPE table without the per-layer cache, and
  `qwen3moe_attention.c` reads and writes K/V through `q3_k`/`q3_v` (the pool row via
  `kv_row()` for a paged state, the per-layer buffer otherwise). `bc->paged` no longer excludes
  `has_qk_norm`, so Qwen3 and Qwen3-MoE get the block prefix cache and preemption.
- Checked: `test_forward_batch` `test_qwen3moe_paged_matches_contiguous` (the fixture's head is
  now 8 wide against dim/n_heads 4, so a pool sized from dim/n_heads fails it: 66/68);
  `tests/e2e_parallel.sh` on Qwen3-0.6B Q8_0 with 8 requests, 9/9 (block cache hit 544 tokens,
  7 preemptions in the one-context pool).

### 2026-11-17 — Preemption picks the newest running job, planned or not (review F1)
- `plan_blocks` (engine/batch_core.c): when the pool runs dry the victim is the newest-admitted
  running job (`newest_running`), and rows it already has in the step are taken back out
  (`unplan`) before planning goes on; the asking job goes only when it is the newest. Before, an
  old job still in prefill preempted itself whenever the newer jobs were decoding.
- `admit` (review F2): the preempted queue is served before a staged job, which stays prepared
  and starts after them; before, a job preempted while another waited staged went behind it.

### 2026-11-17 — Mamba rows across sequences (ROADMAP 3.1)
- `mamba_block_forward_rows()` (transformer/mamba.c): row k is `states[k]->mamba` at
  `pos_arr[k]`. The in, x, dt and out projections run once over all rows
  (`tn_dense_matmul_dispatch_batch`); the conv and the selective scan run per channel over the
  pool with the rows in order, so a state's rows (a prefill chunk) update it in position
  order. A row at position 0 clears its state's layer first. The one-row and the rows path
  share `conv_step()`/`scan_step()`; Q8_0/F32 projections give a row the one-row bits, F16 the
  batched F16 kernel's rounding (greedy text unchanged on mamba-130m F16).
- `transformer_forward_multi_supported()` allows Mamba (it stays `moe_is_recurrent()`, so the
  prefix cache, prompt store and speculative decoding stay off); `run_state_alloc_model()`
  gives a Mamba slot the SSM state and no KV; batch_core slots are not paged for Mamba;
  cpu_backend parts refuse it. Qwen3.5 (linear attention) stays refused.
- mamba-130m on arnold: CLI greedy text identical to master (F16 and Q8_0);
  e2e_mamba_reference 2/2; e2e_parallel N=4 6/9 for both files: the parallel text equals the
  sequential server's; the three checks that need a prompt cache or the paged pool do not
  apply to a recurrent model.

### 2026-11-17 — MLA (DeepSeek-V2) through the multi-sequence row path (ROADMAP 3.1)
- `mla_attention_forward_rows()` replaces `mla_attention_forward_batch()` (one state, n
  consecutive positions) with the rows form the dense and Qwen3 paths have: row k is
  `states[k]` at `pos_arr[k]`. The four projections run once over the rows
  (`parallel_matmul_q4k_tokens` for the GGUF Q4_K heap copies, `tn_matmul_f32_batch` for F32,
  the batched ternary kernel for .bin); the KV-A norm, RoPE, the k_nope/v/k_rope writes and the
  attention read are per row in its own state. The single-token path and the rows path share
  `mla_head_scores()`/`mla_head_values()`, so with Q4_K/F32 projections a row has the
  single-token bits. The read phase runs (head, row) items over the pool with per-thread score
  slices (`s_mla_att_buf`), like the Qwen3 path.
- `transformer_forward_multi_supported()` allows MLA; `attention_forward_batch()` (speculative
  verify) goes through the rows path for MLA too. `run_state_alloc_model()` adds the MLA caches
  (`mla_run_state_alloc`), so batch_core slots get them. MLA slots stay contiguous (`bc->paged`
  is off for MLA, as for Qwen3): the k_rope cache is per state and the generic cache is read by
  `KV_CACHE_IDX`, not through a block table. cpu_backend parts refuse MLA (no MoEConfig there).
- The rows path refuses (TN_ERR_UNSUPPORTED, before writing anything) a state without the MLA
  caches, with a block table or with a quantized generic cache.
- DeepSeek-V2-Lite-Chat Q4_K_S on floki (8 threads): CLI greedy text identical to master (the
  prompt now prefills in 128-row chunks); e2e_parallel N=4 7/9, the two paged-pool checks fail
  as they do for Qwen3 (per-slot caches).

### 2026-11-17 — Qwen3 attention: one KV read per GQA group (ROADMAP 3.1)
- `qwen3moe_attention.c`: the read phase (`q3_read_phase`, both the one-row and the rows path)
  runs (unit, row) items, a unit being one query head or the whole group of `kv_mul` heads that
  share a KV head. With groups, each K row is scored against every head of the group and each
  V row added into each head's output while it is in L1; per head the dot, softmax and saxpy
  calls are the same, in the same order, so the bits do not depend on the grouping
  (test_forward_batch: a 4-row step == its rows one per step, unpooled and on a 2-thread pool).
  Groups are used when groups x rows >= 2 x threads, else one head per item (a one-row decode
  of an 8-KV-head model on 16 threads keeps 16 head items). Scores go to a per-thread scratch
  slice (`s_q3_att_buf`) instead of `RunState.att`, so any two items can run at once; items go
  through `threadpool_dispatch_chunked`, so rows of different lengths balance.
- arnold, 6 threads, Qwen3-0.6B Q8_0 after a ~700-token prompt, 6 interleaved rounds under
  the bench lock (load 3.9 at start): 25.41 (16.4-29.9) vs master 23.20 (17.4-27.3) tok/s,
  text identical. bench_serve c4/c16 moved with the host load (12-16 by the end) and is not
  read as a result.

### 2026-11-17 — K-quant experts: one weight decode for several rows (ROADMAP 3.1)
- `tn_dot_q4k_row_q8k_multi()` (math/matmul_q4k.c) and `tn_dot_q6k_row_q8k_multi()`
  (math/matmul_q6k.c): one row against up to four Q8K vectors per weight decode. Per vector
  the integer partial sums, the float accumulators and their update order, and the final
  reduction are those of the row dot, so each output has its bits (test_moe_experts
  `test_kquant_multi_dots`). always_inline at constant counts: a runtime count spilled the
  accumulators and ran at 0.7x the row dot. The AVX-512 VNNI Q4_K dot keeps its per-vector
  loop (no VNNI host to verify a shared-decode variant).
- `moe_experts.c` phase 1 (gate/up) and phase 2 (down) send an expert's uses through them
  when it has two or more and its matrices are K-quants; Q8_0 experts with four or more keep
  the GEMM path. The plan carries each use's Q8K x row and hidden vector in `use_of` order.
- One core of arnold (i7-8850H), 4096-column rows, row dot vs multi per (row, vector):
  Q4_K 2/4/8 vectors 1.15/1.7-1.9/1.3-1.5x, Q6_K 1.4/2.0/1.8x, 1 vector 1.0x. TinyMixtral
  Q4_K_M expert FFN (moe_experts_forward_rows, 1 thread): 16 rows 23.7/21.2/31.2 ms vs
  37.3/36.0/42.7, 2 and 4 rows within noise. End-to-end serving numbers on the shared hosts
  were too noisy to read (load 12-80 from other workers); greedy text unchanged.

### 2026-11-18 — Parallel sampling: review S1/S2 closed

- S1: test_batch_core_preempt's seeded case runs two requests in JSON mode, one with logprobs
  and one with a stop string; it is in TSAN_TESTS. A planted shared mask buffer is reported.
- S2 (JSON-mode throughput, the per-thread mask caches): floki RTX, SmolLM2-1.7B Q8_0,
  `--parallel 16 --ctx-size 1024`, 16 concurrent json_object requests, 96 per round, 4
  interleaved rounds under the benchmark lock (load 2.5-5.1, GPU 68-72 C): master 629.2 /
  630.9 / 629.8 / 638.7 tok/s, branch 673.9 / 653.1 / 619.9 / 650.2 (mean 632 vs 649). An
  earlier run of 16 requests per round (under 1 s each) read the branch 5% lower; too short
  to measure.

### 2026-11-17 — Keep the GPU fed: the step gap measured, sessions sampled in parallel (ROADMAP 5.2, 3.6)
- `DAVROS_STEP_TRACE=1` (batch_core.c, one group only): per step, the host time of collect,
  consume (and per sampled row), boundary, plan and begin, printed every 512 steps.
- Where the gap went (floki RTX 3070 Ti, SmolLM2-1.7B Q8_0, 512-token prompts, 128 out,
  `--parallel 16`, the server's default temperature 0.7 / top-p 0.9): consume, i.e. each session's
  top-p sampling one after another on the gpu0 thread (330-360 us per row unloaded, 49k logits;
  greedy 62 us), was 4.3 ms of a 6.1 ms GPU-clock gap at c16; begin (inputs 6-23 us, replay
  20-80 us, vkQueueSubmit) 0.1-0.3 ms; boundary and plan under 50 us; engine hops ~20 us.
  vkQueueSubmit read 0.5-2.5 ms at host load 20-60 (65 us unloaded on 2026-11-15): it is the
  driver's thread being descheduled, not davros's calls (one submit, one fence, no semaphores).
- `consume` runs one SIMD-pool task per session when the core is the pool's only user
  (`bc->pool_free`: one group whose parts are on one device thread, or the CPU path). A task
  keeps its session's rows in order, so the RNG stream and the text are the serial loop's
  (`test_batch_core_preempt`: seeded temperature 0.8 eight-at-once == alone; a planted
  logits offset fails it). Pipeline and data mode keep the serial loop (a CPU part may be
  on the pool from the other device thread).
- floki RTX, ctx 1024, 2 interleaved rounds against master ff452aa and llama.cpp Vulkan
  7d7f028 (load 1.3-3.1 except where noted; the laptop's SM clock moved 210-1635 MHz between
  runs, so tok/s spreads 30% for one binary; the gap and busy share are GPU-clock figures):
  SmolLM2-1.7B c16 gap 10.2/7.4 -> 3.1/3.7 ms, GPU busy 81-82% -> 91-94%, tok/s 252/324 ->
  272/324 (llama.cpp 224/209); Qwen2.5-1.5B c16 216/298 -> 343/360 tok/s (llama.cpp 352/330),
  TPOT 65.2/49.3 -> 42.3/40.0 ms, TTFT p99 5597/4091 -> 4196/3673 ms. c1 unchanged (one session).
- Not done, by measurement: pre-planning rows that do not depend on the sampled token (plan +
  boundary + block allocation < 50 us of the gap); splitting a step into two groups so one
  samples while the other runs (two 8-row steps cost ~26 ms against 18.5 ms for 16 rows on the
  RTX, more than the remaining 1-3 ms gap); double-buffered inputs (only useful with a step
  submitted before the previous fence). Device-side greedy sampling could save ~0.3-0.5 ms per
  step (2-3%) but needs embedding lookup and the EOS masks on the GPU.
- TTFT under load (3.6): the c16/c32 p99 is the first burst's prefill (c x 512 tokens at the
  prefill rate). RTX c16, `--max-batched-tokens` 128/256/512: TTFT p99 3511-4489 / 2707 /
  2525-2542 ms, TPOT p50 37.7-40.8 / 34.6 / 33.6-34.1 ms (the GPU's step cost is concave, so
  bigger steps lower both). arnold CPU, SmolLM2-135M, c32: 32 rows 42965/50285 ms TTFT p50/p99,
  TPOT 78; 128: 12100/44988, 319; the burst's prompt work alone is ~41 s there, so the CPU p99 is
  at its floor. A rule that grows the step with the ratio of prompts to decoders (prototype,
  not committed) lost to a plain 256 on the GPU and starved prompts on the CPU.

### 2026-11-17 — nemotron_h_moe: Nemotron-H hybrid on the CPU (models report B17, B23)
- Kernels: `math/matmul_nvfp4.{h,c}` (GGML type 40, 64 weights / 36 B, four UE4M3 sub-block
  scales, E2M1 codes, per-tensor F32 `.scale`; dot against Q8_0 activation blocks, AVX2 and
  scalar; `parallel_matmul_nvfp4` for n tokens), `math/matmul_iq2xxs.{h,c}` (dot against Q8K,
  AVX2 and scalar), `core/fp8.h` (UE4M3 decode, halved as llama.cpp's table expects). The AVX2
  dots are bit-identical to llama.cpp's `ggml_vec_dot_nvfp4_q8_0` / `ggml_vec_dot_iq2_xxs_q8_K`
  on the test vectors (`tests/test_quant_nvfp4_iq2.c`, values printed by a program linked to
  ggml 7d7f028).
- `transformer/mamba2.{h,c}`: Mamba-2 (SSD) mixer with groups, n consecutive rows, sequential
  scan, heads over the pool.
- `transformer/latent_moe.{h,c}`: router (`MoERouterOpts.sel_bias`: the bias picks, the weight
  stays unbiased), latent down / experts / latent up, shared expert. `moe_experts_forward_rows`
  takes non-gated jobs (`w_gate == NULL`) and IQ2_XXS.
- `transformer/nemotron_h.{h,c}`: the stack (`TransformerWeights.nemo`, `RunState.nemo`); layer
  kind from `head_count_kv[l]` / `feed_forward_length[l]`; attention without RoPE over an F32
  KV cache for the attention layers only. `transformer_forward` runs it one row at a time;
  `transformer_forward_nemotron_rows(_ex)` takes a chunk (CLI prefill 64 rows, `--perplexity`).
  Recurrent (`moe_is_recurrent`): no batch core, prompt store or prefix cache. CLI refuses
  `--device`, `--remote-layers`, `--rpc-worker`, `--draft-model`.
- Loader: `weights_from_gguf_nemotron_h` (everything zero-copy; the Q8_0 embedding decoded per
  token, `embed_token_raw`), per-layer metadata arrays (`meta_array_at`/`meta_array_max`),
  `MoEConfig.is_nemotron_h`, `n_attn_layers` (the KV budget counts those layers only).
- Tokenizer: TEKKEN pre-tokenizer (`PRETOK_TEKKEN`; "tekken", "pixtral"), was the Llama-3 split.
- Checked on floki against llama.cpp 7d7f028: 32/32 greedy ids for three raw prompts; wikitext-2
  (4505 tokens, 8 x 512) PPL 5.8403 vs 5.8368; vocab test 57/57.
- Speed, floki i7-12800H, 12 threads on CPUs 0-11, under the bench lock, 6 interleaved rounds:
  decode (32 tokens) davros 6.34 tok/s (6.26-6.42) vs llama.cpp 6.88 (6.73-6.96), 0.92x;
  prefill (256-token prompt; davros as one --perplexity chunk, 64 rows per pass) 9.35
  (9.14-9.51) vs llama-bench pp256 14.63 (14.33-14.85), 0.64x. NVFP4 rows run four prompt
  tokens per pass (befa12d); the remaining prefill gap is the IQ2_XXS experts and shared
  expert, which moe_experts runs as row dots per token. A/B of the MoE path on
  DeepSeek-V2-Lite Q4_K_S decode (8 threads, 6 rounds): master 26.90 vs branch 26.75 tok/s.

### 2026-11-17 — Placement: split per request count, faster device for a model that fits, F7/F8/F10 (ROADMAP 5.4)
- `placement_costs_at` / `placement_pick_layers_at` (engine/placement.c): auto's layer split
  for a model that does not fit the GPU is chosen from cost lines probed at the rows one step
  holds with `--parallel` requests (capped at 16), within the VRAM bound for that many requests'
  KV. (Probes at 1 and 4 rows were dropped after review: only the full-load probe decided.) floki Qwen2.5-7B Q8_0 `--ctx-size 1024`:
  `--parallel` 1/4/16 -> 21/20/19 GPU layers (VRAM-bound; the GPU is faster per layer at every
  size), the counts master's VRAM bound gives as well: no gain on floki. Measured under the
  benchmark lock (load 5, RTX 66 C), 64 greedy tokens: c1 20.0 tok/s (CPU part 60% busy, GPU
  38%), c4 48.4 (68%, 30%), c16 36.7 (99%, 27%): the CPU's layers still bound the step. The
  split is fixed at startup: re-picking it while serving would move KV between devices.
- `placement_pick_fit` + device_setup `plan_fit`: for a model that fits the GPU (weights plus
  256 positions per request), auto probes the GPU part and a one-slot, 64-position CPU part
  (review F10: no `--parallel` slots of KV only to probe) at 1 and min(16, `--parallel`) rows,
  alone and at once, and serves on the GPU alone, the CPU alone (no parts: the server's own
  CPU path) or both (data, the CPU part made after the decision). A model that fits is never
  split now (`placement_pick_layers` and `whole_fits` removed): with per-layer step costs, a
  serial split of a model both devices hold is never faster than the faster device alone.
- arnold, SmolLM2-1.7B Q8_0, c16 x 64 greedy tokens, `--threads 6`, under the benchmark lock
  (load 3.7 at the start, 5-8 during: other workers' builds): CPU alone 42.7 tok/s, GTX 1050
  Ti (NVK) alone 12.1, `--placement data` 37.1 / 41.4 (the GPU route took no request), auto
  23.6 / 37.8 having picked the CPU alone (master's auto keeps the GPU: 12.0). Data mode cannot
  pay there: the GPU adds 12 tok/s at most while running it slows the CPU's steps 18-35%
  (probe), 6-12 tok/s of the CPU's 40.
- Data mode's admission prepares the job, then picks the route with its prompt
  (`placement_pick_route_cached`, review F7); the pipeline rebalances its groups at each
  boundary (`rebalance`, review F8).
- Designs written, not built (the code is in `src/gpu/`, gpu-overlap's files, or needs MoE on
  the GPU): `docs/design/gpu-paged-kv.md` (GPU KV in blocks: 7B 19 -> 20-21 GPU layers at
  c16 x 1024, 17 -> 21 at 2048, about 28% at c16 predicted) and `docs/design/moe-split.md`.

### 2026-11-17 — Paged KV pool, block prefix cache, preemption, token-budget step (ROADMAP 3.3a-c, 3.6)
- `kv_cache/kv_pool.{h,c}`: one pool of 16-position blocks for every `--parallel` slot's generic
  dense/GQA KV (F32 or `--kv-type` i8/i4 rows), sized by `kv_strategy_budget_tokens` (at least
  one context, at most `--parallel` contexts). Block rows are `[layer][kv_head][pos in block]`.
  Reference counts; a plain free list (LIFO, warm pages) and a cached free list (LRU).
- `kv_row()` / `kv_run()` (core/run_state.h): the row of (layer, head, position) for a contiguous
  or paged state, and how many following positions are contiguous. The generic attention head
  loop (`head_rows`/`head_scores`/`head_values`, attention.c) walks runs of rows, so a paged
  state costs one table lookup per block. Decode A/B on ec2, 500-token context, 8 threads, 10
  interleaved rounds: CLI SmolLM2-1.7B Q8_0 35.28 vs master 34.98 tok/s, Llama-3.2-1B Q8_0
  52.47 vs 52.27; one request on a `--parallel 4` server (paged slot) 35.17 vs 35.16 and 52.38
  vs 51.58. Block 32 against 16 on the server: 34.72 vs 34.64 and 51.99 vs 51.93 (no
  difference), so 16 stays.
- Block prefix cache: full blocks registered under (parent block + its generation, tokens,
  LoRA identity) with a chained hash; a hit compares the whole key. A job takes the longest
  cached chain of its prompt at admission (never the last prompt token's block). Replaces the
  per-slot `PrefixCache` matching and the `PromptStore` snapshots on the paged path; both stay
  for the sequential server and contiguous slots.
- Preemption by recompute: admission needs only the prompt's blocks; a running job's next row
  with no free block preempts the newest running job not in the step (blocks back, full ones
  cached, queued ahead of new jobs); on resume it recomputes the KV of its known tokens
  (`GenSession.kv_pos`, `gen_session_rebind`; generated tokens are kept after the prompt in
  `prompt_tokens`). `davros_preemptions_total` in `/metrics`.
- `--max-batched-tokens` (alias of `--parallel-batch`) and `--max-seqs`; `/v1/config`
  `features.parallel.max_seqs` and `kv_block_tokens`.
- Stay contiguous: device parts (`--gpu-layers`, `--device vulkan`; the Vulkan backend keeps
  5.2's per-slot KV), Qwen3's wide-head cache (`qwen3moe_key_cache`, F32, its own layout),
  `--kv-offload`, MLA, Qwen3.5 and Mamba (they do not batch), and the engine's exclusive path
  (slot 0 is the core's own state when paged).
- Serving (docs/reports/serve-paged-2026-11-17.md, ec2, SmolLM2-1.7B Q8_0, `--parallel 32`):
  fresh prompts c4/c16/c32 77.0/106.4/107.9 tok/s against master's 70.0/97.2/99.2; peak RSS at
  c1 2655 against 7134 MiB; a shared 1000-token system prompt at c16 76.6 against 50.9 tok/s,
  TTFT p50 2.8 against 9.2 s. Cached free blocks are bounded by `--prompt-cache-mb`
  (`KvPool.keep_cached`).
- tests: `test_kv_pool`, `test_forward_batch` paged-vs-contiguous bits, `test_batch_core_slots`
  paged pass, `test_batch_core_preempt`, e2e_parallel (cross-slot cache hit, small-pool
  preemption, capped steps), tests/dst fake core with a pool and planted bug 7.

### 2026-11-17 — Grammar review fixes (wip/grammar)
- F1: `visit_ref` looks a visited `$ref` up by its `$ref` string (`SgRule.ref`), not by the
  rule name a property path can also produce. F2: a `$ref` that only refers to itself is a 400.
- F6: a run-time grammar limit (GBNF_MAX_WORK and the others) reaches the client:
  `GenerationStats.grammar_error`, then `chat_out_grammar_failed` answers 400 `param`
  `response_format` / `tools`, or in a stream an error event and `[DONE]`.
- F3/F4: `ChatJob.why_param` names the field of the tools 400s (send_invalid);
  `tool_messages_json` refuses a non-array `tool_calls` or a call without `function.name`.
- F9: `mistral_try` parses a held call again only when the last feed added `]` or `}`.
- F5: `check_gbnf_mask` walks each prefix byte by byte through one state (catches a mask
  cache that ignores a half-done UTF-8 character). F7/F8: server guide lines on batch cost and
  per-session grammar memory. Not done: XGrammar-style precompiled masks (the F7 follow-up).
- Rebased onto 6de91ea (batched Qwen3): 4 concurrent Qwen3-0.6B json_schema requests at
  `--parallel 4` all validate (0.81 s wall).

### 2026-11-16 — Per-state mask caches (wip/grammar)
- Inside a string the trie walk visits nearly the whole vocabulary (1.5 ms on 49k tokens, 4.7 ms
  on Qwen3's 152k). `gbnf.c` keeps each state's mask as a bitset (16 MB per session, dropped when
  full); `fsm.c` keeps the last 4 masks per thread keyed by the whole `JsonGrammarState`.
- `sample_grammar_chain` called `tokenizer_is_eog` for every token every step (a scan of the EOG
  list per id): 2-3 ms on 152k tokens. EOG tokens are now set by id.
- Measured (c7i.8xlarge, `taskset -c 16-23`, 8 threads, Qwen3-0.6B Q8_0, 3 requests x 2 rounds):
  plain 75.0-75.8 tok/s; json_object 74.2-75.2 (master cd7b297: 39.4-43.5); json_schema
  74.1-76.1 (before this change 55-61). `make bench-grammar` prints first-visit and cached times.

### 2026-11-16 — tools and tool_choice (wip/grammar, ROADMAP 3.4)
- `api/tool_calls.c`: format from the template (`<tool_call>` hermes, Llama 3 JSON and
  `<|python_tag|>`, Mistral `[TOOL_CALLS]` array and `[ARGS]` forms), tools normalisation,
  history arguments to JSON, `tool_grammar` for `required` / a named function (an optional
  `<think>` block first when the template writes one), `ToolStream` splitting the reply into
  content and calls as it streams; ids are 9 alphanumerics (Mistral's templates require it).
- `chat_request_parse` keeps `tools` and `messages` as JSON text; `chat_job_tools` (http_server.c)
  renders through `chat_template_render` (`GenerationParams.messages_json`/`tools_json`, a new
  branch in `gen_session.c` build_prompt). With tools offered the families' call markers are not
  chat stops (Llama 3.2's template never writes `<|python_tag|>`). Grammars compile on the pool
  before admission, which also builds the vocabulary trie off the device thread.
- `e2e_tools.sh`: 16/16 on Qwen3-0.6B and Llama-3.2-1B-Instruct Q8_0. Llama-3.2-1B calls the
  tool again on the follow-up turn with `tool_choice: auto`; llama-server `--jinja` (7d7f028)
  does the same on the same prompt, so the test accepts a valid call there.

### 2026-11-16 — response_format json_schema (wip/grammar, ROADMAP 3.4)
- `api/json_value.c`: strict RFC 8259 tree (depth 128, numbers kept as text). `api/json_schema.c`:
  schema to GBNF in llama.cpp's rule shapes; keywords outside the subset are refused by name.
  `api/grammar_ref.c`: refcounted compiled grammar shared by a request's choices.
- `chat_request_parse` keeps `response_format.json_schema.schema` as text; `handle_chat_completions`
  compiles it after `chat_job_build`, before admission (on the blocking pool above 16 KiB), and
  answers 400 `param: response_format` naming the keyword. `GenerationParams.grammar` (borrowed)
  gives each session a `GbnfState`; `sample_grammar_chain` masks by the trie walk.
- `tests/e2e_tools.sh` + `e2e_tools.py` (openai client, jsonschema): 4/4 on Qwen3-0.6B Q8_0,
  Llama-3.2-1B-Instruct Q8_0 and SmolLM2-135M.

### 2026-11-16 — GBNF grammars and a vocabulary-trie mask (wip/grammar, ROADMAP 3.5)
- `src/tokenizer/vocab_trie.c`: each token's text (decoded alone) in a depth-first byte trie,
  built once per Tokenizer on first use and freed by `tokenizer_free`; a walk skips a subtree on
  the first rejected byte.
- `src/sampling/gbnf_parse.c` + `gbnf.c`: llama.cpp's GBNF (no token references) compiled to
  rules; run time with interned stacks, stack sets as numbered states and a cached (state, code
  point) step, bounded by the `GBNF_MAX_*` limits in `sampling/gbnf.h`.
- JSON mode keeps `grammar_json.c` (the nightly fuzz job uses it) and masks by a trie walk with
  `json_grammar_step_undo`. `make bench-grammar` (SmolLM2 49 152 tokens, c7i.8xlarge, release):
  decode 1578-2254 us per step, trie 13-24 us between values and 1423-1465 us inside a string;
  json.gbnf through the GBNF engine 4-1153 us. The step after BOS still decodes per token.

### 2026-11-16 — Routed-expert models in the batched forward; grouped expert FFN (ROADMAP 3.1)
- `moe_experts_forward_rows()` (moe_experts.c): the fused two-dispatch expert FFN for many rows.
  Uses (row, pick) are grouped by expert; phase 1 reads each active expert's gate/up row once
  for all its rows, phase 2 each down row once, into a per-use dot scratch, then each row adds
  weight x dot in pick order (the one-row order), so batched rows keep their solo bits.
  `moe_experts_forward()` is the one-row case of it.
- `moe_ffn_forward_rows()` (moe_ffn.c): RMSNorm, the router as one F32 matmul over the rows
  plus `moe_router_select()` per row (split out of `moe_router_forward_opts`), the shared
  expert as a pick every row makes. `ffn_forward_batch()` calls it and falls back to the row
  loop for expert types without fused kernels.
- `qwen3moe_attention_forward()` (one token) runs its heads through the row path's head
  function over the pool past `--attn-parallel-min-ctx` (it was a serial loop: Qwen3-0.6B
  decode after a 500-token prompt was 57 tok/s on 16 threads, now 149) and Q8_0 Q/K/V in one
  `parallel_matmul_q8a_multi` dispatch, as the dense path does.
- Q8_0 experts that 4+ rows picked run their gate/up/down as `parallel_matmul_q8a_tokens`
  GEMMs (VNNI tile or AMX) over the gathered rows (500-token TinyMixtral prefill: routed
  experts 714 -> 157 ms).
- `transformer_forward_multi_supported()` accepts `is_moe` (MLA, linear attention, SSM and
  Q2_0 Qwen3.5 stay refused), so the batch core and the chunked prefill run Mixtral and
  qwen3moe. The CPU backend's layer-range parts still refuse MoE (they get no MoEConfig).

### 2026-11-16 — Qwen3 (QK-norm) through the multi-sequence batched forward (ROADMAP 3.1)
- `qwen3moe_attention_forward_rows()` replaces `qwen3moe_attention_forward_batch()`: rows carry
  their own RunState and position, as `attention_forward_rows()` does; each row reads and writes
  its own state's `qwen3moe_key_cache` and RoPE table, and the read phase spreads heads over the
  pool like the dense path (it was a serial loop). `attention_forward_batch()` and
  `attention_forward_multi()` both route QK-norm models there.
- `run_state_alloc_model()` / `run_state_free_model()`: the generic RunState or, for QK-norm
  models, the wide-head state in place of the generic KV cache. The batch core's slots use it
  (before, slots 1..N would have had no `qwen3moe_*` buffers). `run_state_kv_reserve()` and
  `run_state_kv_release()` cover the wide-head cache, so idle slots give their KV back.
- `transformer_forward_multi_supported()` accepts `has_qk_norm`; the CPU backend's parts
  (which run without a MoEConfig) still refuse it and MoE. `tests/e2e_parallel.sh` takes
  `E2E_PARALLEL_N`.

### 2026-11-16 — Placement review fixes (wip/placement)
- F1: `batch_core_reset` frees every part's holder; a restart with the pipeline busy no longer
  wedges the server. `test_engine` reset case; `e2e_engine_restart.sh` `E2E_MODE=pipeline`.
- F9: `--placement auto` keeps a model whose weights fit the GPU whole (context cut, as master)
  unless `placement_pick_layers` finds a split more than 10% faster run serially. floki RTX,
  SmolLM2-1.7B at `--parallel 32`: auto 805 / 826 tok/s (was 443 / 469), single 793 / 837.
- F2: data mode's scales are `atomic_llong` bit patterns; F3: `placement_route_step` clamps the
  slope at 0; F4: drag cases and `placement_route_drag` in `test_placement`; F6:
  `GPU_LAYERS_ALL` differs from unset; F13: a failed probe warns and data falls back to single;
  F5: CHANGELOG wording.
- F10 (measured, not changed): auto adds 2.2-2.7 s to startup on floki (1.7B, `--parallel 16`)
  and about 30 MB peak RSS; the CPU part's KV for the probe is lazily zeroed, so its size is
  address space, not resident memory.
- Not done: F7 (data mode picks the route before the prefix match), F8 (pipeline groups are
  not rebalanced).

### 2026-11-16 — L4 rerun after batched GPU decode; bench client fix
- `docs/reports/serve-l4-2026-11-16.md`: davros 95 / 247 / 400 tok/s at c1 / c4 / c16 (was
  90 / 209 / 300); vLLM, SGLang, TensorRT-LLM 67 / 230 / 587-606; llama.cpp Vulkan 99 / 218 / 291.
  davros leads at c4, CUDA engines 1.5x at c16 (was 2x); davros c16 TTFT p99 2.9 s (3.6).
- `tools/bench_serve.py`: vLLM's `RequestFuncOutput` became a `slots` dataclass, so setting
  `o.counted` raised `AttributeError` at the first warm-up; the tokenize-counted requests are a
  local set now.
- Host: one g6.xlarge for about 2 h (two setup failures: the disk filled with three engine
  images, then the client lacked `regex`), terminated after the copy-back.

### 2026-11-16 — Mixtral: routed experts in the generic llama loader (ROADMAP 5.9, B13)
- `gguf_arch_check` lets `llama` files with experts through (qwen2/qwen3/bitnet with experts
  stay refused: llama.cpp defines no MoE for them). `generic_moe_config()` (called from
  `moe_config_from_gguf` for a generic arch with `expert_count` or `ffn_gate_inp`) sets
  is_moe, every layer routed, expert width `expert_feed_forward_length` or else
  `feed_forward_length` (Mixtral files have no expert width key), softmax + renormalized top-k
  (llama.cpp src/models/llama.cpp: `build_moe_ffn(..., SILU, norm_w = true, ..., SOFTMAX)`).
  It refuses sigmoid or other gating, shared experts, expert groups, `exp_probs_b`, fused
  `ffn_gate_up_exps`, one tensor per expert, `expert_weights_norm` false and a weights scale.
- `load_routed_experts()`: the router (now shape-checked) and the stacked-expert slicing that
  deepseek2 and qwen3moe each had a copy of; the generic loader calls it in place of the dense
  FFN. Attention stays on `LOAD_PROJ` (Q8_0, Q4_K, Q6_K zero-copy). The forward pass is
  unchanged: `moe_layer_is_moe` already routed every MoE layer to `moe_ffn_forward`, and
  `transformer_forward_multi_supported` still refuses MoE (one request at a time).
- Measured on the EC2 dev host (wikitext-2 test, first 20000 characters, 16 threads, against
  llama-perplexity 7d7f028 on the same file and context): Mixtral-8x7B-Instruct-v0.1 Q4_K_M
  (mradermacher, 28.4 GB) ctx 512, 9 chunks: 5.0864 vs 5.0870; TinyMixtral-4x248M Q8_0 ctx
  256: 1137.13 vs 1135.07; stories15M_MOE Q8_0 / F16 ctx 256: 5330.36 vs 5331.79 /
  5273.15 vs 5287.43. Golden prompt on Mixtral: "The capital of France is Paris." at 14.6
  tokens/s.
- Test: `test_gguf_loader_checks` builds a Mixtral-shaped llama (4 experts, top-2): it loads
  with every tensor used, a hand-made router picks the expected experts with renormalized
  weights, 3 tokens match a scalar reference, and the refusals hold. With the
  renormalization dropped, 4 checks fail.

### 2026-11-16 — Device context sized by the backend's KV element size
- `backend.h`: `DvBackendOps.kv_bytes_per_pos(d, cfg, l0, l1)`, the KV bytes per position per
  slot that `part_create` will allocate for layers [l0, l1); `DV_BACKEND_ABI` 3. Vulkan:
  `vk_model_kv_bytes_per_pos` (F16 by default, F32 with `DAVROS_VK_KV=f32`, one
  `kv_elem_bytes()` shared with `vk_model_create_range`); CPU: `kv_strategy_bytes_per_token`
  at `--kv-type` for the range's layers.
- `cli/device_setup.c` `fit_context` takes that per-position size instead of assuming 4-byte
  elements. SmolLM2-1.7B Q8_0 on the 8 GB RTX, `--parallel 8 --ctx-size 2048`: 2048 kept (F16),
  1024 with F32.
- `test_backend_split`: for the CPU and the GPU (F16 and F32), doubling a part's positions grows
  `part_memory` by exactly 2 slots x positions x `kv_bytes_per_pos`.

### 2026-11-16 — Batched GPU decode (ROADMAP 5.2): matvec_q8 and F16 KV
- `matvec_q8.comp` rewritten: a subgroup owns WR weight rows and splits k by lane, each lane
  holds WR x NC partials, the workgroup stages 32 activation blocks per row in shared memory,
  a butterfly reduce-scatter (subgroup shuffles) finishes the sums. vk_model.c makes one
  pipeline per pass width NC = 1, 2, 4, 8, 16 (MVQ_WR = 2, 1, 1, 4, 4; `DAVROS_VK_MVQ_WR`,
  `DAVROS_VK_MVQ_SG` for tuning) and `mm()` takes the smallest NC >= rows. Same adds in the
  same order for every NC: a row's projections are bit-identical across step shapes.
- `vk.c`: VK_EXT_subgroup_size_control (`vk_subgroup_range`, `vk_pipe_new_sg`); matvec_q8
  requires the smallest size the device allows (NVIDIA 32, Iris Xe 8). See mistakes.md.
- KV cache on the device in F16 (`DAVROS_VK_KV=f32` keeps F32): `kv_store` converts, `attn`
  / `attn_gqa` read through `kv_load4()` (common.glsl), both take the head width as a spec
  constant. K per head is stored `[hd / 4][pos][4]` (score loop reads consecutive positions);
  V stays `[pos][hd]`.
- `test_vk_ops`: every matvec_q8 pass width at every requirable subgroup size, and bit-equality
  of a row across widths. `test_vk_model`: parts 1-7 run with F32 KV; part 8 compares the F16
  cache with both attention kernels against a CPU whose cache is rounded to F16 (max |diff|
  <= 2e-3 of the logit range; clean <= 9.5e-4 on three models, planted bugs >= 3.6e-3); part 9
  checks batch invariance for Q8_0 models (192/192 steps bit-identical on RTX, Iris Xe,
  llvmpipe). F16/F32 weights are not batch invariant with cooperative matrices (matvec up to
  4 rows, matmul_cm above; pre-existing).
- Batch invariance holds for steps of at most 16 rows with per-head attention. Above 16 rows
  mm() takes the f32-activation kernels; GQA split-K sizes chunks from n and the longest row.
  matvec_q8's 16-row pass at any row count (measured, RTX, 512-row prefill of SmolLM2-1.7B,
  4 interleaved rounds) gave 1136-1187 tok/s against 1558-1635: not taken, the CHANGELOG
  states the scope instead.
- Measured (floki, SmolLM2-1.7B Q8_0, vkbench interleaved, median): RTX ctx 512 1 row 9.25 ->
  8.94 ms, 16 rows 36.3 -> 18.5 (min 16.7, 1.9x the 1-row step); ctx 2048 1 row 12.4 -> 10.2,
  4 rows 21.7 -> 15.0, 8 rows 21.3 (OOM before). Iris Xe ctx 512 1 row 57 -> 42, 16 rows 314 ->
  133; ctx 2048 1 row 61 -> 48, 16 rows 533 -> 182. Qwen2.5-1.5B (G = 6) RTX 16 rows 31 -> 21
  (head) and 29 -> 18 (gqa).

### 2026-11-15 — API sampling fields: logprobs (ROADMAP 3.4)
- `GenerationParams.piece_tag`: a session's callback pieces are framed ("T<tag>" text,
  "L<tag>" logprob record) so the server can tell text from per-token records and, later,
  choices apart. The engine and batch core move the pieces as they are (no change there).
- `gen_session.c` emits a logprob record per generated token from the raw logits
  (`logprob_top_k`: one pass, never sorts the vocabulary). Off = no copy. The row is copied
  only when sampling writes into it (`sampling_writes_logits`: bias, EOS masks, penalties,
  watermark, grammar, temperature > 0); greedy reads it in place. `logprob_logsumexp` is a
  float polynomial exp in 256-entry blocks with 16 float lanes folded into double (gcc and
  clang vectorize it; within 1e-5 at 248320 entries); `logprob_top_k` skips 16-entry blocks
  whose maximum cannot enter the list. On the EC2 dev host: lse 680 -> 89 us and top 20
  69 -> 27 us per 128256-entry row.
- `api/sse_stream.c` is now the JSON builder for both endpoints (`resp_json`, OpenAI shapes,
  checked against vLLM's protocol models); the fd writers it had are gone. Chat bodies gain
  `created`/`model`. A stream ends with a usage chunk with no choices only for
  `stream_options.include_usage` (vLLM's `should_include_usage`); otherwise the usage rides on
  the last finish_reason chunk (`ChatOut.last_done` holds that chunk back until the end).
- `ChatRequest.invalid`: range/type errors get 400 `invalid_request_error` naming the field.
- `logit_bias`, `stop_token_ids`, `min_tokens`: `GenerationParams` borrows the request's arrays;
  `gen_session_consume` adds the bias after the raw copy, masks EOS/EOG/stop ids below
  `min_tokens` and bypasses the stop matcher for those tokens (vLLM's stop_check_offset);
  stop ids end like EOS. Client ids (prompt ids, bias, stop ids) are checked against
  `api_vocab_size()`: the smaller of the tokenizer's list and `cfg->vocab_size` (padded
  embeddings have rows the tokenizer cannot decode).
- `n`: the chat handler keeps a `ChatChoice` per choice (job, ownership state, text, logprobs)
  and admits them as ordinary jobs, up to the engine's units at a time, re-admitting a 429'd
  choice when a sibling finishes. Choices share the public id; their pieces carry tag i + 1.
  The request proc cancels its own choices by job (`EngineCancelMsg.job`; the engine still
  checks the id), so queued siblings leave the queue at once. batch_core.c is unchanged; slots do not share KV, so each choice prefills.
  `--max-n` (args, help, `davros config` schema, `/v1/config` limits.n).
- `/v1/completions` prompt lists and token-id prompts (`json_field_token_prompts`,
  `GenerationParams.prompt_ids`), choices prompt-major; `prompt_list_parse` checks the ids'
  range and count (at most `seq_len`) before the choices copy them. `echo`: the session sends "E<tag>" with
  the prompt text after prefill; with logprobs it sends a record per prompt row from the row
  before's logits, which `gen_session_needs_logits` asks for, so such jobs run exclusive with
  the prefix cache off and `prefill_chunked` keeps every row's logits (32-row chunks).

### 2026-11-16 — Data-mode admission pays the CPU's drag; auto's data margin 10%; measured placement
- `placement_pick_route` (engine/placement.c): an idle route pays the drag it would put on the
  busy one (measured live, the busy route's step scale with the other busy over idle), then needs
  1.25x the busy route's marginal gain; an idle route wakes to admit only when picked. Probe: the
  16-row step before the 1-row one. auto keeps data only above +10% (`PLACEMENT_DATA_MARGIN`).
  The engine/batch core now uses the planner's arithmetic, so it lives in `engine/placement.c`.
- floki RTX 3070 Ti, SmolLM2-1.7B Q8_0, interleaved with master 78689bd (3 rounds, `ab2.sh`),
  tok/s c1 / c4 / c16: master 133.1 / 429.6 / 1072.8, `--placement single` 134.4 / 429.8 / 1064.1,
  auto (chose single) 133.9 / 428.8 / 1061.8 (master's own c16 spread 1025-1099): within noise.
  Data before the admission fix: c16 1002 / 860 / 1023, cpu0 99 / 88 / 0% (the CPU route's
  forward pass slowed the GPU route's step 14.3 -> 20-21 ms); after: equal to single (c16 1130 /
  860 vs data 826 / 1129, 0 of 72 requests on the CPU, the dips thermal).
- Iris Xe as the GPU (loaded host): GPU alone 72.3 tok/s at c16; the probe predicts data +13.6%
  when the devices are independent but measured both-at-once the iGPU slows (same die), and data
  served 42.9 before the admission fix. Not re-measured after it (floki throttling).
- 7B (Qwen2.5-7B-Instruct Q8_0, 8.1 GB; does not fit the RTX with KV): CPU alone c1 / c4 / c16
  5.4 / 2.7 / 9.5 tok/s; auto chose 19 GPU layers and the pipeline from 8 requests:
  14.0 / 15.9 / 31.4 (quiet host, earlier build: pipeline at every count); serial 19 layers
  12.9 / 21.4 / 26.2. cpu0 (9 CPU layers) 72-100% busy, the GPU 18-26%.

### 2026-11-16 — auto picks pipeline or serial for a split; a lone group stays on one thread
- `placement_pick_pipeline` / `placement_pipe_min`: a pipeline round of two rows/2 groups,
  2 x max(cpu(R/2), gpu(R/2)), against a serial step cpu(R) + gpu(R); the smallest probed request
  count from which it wins by 3% (and keeps winning). `plan_pipeline` probes the real split parts
  at 1, 2, 4, 8, 16 rows and sets `ctx->pipe_min_jobs`; never winning: single.
- `BatchCoreOptions.pipe_min_jobs`: a job joins group 1 only once that many are active. A group
  whose partner has no jobs (`lone_group`) runs every stage on the last part's device thread: no
  cross-thread hop per stage (1.7B split c1: serial 43.2 tok/s, pipeline 38.7 before).
- floki 7B (Qwen2.5-7B-Instruct Q8_0, 8.1 GB, does not fit the 8 GB RTX with KV), quiet host, tok/s
  c1 / c4 / c16: CPU alone 5.4 / 2.7 / 9.5; auto (19 GPU layers, pipeline at every count) 14.0 /
  15.9 / 31.4 (cpu0 72-100%, GPU 18-26%); serial 19 12.9 / 21.4 / 26.2. The CPU part (9 layers)
  is the bottleneck at every count: the GPU cannot reach 80% busy on floki.

### 2026-11-16 — The --placement auto planner (ROADMAP 5.4 step 4)
- `cli/placement.c` (new, pure arithmetic, `tests/test_placement.c`): a cost line per device
  through two measurements (`placement_cost_fit`), the GPU layer count with the smallest
  pipeline step max(cpu(n - g), gpu(g)) under a VRAM cap (`placement_pick_split`), data mode's
  best mix of CPU and GPU rows (`placement_mix_tps`) and the 2% rule (`placement_pick_data`).
- `device_setup.c` (split into `choose_mode`, `plan_split`, `plan_data_or_single`,
  `build_parts`): auto keeps the model on the GPU when it and 1024 positions per request fit
  (the all-GPU path shrinks to what fits, as before); with `--parallel` > 1 it also makes the
  CPU's whole-model part, probes each device (1 and 16 rows, best of 5 after 2 warm-ups) and
  both running at once (two threads, 0.5 s), scales each device's line by its slow-down, and
  keeps data only when the best mix beats the GPU alone by 2% (else frees the CPU part). A
  model that does not fit: `gpu_layers_fit` at 1024 positions per request, then `plan_split`
  probes two layer ranges ending at the last layer on each device (one slot, 64 positions) and
  picks g. An explicit `--gpu-layers` split is kept. `/v1/config features.placement`.
- DST: `tests/dst/fake_core.c` replaces batch_core.c in `make check-dst` (two parts on two
  devices, two groups, stages as seeded sleeps, contract checks: a group or device run twice, a
  stage on the wrong device, pieces taken from a running group, a reset under a device job);
  `tests/dst/engine.c` runs two simulated devices and about half the requests batched; I7
  (contract breaches) and I8 (a DONE batched request got all its pieces). Planted bugs 5 (a group
  submitted twice) and 6 (pieces flushed from a running group) are caught.

### 2026-11-16 — Rows by speed: --placement data (ROADMAP 5.4 step 3)
- `BatchCoreOptions.routes` (2): route r = parts `[route_part[r], route_part[r+1])` and slots
  `[route_slot[r], route_slot[r+1])`; each route is a group (`Group.p0/p1/s0/s1`), its parts see
  slot `core slot - s0` (`Group.part_slot`). Admission (`pick_route`) takes the route whose next
  row adds the most tokens per second, from a linear step-time model between the startup probe's
  1-row and N-row step (`route_t1/tn`, `route_probe_rows`), scaled by measured / predicted over
  decode-sized steps. A job stays on its route. Two routes' boundaries run on two device threads,
  so boundary + plan run under an `xtc_amutex` (data mode only).
- `device_setup`: `--placement data` creates the CPU's whole-model part and the GPU's (each
  `--parallel` slots, CPU KV checked against `--kv-ram-fraction`) and probes both (best of 3 after
  a warm-up; `[placement]` lines). `start_parallel`: 2 x `--parallel` core slots, capacity stays
  `--parallel`. `--placement single|layers` replace `DAVROS_PIPELINE`.
- `/metrics davros_placement_requests_total{device}`; `davros_part_busy_seconds_total` labels each
  data-mode part `layers="0-(n-1)"`.
- Tests: test_engine data mode (two whole-model CPU parts on two threads, route 1 probed 3x
  slower: 7 vs 1 requests, text identical); test_args `--placement`; e2e_gpu_split 14 checks
  (data-mode replies equal their device's server's; requests counted).
- floki SmolLM2-1.7B probe: RTX 10.8 ms at 1 row, 20.6 ms at 16; CPU (10 threads) 34.7 / 237.6 ms.
  The best c16 split (15 GPU + 1 CPU) is +0.5% over the GPU alone, and data mode put every
  request on the GPU. Iris Xe (vulkan:0) c16 under load: GPU alone 72.3 tok/s, data 42.9 (one CPU
  request; the CPU's load slowed the iGPU, same die): the probe must measure both devices running
  at once (the planner, next).

### 2026-11-16 — Two-group layer pipeline for a CPU + GPU split (ROADMAP 5.4 step 2)
- `batch_core.c`: active jobs form `opt.groups` groups (2 for the pipeline); each `Group` has its
  own row arrays, `x` hidden-state buffer (a part's output is copied there on collect: the next
  begin, maybe the other group's, overwrites it), `stage` (the next part to begin) and
  `in_flight`. `batch_core_run(bc, g, d, may_fence, &fd)` runs g's stages while they are on device
  d (`opt.device[part]`); the boundary (cancel, finish, admit, plan) runs only on the last part's
  device, so sessions and the slot table stay on one thread. `holder[part]`: one group's step per
  part. `batch_core_next(g, &collect)` tells the engine where g goes next. Jobs enter through a
  lock-free stack (`batch_core_add` any time) and leave through one (`batch_core_take_done`);
  `job->group` is atomic. A job joins the group with fewer jobs.
- `engine.c`: per-device job state `dev[d]` (kind, group, since, tag) and `grp_busy[g]`;
  `kick_device` submits every idle device that a group needs (collects first); one GPU fence at a
  time (`fence_group`, `fence_dev`, `fence_tag`); the hang watchdog takes the oldest device job or
  fence. An exclusive job waits until no device runs. Pieces are flushed only for groups no
  device job runs. Recovery adopts or waits out each device's stage.
- `http_server.c start_parallel`: with parts on two devices and `--parallel` >= 2, CPU parts on
  cpu0 and the GPU part on gpu0, groups 2 (`DAVROS_PIPELINE=0`: groups 1, every part on gpu0).
- A ThreadPool takes one dispatching thread at a time (ASan stack-use-after-return in
  `q8a_amx_task` when two device threads shared one): in the server only cpu0's CPU part uses it.
- floki SmolLM2-1.7B Q8_0, 10 threads, tok/s c1 / c16: all GPU 139 / 1209; split 12+12 serial
  37.5 / 80.5, pipeline 37.2 / 94.3 (cpu0 100% busy, GPU 17%): the 12/12 split is CPU-bound.

### 2026-11-16 — One device thread per device (ROADMAP 5.4 step 1)
- `engine.h`: `EngineShared.device[ENGINE_MAX_DEVICES]` (and `device_ctx[]` for simulated
  devices): `device[0]` = cpu0 (exclusive jobs, a CPU batch core), `device[1]` = gpu0 when the
  batch core's last part is an accelerator's (`http_server.c start_devices`). A device job's
  tag is `ENGINE_TAG(seq, device)`; idle-with-work time is kept per device. Still one device
  job in flight at a time: the split's CPU part runs on gpu0's thread until the pipeline step.
- `/metrics`: `davros_device_busy_seconds_total`, `davros_device_jobs_total` and
  `davros_device_idle_with_work_seconds_total` have one series per device thread.

### 2026-11-16 — Device interface review fixes (ROADMAP 5.1, before merge)
- `cli/device_setup.c`: with `--gpu-layers`, `fit_cpu_context` bounds the CPU part's KV
  (slots x context x the CPU layers' bytes per position at `--kv-type`) by
  `kv_strategy_budget_tokens` on a Config with the CPU part's layer count, floor one host
  context; prints `[CPU] context per request N`, refuses below 256. `--device` with
  `--remote-layers` is refused first (`dist_plan_active()`), as master did through
  `vk_model_supported`.
- `backend.h`: `DvHost.build` (`DvBuild`: sizeof Config, TransformerWeights, MoEConfig, Hist, and
  `DV_BUILD_ID` = the DAVROS_VERSION string); a module's entry takes an err buffer and refuses
  another build with `dv_host_refused` (names the struct or both versions). `DV_BACKEND_ABI` 2.
  The Makefile rebuilds backend.o and vk_backend.o on a version change.
- `backend.c` search: absolute `DAVROS_BACKEND_PATH` entries only; `<exe>/build/` only when the
  exe's directory is a source tree (Makefile + src/backend/backend.c); a candidate that fails
  dlopen or is refused is closed and the search goes on (first reason reported); a libvulkan
  hint on a missing loader.
- `install.sh`: before the new manifest replaces the old, paths the old one lists and the new
  one does not are removed (inside the prefix).
- `/metrics`: `davros_part_busy_seconds_total{device="cpu0"|"gpu0",layers="a-b"}` per part when
  the model is split.
- Tests: `e2e_gpu_split.sh` 10 checks (KV budget shrink and refusal, part busy series);
  `e2e_remote_layers.sh` 18 (the `--device` refusal); `test_backend_load` fake modules for
  another TransformerWeights size, another version and the same build, and the search rules;
  `test_backend_split` checks the GPU part's busy steps; `tools/test_install.sh` 30 (update with
  and without a module). CI's vulkan-llvmpipe job runs the split tests; `release.yml` packs
  `build/davros-vulkan.so` when built.

### 2026-11-15 — Device interface; Vulkan as a module; --gpu-layers (ROADMAP 5.1)
- `include/backend/backend.h`: the interface every device implements (devices, parts holding a
  layer range `[l0, l1)`, `begin`/`end` with an optional pollable fence, `[n][dim]` hidden states
  between parts, the last part returning packed logits). `src/backend/backend.c`:
  `dv_backend_load` (built-in "cpu", else `dlopen` `davros-<name>.so` from the executable's dir,
  `$DAVROS_BACKEND_PATH`, then `<exe dir>/build`; ABI and size checked; cached) and
  `dv_parts_begin` (one step through a list of parts). `src/backend/cpu_backend.c`: the CPU
  device over `transformer_forward_multi_rows` (split out of `transformer_forward_multi_ex`:
  tokens or hidden states in, head optional) and `weights_layer_view`; pool from
  `cpu_backend_set_pool` before `open`.
- `make VULKAN=1` / `-DDAVROS_VULKAN=ON` build `build/davros-vulkan.so` (src/gpu/ + core/hist.c,
  hidden visibility, one export, `-lvulkan` on the module only); the binary links no Vulkan.
  `vk_model.c` gets `embed_token` and the RoPE table from `DvHost`. `vk_model_create_range`
  uploads only a range's layers and KV; a non-first part takes hidden rows, a non-last part
  returns hidden rows.
- `batch_core` takes `ops[]/part[]/n_parts` instead of a `VkModel`; `cli/device_setup.c` builds
  the parts (`--gpu-layers N|all`, the last N layers on the GPU); `/metrics`, `/v1/config` and
  `http_server.c` use the ops (`features.device.gpu_layers` added). With no device the CPU path
  is unchanged (not routed through the CPU backend).
- Tests: `test_backend_load` (loader, wrong-ABI module, whole-model CPU part bit-identical to
  `transformer_forward_multi_ex`), `test_backend_split` (CPU+CPU bit-identical, CPU+GPU within
  the GPU bound, same 32 greedy tokens; a planted row shift fails 5 of 12), `e2e_gpu_split.sh`.
  `test_vk_model`/`test_vk_ops` link the module's objects.

### 2026-11-15 — `--remote-layers` recovers from a lost worker (ROADMAP 3.13)
- `dist_plan.c`: `DistPlan` keeps the model (cfg, weights, MoE config, pool, set by
  `dist_plan_connect`) and the token run at each position (`tokens[seq_len]`, -1 for an
  injected embedding). `dist_forward_remote(dp, node, s, token, pos)` records the token; on a
  failed FORWARD (send, receive, or an ERROR frame other than the worker refusing the frame) it
  reconnects with backoff (100 ms doubling to 5 s) within `--remote-retry-s` (default 30;
  0 = fail at once), repeats the INFO checks (another model or range is final, BUSY is
  retried), then replays positions 0..pos: embed the recorded token, recompute the layers
  before the range (local ones and earlier nodes, whose KV gets the values it already holds),
  send through the node, and keep the node's output at pos as the step's. An earlier node
  failing during a replay is final. Refused, with a message: Qwen3.5 (linear-attention state
  is never reset at position 0, on either side), a run with an image (injected embeddings
  are not recorded), and positions past the KV window (overwritten slots).
- `tensor_rpc.c`: `rpc_connect_by` (non-blocking connect with a deadline; a blocking connect
  to a host that is down waits out the SYN retries) and `rpc_set_blocking`.
- The per-token path is unchanged: the FORWARD stays on the calling thread, and the record is
  one store per position. Recovery runs on the calling thread too (it only runs on failure);
  the backoff uses `xtc_clock_mono`/`xtc_sleep_ns`. Once the CLI runs as an `xtc_app`
  (ROADMAP 2.8), a supervised keeper per node (like the update `svr_child`) could own the
  reconnect, and the FORWARD would still be written by the thread that runs the layers.
- Tests: `test_tensor_rpc` (a fake worker drops the connection at position 3: positions 0-3 are
  replayed in order from the recorded tokens and every output is unchanged; retry 0 fails at
  once and stays failed; a worker that never comes back fails after the window).
  `e2e_remote_layers.sh` (16 checks): the worker killed after about 8 generated tokens of 48
  and restarted 1 s later gives the uninterrupted run's text and exit 0; `--perplexity` the
  same PPL (1.2167, 6 chunks of 64); a worker that never comes back exits 1 after a 3 s
  window; the old failure checks run with `--remote-retry-s 0`; `/v1/config` lists `retry_s`.
- Replay cost measured on the EC2 dev host (SmolLM2-135M F16, layers 15-30 remote, 2 threads
  each side): 45 positions in 0.43 s, about 9.5 ms each against 12 ms for a decode step
  (no classifier). Reconnect after a SIGKILL and a 1 s restart delay: 1.5 s.

### 2026-11-15 — Llama 3.1+ RoPE frequency factors
- `config_from_gguf` reads `rope_freqs.weight` (F32, `rope.dimension_count / 2` or head
  width / 2 values; anything else refused) into `Config.rope_freq_factors` (a pointer into the
  mapped file) and `rope_n_freq_factors`; `rope_precompute_freqs_ff` divides the base
  frequencies by them (llama.cpp `ggml_rope_cache_init` divides each pair's angle by its
  factor). The generic RunState table and the Vulkan model's table use it; MLA, Qwen3.5 and
  Qwen3-MoE tables are unchanged (their models carry no factors). The unused-tensor report no
  longer names `rope_freqs.weight`.
- Measured on the EC2 dev host, Llama-3.2-1B-Instruct Q8_0, wikitext-2, one chunk: ctx 12288
  PPL 16.0522 (master) -> 9.5057 (llama.cpp 9.4967); ctx 2048 11.8736 (llama.cpp 11.8592).
- Test: `test_gguf_loader_checks` checks the factors reach the config and divide the RunState
  table, and that a wrong-size tensor is refused; with the factors dropped in `run_state.c` it
  fails. A forward-pass comparison on the 1-layer fixture did not work as a test: its
  attention is nearly uniform at 3 positions, so the angles changed the logits by 1e-6.

### 2026-11-15 — Forward pass safe on two threads at once (ROADMAP 1.5)
- Every mutable static a forward pass or the sampler wrote is gone. Model-shaped scratch moved
  into the RunState: Qwen3-MoE (`qwen3moe_q/k/v/attn_out`, qwen3moe_run_state_alloc) and
  Qwen3.5 (`q35_*`, q35_run_state_alloc) attention, sized from the model instead of the
  QWEN3MOE_MAX_ / Q35_MAX_ statics; the MoE FFN's decoded experts, batched outputs and Q8K input
  (`RunStateBuf moe_*`, grown by `run_state_scratch()`, freed by run_state_free).
- New `memory/thread_buf` (TnThreadBuf, `tn_thread_buf()`): grow-only per-thread buffers for
  kernels that get no RunState (q8_0_act.c, matmul_q4k.c, moe_experts.c, top_p.c), freed by a
  pthread key destructor at thread exit. Only the dispatching thread grows one, before
  threadpool_dispatch; workers get the pointer in the task args (moe_experts' tasks used to
  read the statics directly; they now get a MoEScratch). `moe_experts_free()` removed.
- Router marks on the stack. Expert hit counts: an atomic-pointer table with relaxed atomic
  increments (the summary sums all threads; reset/free under a mutex; one MoE model per process
  assumed). TN_STEP_TIMING totals atomic, TN_PROFILE sums thread-local.
- sample_top_p no longer caps the vocabulary at 200000 (it was greedy above that).
- `tests/test_forward_reentrant.c` (in TSAN_TESTS): two threads, own RunState and pool, greedy
  decode from different prompts, 3 rounds, equal to the decode alone; dense (DAVROS_TEST_MODEL),
  synthetic Qwen3-MoE fused and F32-down paths, top-p on two threads.
- Left as is (not mutated per pass): one-time env caches (`*_vnni_ok`, `moe_fused_enabled`),
  startup config (attn_tiled, kv_strategy), debug globals (`g_dump_fp`, `g_tn_verbose`),
  `tn_q8_0_f32_activations` (tests), the loader's `gguf_meta_str` buffer.

### 2026-11-15 — ROADMAP restated around the owner's aim; ds4 evaluated
- `docs/ROADMAP.md`: new "The aim" and "Where davros stands" sections (measured numbers, a
  feature matrix against vLLM, SGLang, TensorRT-LLM, llama.cpp and ds4 with the closing plan
  item per row, the model families davros cannot run and the block that adds each), a priority
  order, and new items 1.8-1.9, 2.8-2.15, 3.12-3.19, 4.0, 4.4 and a rewritten Stage 5 (devices,
  placement, models). Old item numbers kept; the stale "open fixes" question closed.
- `docs/research/ds4-dwarfstar.md` (new): read-only review of ~/src/ds4 by a sub-agent, its
  key claims re-checked against the source (`ds4.c` shape tables and refusal, server routes,
  `DS4_SERVER_DECODE_COALESCE_US`, thread per connection, CPU-spill refusal at
  `ds4.c:72822`); its size comparison corrected to one method for both trees (394k lines of
  engine code against davros's 86k).
- README, project-overview and the adapters (AGENTS.md, CLAUDE.md, gemini/GEMINI.md,
  copilot-instructions) no longer call davros CPU-only or dependency-free.
- Owner answers folded in: placement first in the priorities, a "Benchmark hosts" section, the
  GPU order kept, `dlopen` backends (5.1). The models report's NPU host corrected to wixi.
- Why: owner direction 2026-11-15 (decision log).

### 2026-11-15 — CPU decode: Q8_0 classifier, fused Q/K/V and gate/up
- Where the 17.7 ms per token went (SmolLM2-1.7B Q8_0, 16 threads, c7i.8xlarge,
  TN_STEP_TIMING): FFN 10.9 ms, Q/K/V 3.1, O 1.08, attention 0.9, classifier 1.51.
  llama.cpp: 13.6 ms. The tied Q8_0 `token_embd` was widened to a BF16 copy for the LM head
  (201 MB per token, 133 GB/s); llama.cpp reads the Q8_0 table (107 MB). A probe of
  `parallel_matmul_q8a` (`tools/.gemv_probe.c`, not committed) put the 2048 x 2048 GEMV at 17 us
  with 23% of it in the pool barrier, i.e. small matrices pay one barrier each.
- `classifier_keep_raw` takes Q8_0 (dim % 32), and the dense loader keeps a tied Q8_0
  `token_embd` as `wcls_raw` without the BF16 copy (`embd_f32` stays for lookups). forward.c
  runs it through `tn_dense_matmul_dispatch(_batch)` with WEIGHT_TYPE_Q8_0, so it uses the
  projections' kernels (8-bit activations; F32 ones under `tn_q8_0_f32_activations`).
  vk_model uploads `wcls_raw` Q8_0 as is (`upload_q8_0`, `tcls = WT_Q8_0`) and quantizes xb
  before it, like the projections: the GPU and CPU heads stay the same weights (test_vk_model
  errors back to master's 1.2e-5; uploading an f16 copy of the dequantized table instead put
  the single-row error at 8.5e-4 against the CPU's Q8_0 head).
- `parallel_matmul_q8a_multi`: up to 4 Q8_0 matrices over one input in one dispatch (units of 4
  rows, per matrix), x quantized once; attention Q/K/V and FFN gate/up use it when all are Q8_0
  (`tn_q8_0_shared_input`). `test_q8a_tokens` checks it against one GEMV per matrix bit for bit
  (row counts not multiples of 4; a planted off-by-one in the unit split fails it).
- Decode, 3 runs each, interleaved: master 56.65-56.92 tok/s, Q8_0 head 58.30-58.79, + fused
  59.85-60.15 (llama.cpp tg128 73.75). LM head 1.51 -> 0.93 ms. Peak RSS 2.38 -> 2.21 GB.
  Wikitext-2 (512 ctx, 20 chunks) PPL 10.7906 -> 10.8005. Greedy output text unchanged on the
  golden prompt; RTX (floki) c1 136-139 -> 140-144 tok/s, c8 618-629 -> 621-642.
- Serving vs llama.cpp (bench_serve, 512 in / 128 out, 16 slots, 2 rounds, out tok/s;
  `/scratch/davros/bench-results/bench-20261115-0007-dec`): c1 39.8 vs 44.9 (33.9 on
  2026-11-14), c4 66.0 vs 66.5 (58.7), c16 90.6 vs 80.9 (79.4). TTFT p50 c1 753 vs 609 ms,
  c16 2358 vs 5073; TPOT c1 19.2 vs 17.6 ms.
- The rest of the CPU gap is FFN bandwidth: 3 x 17.8 MB Q8_0 per layer in 0.45 ms = 118 GB/s,
  where the same kernel reads a matrix from DRAM at 134-184 GB/s in isolation; the per-layer
  barrier count (7 dispatches per layer) is the next thing to cut.

### 2026-11-15 — GPU gap between steps: command-buffer replay, logits in place, argmax
- Measured first (floki RTX 3070 Ti, SmolLM2-1.7B Q8_0, `/scratch/davros/ftrace.sh`, timers
  around each phase of the device job): c1 gap 0.98 ms = collect 162 us (logits memcpy 46,
  consume 116) + record 356 + submit/export 65 + engine hops ~30; c8 gap 1.75 ms = collect
  1020 us (memcpy 271, consume 751: ~45 us per row, nearly all `sample_argmax`) + record 343
  + submit 69. 409 dispatches and 339 barriers per step.
- `vk.c`: `vk_begin_cached(key)`: 16 reusable command buffers, LRU, replayed when the key
  was recorded before (`cur`, `cur_replay`; the busy timestamps are recorded inside, so
  /metrics still sees every step). Not with `DAVROS_VK_PROFILE` (per-dispatch names) or
  `DAVROS_VK_CMD_CACHE=0`; `vk_cmd_cache_set`, `vk_cmd_cache_stats`.
- `vk_model.c`: the recording moved into `record_step`; `step_key` = (model generation, rows,
  attention kind) when every row wants logits and no split-K (whose chunk length is a push constant that
  follows the context). Everything else per step (embeddings, positions, slots) is in the
  meta buffer the shaders read, so a replay is exact: `test_vk_model` part 3 checks that a
  replayed and a freshly recorded step give the same logits bits (caught a planted push
  constant that changed per step).
- `vk_model_forward_end_view`: the batch core samples from the readback buffer (host-cached)
  in place; `bc->logits` stays for the CPU path.
- `sample_argmax`: 16 independent lanes (47 -> 23 us for 49k logits on floki, -march=native
  and x86-64-v2 alike), the scalar result bit for bit: `test_sampling`
  `test_argmax_matches_scalar` (ties, NaN at 0 and elsewhere, 10 lengths x 40 trials).
- After: c1 gap 0.47-0.57 ms, c8 0.75-0.80 ms; GPU busy 89-91% -> 94-95%. Interleaved,
  3 rounds, out tok/s (`ftrace2.sh`): c1 109.1/112.4/119.9 -> 114.7/120.3/125.1, c8
  463.5/465.9/523.6 -> 487.1/496.9/575.3. The laptop's GPU clock and thermals (78-86 C,
  210-1605 MHz) swing results by more than the change between rounds; the gap and busy
  figures come from GPU timestamps and do not.
- Left: the collect at c8 is still ~480 us (8 x 36 us sampling + engine work); record is
  ~120 us at c8 for the shapes not yet cached (one recording per row count).

### 2026-11-15 — The remaining `transformer_forward` callers check for a failed remote range
- `dist_plan_failed()` (new, dist_plan.h) replaces `dist_plan_active() && ...->failed`.
  Checked after every `transformer_forward` in `inject_text_into_kv` (returns -1),
  `inject_vision_into_kv_cache` (now returns int) and the vision prefix loop, and the agent
  loop (stops, returns -1); the REPL leaves at the next prompt and main exits 1.
- Refused with `--remote-layers`: `--memory-db` (the embedder's own RunState runs from
  position 0 through every layer, and the worker's single KV would take it) and `--image`
  (the CLI reads the image before `dist_plan_connect`, into the local layers only). Server
  image uploads do not combine with a coordinator in practice (`--vision/--proj` are CLI
  paths of the same process); left as is.
- `e2e_remote_layers.sh` 12 checks: REPL "Hi" then the worker is killed, then `/agent ...`
  must exit 1 with "worker failed"; `--memory-db` refused. Master fails both (rc 0).

### 2026-11-14 — Q8_0 on Intel AMX; block-exact Q8_0 kernels
- `src/math/q8_0_amx.c` (new): `tn_q8_0_amx_16x16` = 16 weight rows x 16 tokens, TDPBSSD per
  32-block (A = the GGUF rows in place, stride row_bytes, skipping the fp16 scale; B = the
  tokens' int8 VNNI-packed, `tn_q8_0_amx_pack`), two tile sets alternating, scales by gather
  + vcvtph2ps, one fma per (pair, block). `target()` attribute, so no per-file flags; x86-64
  Linux gcc >= 11 / clang >= 12; `tn_q8_0_amx_ok` = CPUID AMX-TILE/INT8 + XCR0 bits 17-18 +
  arch_prctl(ARCH_REQ_XCOMP_PERM, XTILEDATA); `DAVROS_AMX=0`.
- `q8_0_act.c`: Q8_0 x Q8_0 results are now block-exact: `acc = fmaf(dw*da, (float)isum_b,
  acc)` per block in order (`tn_dot_q8_0_q8_0`, the 4x4 tile via two `q8a_reduce8` per block,
  the new 4-row GEMV `q8_0_rows4`, AMX). The old per-lane float accumulation cannot be
  matched by a tile that reduces per block, and the batch-invariance contract
  (`test_q8a_tokens`) needs every kernel to give the same bits. `parallel_matmul_q8a_tokens`
  runs AMX from 4 tokens (`Q8_AMX_MIN_TOKENS`), 16-row units through
  `threadpool_dispatch_chunked(..., 1)`.
- Probe (`/scratch/davros/amx/be_probe.c`, one SPR core, 128 x 2048 x 2048): old 4x4 tile
  44.8 GMAC/s, block-exact 4x4 54.9, AMX 294.6 (0 mismatches against a scalar block-exact
  reference). GEMV 1 x 16384 x 2048: old 11.1, 4-row block-exact 21.4 GMAC/s.
- End to end, SmolLM2-1.7B Q8_0, 16 threads, c7i.8xlarge: 561-token prefill 2.10 -> 1.01 s
  (llama.cpp pp512 with its AMX repack: 884 tok/s; without the repack 378); decode 54.1 ->
  55.9 tok/s. Generated text identical to master (md5 of 24 greedy tokens after the
  561-token prompt, gcc and clang, AMX on and off, and the CMake DAVROS_DIST build).
- Serving vs llama.cpp (bench_serve.py, 512 in / 128 out, 16 slots, 2 rounds, out tok/s;
  `/scratch/davros/bench-results/bench-20261114-1932-amx`): c1 33.9 vs 42.8 (was 26.8 vs
  39.1 on 2026-11-13), c4 58.7 vs 61.8 (40.9 vs 59.6), c16 79.4 vs 73.8 (44.9 vs 72.5). TTFT
  p50 c1 881 vs 701 ms (1873 vs 711), c16 2720 vs 5969 ms. TPOT p50 c1 20.6 vs 17.9 ms: single-
  stream decode is now the gap (davros 14.4 cores busy vs llama 15.7; SIMD barrier 13%).

### 2026-11-14 — `--rpc-worker` on libxtc
- `src/distributed/dist_worker.c` (new; `dist_worker_serve` removed from dist_plan.c): an app
  with a TRANSIENT `compute` child (owns the RunState; one FORWARD at a time through a
  `device_worker` "rpc0") and a TRANSIENT `listener` (xtc_net_accept, `xtc_proc_wait_fd`,
  spawn_monitor of a "coordinator" proc per connection; `serving` flag, a second one gets
  ERROR `TN_ERR_BUSY`, new). Frames are read with `rpc_recv_by` / written with
  `rpc_send_by` (new, `conn_io` deadlines; `--client-timeout`). The device thread writes the
  FORWARD reply frame itself (poll(2) path of conn_io); the compute proc then tells the
  connection proc, which reads the next frame. `xtc_app_drain_on_signal` for SIGINT/SIGTERM.
  `rpc_listen`/`rpc_accept` removed (xtc_net). `dist_plan_connect` reports a worker's ERROR
  reply to INFO ("refused the connection: Busy serving another client").
- Why the device thread writes the reply: with the reply routed back through the loop
  (DeviceDone -> compute proc -> connection proc -> write), a FORWARD round trip with a 2 ms
  coordinator gap took 1.63-1.67 ms p50 vs 1.42-1.45 ms on the old blocking worker (135M,
  layers 15-30, EC2, `/scratch/davros/rpc_rtt.py`); running the layers inline on the
  compute fiber gave 1.37-1.44 ms. A device-thread spin before parking did not help. With
  the write on the device thread: 1.52-1.71 vs 1.43-1.69 (master), back to back 0.94-0.97 vs
  1.02 ms. Interleaved decode A/B, coordinator = master binary, 12 runs each: 135M 221.7 vs
  223.9 tok/s (within run-to-run spread 211-231), 1.7B 28.23 vs 28.03.
- `tests/e2e_remote_layers.sh` 10 checks (new: a second run on the same worker; a second
  coordinator refused while one generates; SIGTERM exits 0; a silent connection dropped
  after `--client-timeout 1` and the next served). Master's worker fails the three new
  behaviours (second coordinator waits and succeeds, SIGTERM rc 143, after a silent
  connection the next coordinator hangs: rc 124). `test_tensor_rpc` 41/41 (adds a receive
  that gives up at its deadline); TSan clean.

### 2026-11-14 — CLI update check on the "update" xtc_svr
- `src/update/update_cli.c` (new): `update_cli_start` reads the cache (`update_svr_init`),
  starts a thread that creates a one-loop app with the `svr_child_main` keeper of the same
  `UpdateSvr` as its one child, and runs it; the start result comes back through an
  `xtc_future`. `update_cli_finish` GETs the answer (`update_svr_get`), then drains the app
  (`xtc_app_shutdown`), joins the pool (`xtc_blocking_shutdown`, report 17) and frees it,
  unless a check is in flight (returns 0; the app ends with the process).
  `update_service_*` (pthread per check, `g_mu`/`g_thread`) removed from update_check.c/.h.
- `main.c`: `davros_rt_init()` before the CLI checker, `davros_rt_shutdown()` after a stop.
- `test_update_check`: `test_cli_checker` replaces `test_service` (in-flight finish returns 0,
  stops after the check, cached second run stops at once, disabled starts nothing); TSan
  clean. Manual on EC2 with a tty: fresh cache prints the notice; stale cache + unreachable
  API (`--update-api https://10.255.255.1`) prints the cached notice, run time 0.87 s (no wait).

### 2026-11-13 — Errors that looked like success: streamed 400, `--remote-layers` failures
- Streamed requests whose prompt does not fit: `400 invalid_request_error` instead of a `200`
  stream with `finish_reason: "error"` (the stream's headers now wait for the first piece);
  `chat_out_finish` tells the two GEN_FINISH_ERROR causes apart by `stats.prompt_tokens`
  (0: never started, the prompt did not fit; else a forward pass failed: 500 "Generation
  failed on the server"). `send_error_ex` types every 4xx except 429 `invalid_request_error`.
  `e2e_completions.sh` checks both (fails on master: 400 server_error / 200 empty stream).
- `--remote-layers` (found by the libcmc evaluation, `/tmp/libcmc-reports/davros-evaluation.md`
  D1-D3): `perplexity_eval` stops on `dist_plan_active()->failed` (forward() returns the
  previous logits when the remote range fails) and `run_perplexity` prints "a --remote-layers
  worker failed" and returns 1; `generate_params` in the CLI passes a GenerationStats and exits
  1 on GEN_FINISH_ERROR; worker listen failure, bad `--layers`, connect failure and the
  draft-model conflict exit 1. `tn_error_str` had NULL for TN_ERR_SOCKET_*/JSON_PARSE
  (`printf("%s", NULL)`); it now has strings and never returns NULL.
- `tests/e2e_remote_layers.sh` (new; in CI and the EC2 matrix): split golden prompt, worker
  SIGKILLed during --perplexity and during a generation, a server with a dead worker
  answering 500 streamed or not. 6/6 on the branch; master fails 3 of its first 4.

### 2026-11-13 — Device-utilisation metrics (`/metrics`, `bench_serve.py`)
- `davros_device_busy_seconds_total`, `davros_device_jobs_total` (device worker);
  `davros_device_idle_with_work_seconds_total` and `davros_device_idle_gap_seconds` (engine:
  from a step's completion reaching it to the next submit, when it had work; `dev_submit`
  records it); `davros_gpu_busy_seconds_total` / `davros_gpu_submits_total` (two always-on
  timestamps per command buffer, `vk_busy`; reset after the weight upload),
  `davros_gpu_step_gap_seconds` (GPU clock, previous step's end to this one's start, chained
  steps only); `davros_simd_pool_dispatch_seconds_total` / `_barrier_seconds_total` /
  `_dispatches_total` (`threadpool_load`).
- RTX 3070 Ti, SmolLM2-1.7B Q8_0: c1 GPU busy 3.6 s of 4.3 s wall, mean GPU gap 1.4 ms
  between steps (fence wake, collect, sampling, planning, record, submit); c8 5.8 of 7.1 s,
  gap 2.5 ms. EC2 CPU, 135M Q8_0, c4: device busy 3.22 s of 3.49 s wall, idle-with-work 5.4 ms
  over 519 gaps (10 us each), SIMD barrier 12% of dispatch time. So on the GPU the host side
  between steps is 15-20% of the wall time; on the CPU the engine's own gap is negligible and
  the loss is barrier imbalance.
- `tools/bench_serve.py`: `UtilSampler` (nvidia-smi every 100 ms, the server's CPU time from
  /proc) for every server; davros's counters scraped before and after each level; a `util`
  column in summary.md.

### 2026-11-13 — Compute thread on libxtc (`xtc_notify` hand-off, `xtc_dispatch` completion)
- `engine/device_worker.c`: the submit hands the job over through an `xtc_notify` (lock-free
  slot + notify; the device thread waits on it as a plain thread: brief spin, then a condvar);
  after the job the device thread `xtc_dispatch`es a completion fiber onto the engine's loop
  (`device_worker_set_loop`) that sends `DeviceDone`, retrying a full mailbox or a dead owner
  with `xtc_proc_sleep`, so the device thread is free at once. `busy` clears in the fiber
  before its send; `stop_join` waits for the last fiber's future before freeing the worker.
  Measured round trip (probe `/scratch/davros/dispatch_probe.c`, 20 000 ops): send 7.7 us,
  promise 7.4-7.9, dispatch 8.9-9.4.
- Serving A/B vs master, 3 interleaved rounds, `--parallel 16 --threads 8`, out tok/s:
  floki RTX 3070 Ti, SmolLM2-1.7B Q8_0 `--device vulkan`: c1 103.7-108.0 -> 106.3-117.6, c4
  327-344 -> 347-365, c16 557-582 -> 573-581; EC2 c7i.8xlarge CPU, 135M Q8_0: c1 244-255 ->
  236-253, c4 576-601 -> 586-599, c16 921-936 -> 924-926 (no change). Hand-off p50 78 -> 74 us.
- Stack reclaim off under ASan's fake stack (`__asan_option_detect_stack_use_after_return`):
  under clang the reclaim's `&probe` heap address zeroed another fiber's stack (gdb: one
  `madvise` of 9 MB covering a parked fiber's SP); libxtc report 16 updated. Found because
  this change shifted heap layout and `test_engine` began to crash under clang ASan.

### 2026-11-12 — `xtc_credit` window on request blocking-pool calls
- `davros_blocking_run` (every request-proc pool call: tokenize, watermark, large-body parse,
  static files, debug captures) takes an `xtc_credit` first, inside `xtc_bracket`, so the
  credit is released on every exit, a kill of the proc included. Window 48
  (`DAVROS_POOL_WINDOW`), 10 s wait, then `XTC_E_AGAIN` and the route's 503. The services
  (update, config, trace capture) call `xtc_blocking_run` directly and are not limited.
  `/metrics`: `davros_blocking_pool_calls_in_flight`, `_peak`, `_window` (`xtc_credit_peak`).
- `test_rt_stats` window case: 8 procs x 50 ms at window 2 run 2 at a time, all complete; a
  proc killed during its call gives its credit back (without the bracket: 1 credit leaked,
  the test fails).
- EC2 c7i.8xlarge, SmolLM2-135M Q8_0, `--parallel 16 --threads 8`, 3 interleaved rounds vs
  master: c16 serving 848-897 vs 893-898 out tok/s; `/tokenize` c64 x 4000 1898-2081 vs
  1908-2007 calls/s, no errors; peak in flight 9 of 48. At window 2 the peak is 2 and the
  burst still completes without errors.

### 2026-11-12 — Service keepers restart their own servers; pool joined before app destroy
- From review of the service branch. `runtime/svr_child.c`: the keeper no longer exits when
  its server dies or cannot start; it restarts the server itself after 0.1 s, doubling with
  each failure in a row up to 10 s (reset after 30 s of service). The root supervisor's budget
  (5 restarts in 60 s, then the server stops with exit 1) stays the engine's and the
  listener's: a crash-looping update checker or config writer no longer ends the server.
  libxtc has no child spec for a nested supervisor (report 15), so the keeper is one.
- A keeper does not start a second server while the previous one is still inside a call (a
  kill is held while a proc waits in `xtc_blocking_run`); `api_config_save` takes a
  process-wide lock again, so two saves can never interleave.
- `api_server_stop` calls `xtc_blocking_shutdown()` before `xtc_app_destroy`: a proc the drain
  does not cover, parked on the pool, made the pool thread write into the freed fiber (ASan
  heap-use-after-free, reproduced with a probe; libxtc report 17).
- Config writer: the reply built on the pool is freed by an `xtc_scope` when a kill ends the
  server at the end of the call; `POST /v1/config/defaults` answers "Config writer
  unavailable" (503) while it restarts.
- Trace segments: set to 0600 after each spill (libxtc creates them 0644) and only the newest
  8 are kept.
- Tests: `test_config_writer` kills the server during a 3 s save (no second server for 2.9 s,
  both saves land), drains with a save on the pool, checks the file mode; `test_update_svr`
  kills the server 6 times in a row (12.6 s with backoff, same keeper throughout, still
  answers); `e2e_server_io` checks 8 kept segments, all 0600.

### 2026-11-12 — Scheduler trace spill; causal chains in `/debug/trace`
- `debug_tail_spill(why)`: `xtc_tail_spill_dial9(<state dir>/traces)` (`debug_traces_dir`:
  `$DAVROS_STATE_DIR`, `$XDG_DATA_HOME/davros`, `~/.local/share/davros`; directories made
  0700) when recording is on (`debug_tail_start` for `--debug-endpoints`, or
  `debug_tail_from_env` = `XTC_TAIL_ENABLE` without it) and the ring is not empty. Called
  from `api_server_stop` after the app thread is joined, and from the server's `on_hang`
  (`on_engine_hang` -> spill -> `engine_default_on_hang`, made public in engine.c/.h:
  `_exit(70)` as before).
- `/debug/trace` gains `"causal"`: for every proc (`xtc_inspect_procs`, callback runs with no
  locks held) its `xtc_trace_causal_dump` chain of park/resume sites, with the davros role.
- Tests: `test_rt_stats` (off: nothing; on: one `TRC` segment in `<state dir>/traces`),
  `e2e_server_io.sh` (SIGTERM spill; `--step-timeout 1` with a 1500-token request: exit 70
  and the "hung device job" spill line; causal chain of the engine has park records).

### 2026-11-12 — Config writer as a supervised `xtc_svr`; per-save temp files
- `api/config_writer`: a "config" xtc_svr (kept by `runtime/svr_child`, TRANSIENT) takes
  `'S' + body` calls one at a time and runs `api_config_save` through `xtc_blocking_run`; the
  reply is `int status` + JSON. `POST /v1/config/defaults` is `config_writer_save`
  (`xtc_svr_call`, 10 s) instead of `run_on_pool(pool_config_save)`; 503 if no answer.
  `config_endpoint.c`'s `g_save_lock` is gone (the server's mailbox serialises saves).
- `davros_config_save` and `update_cache_save` write a `mkstemp` temp file instead of a
  fixed `<path>.tmp` (mistakes.md 2026-11-12).
- Measured (EC2 c7i, idle server, 200 sequential saves x 3 interleaved rounds): 0.724 ->
  0.752 ms mean per save; the xtc_svr hop adds about 0.03 ms. Kept.
- Tests: `tests/test_config_writer.c` (16 concurrent saves -> 16 x 200, every key in the file;
  2 procs x 20 saves of a 4 KB value with a reader thread: 0 torn of about 3000 reads; kill ->
  restart -> save works; drain), `e2e_server_io.sh` (8 concurrent POSTs all 200; role
  `config`); TSan clean.

### 2026-11-12 — Update checker as a supervised `xtc_svr`
- `update/update_svr` (state `UpdateSvr` in `ApiContext.update`, survives restarts): handle_call
  `G`+force answers `{UpdateInfo, UpdateOptions, checking}` from memory and may start a check;
  a check is a worker proc (`update-check`, monitored) that runs `update_check()` through
  `xtc_blocking_run` and casts the result to the current server; `init` arms a continuation
  that runs the startup check after init returned; a loop timer (`xtc_timer_set`, no handle)
  self-casts a tick at the next due time (interval, or the error back-off; at most hourly).
  The route is an `xtc_svr_call` with a 2 s timeout (503 when the server is restarting).
- `runtime/svr_child`: the supervised child is a keeper proc that starts the server, links
  to it with exits trapped, exits with the server's reason when it dies (TRANSIENT restart)
  and stops/joins it on `XTC_APP_SHUTDOWN_MSG`. libxtc has no svr child spec
  (`/tmp/libxtc-reports/15`). `on_stop` waits for a check still on the pool (up to the fetch
  timeout + 5 s) before the loop goes away: a SIGTERM during a hung check exits 0 in 5.06 s.
- The pthread service (`update_service_*`) stays for the interactive CLI notice (no libxtc
  outside `--server`); `--server` no longer starts it. `update_check.c` gained the shared
  pieces both use: `update_info_initial`, `update_should_start`, `update_checks_disabled`,
  `update_info_fresh`. `api_update_json` (pthread service) is gone; `api_update_render`
  renders a given state.
- Tests: `tests/test_update_svr.c` (2 s fetch stub: first and concurrent GET answer in under
  100 ms; rate limit; the timer re-checks a stale answer; kill the server -> new one with the
  old state; drain), `e2e_server_io.sh` (unroutable `--update-api`: GET answers in 0.3 ms
  with `checking`, `/debug/procs` role `update`, SIGTERM exits 0); TSan clean.

### 2026-11-12 — libxtc `xtc_stats` in `/metrics`; `/debug/runtime`
- New `runtime/rt_stats` (`include/runtime/rt_stats.h`): three per-CPU `xtc_hist` created by
  `davros_rt_init` and freed by `davros_rt_shutdown` after the pool threads are joined:
  `davros_device_step_seconds` (engine submit to step completion; recorded in `engine.c` next
  to the existing `hist_observe(step_seconds)`, both the synchronous and the fence path),
  `davros_device_handoff_seconds` (`device_worker_submit` stamps `t_submit`; the device thread
  records when it picks the job up) and `davros_blocking_pool_wait_seconds`
  (`davros_blocking_run` wraps fn and records the time to a pool thread starting it;
  `http_server.c` `run_on_pool` uses it). `davros_stats_render` walks `xtc_metrics_iterate`
  and prints, per `davros_` hist, gauges `_p50`/`_p99`/`_max` (seconds) and a
  `_samples_total` counter; not histogram families (report 04).
- `MetricsState` counters are `xtc_counter_t *`, the connection count an `xtc_gauge_t *`,
  registered under their Prometheus names; output text unchanged. `metrics_fini` (called from
  `api_server_stop`) unregisters them. The vLLM histograms stay `core/hist`.
- `GET /debug/runtime` (`debug_runtime_json`, on the blocking pool): `xtc_tuning_check`'s
  findings, captured by swapping a collecting `xtc_log` in as the process default for the
  call (no result API: `/tmp/libxtc-reports/14`).
- Measured on EC2 c7i.8xlarge, SmolLM2-135M Q8_0, `--parallel 16 --threads 8`, base
  `0fa63f9` vs this: `/metrics` scrape on an idle server, 200 scrapes x 3 interleaved rounds,
  0.150 -> 0.248 ms mean (page 14.9 -> 17.7 KB). The extra 0.1 ms is `davros_stats_render`
  itself, timed alone at 104.6 us per call: per histogram, `xtc_hist_quantile` (x2) and
  `xtc_hist_count` each sum 640 buckets over 32 per-CPU shards (each quantile counts first,
  then walks), about 120 k relaxed loads. Kept: a scrape runs every 10-60 s. A libxtc
  `xtc_hist_snapshot` (merge the shards once, then answer several quantiles) would cut it to
  one pass; folded into the ask of report 04. c16 serving (load2.py,
  192 requests x 64 tokens, 6 interleaved rounds): 897.4 (844.9-918.5) vs 907.3
  (884.2-922.5) tok/s, no difference.

### 2026-11-12 — Vulkan: Q8_0 decode on integer dot products (8-bit activations)
- `quant_q8.comp` rounds activation rows to 32-element int8 blocks (d = amax / 127,
  round-to-even, as `tn_quantize_q8_0_act`); `matvec_q8.comp` sums each block as eight packed
  4 x int8 dots (OpSDot, declared with `GL_EXT_spirv_intrinsics` because Ubuntu 24.04's glslc
  has no `GL_EXT_integer_dot_product`), same workgroup shape and shared-memory reduction as
  `matvec.comp`. `vk_model.c` quantizes once per input (xb before q/k/v and before w1/w3, att
  before wo, hb before w2) when the layer has Q8_0 weights and the step has at most
  `MV_ROWS_Q8` = 16 rows (`DAVROS_VK_MV_Q8_ROWS`, 0 = off); the F16 classifier stays on f32.
  `vk_open` enables `VK_KHR_shader_integer_dot_product` where the driver reports 4x8-bit signed
  dots as accelerated (`vk_has_idot`; `DAVROS_VK_IDOT=0/1` forces).
- RTX 3070 Ti, SmolLM2-1.7B Q8_0, ctx 512, ms per step f32 / int8 (2 rounds): 1 row 9.8-10.2 /
  9.3; 2 rows 13.1-13.5 / 10.0-10.2; 4 rows 22.0-22.6 / 12.8-12.9; 8 rows 29.9-30.5 /
  19.5-20.0 (the coopmat small tile); 16 rows 37.5-37.7 / 36.6-37.2. At 32 and 48 rows int8
  loses to `matmul_cm_s` (577 vs 657 tok/s), hence the 16-row cut. Iris Xe (no coopmat),
  SmolLM2-135M Q8_0: 1 row 20.6 / 13.0 ms, 4 rows 45.4 / 21.1, 16 rows 151 / 67 (54 at ctx 256).
- Serving on the RTX (`--parallel 16`, 128 output tokens, 3 rounds interleaved, out tok/s):
  c1 99.8-102.8 -> 110.5-115.4, c4 195-200 -> 335-351, c16 527-535 -> 548-562.
- Accuracy: wikitext-2 perplexity (20 chunks of 512, GPU one row per step) f32 / int8:
  SmolLM2-135M Q8_0 22.2702 / 22.3066 (CPU 22.2643), SmolLM2-1.7B Q8_0 10.7848 / 10.7960 (CPU
  10.7812). `test_vk_ops`: quant_q8 + matvec_q8 against a reference that quantizes the same way
  (rel L2 < 1e-4, 11 more checks); `test_vk_model` part 7: next-token KL divergence from the
  CPU's f32-activation logits within 2x the CPU's own 8-bit path (135M: GPU 2.4e-3, CPU 2.6e-3
  nats; 1.7B: 2.0e-2 / 1.4e-2). Parts 1-6 pin `DAVROS_VK_IDOT=0`.

### 2026-11-12 — GQA attention: split-K (flash-decoding)
- `attn_gqa.comp`: push constants `chunk`, `n_split`, `part_`; with `n_split > 0` the grid is
  (row, KV head, chunk) and each workgroup writes a partial (max m, sum l, unnormalised
  accumulator) per query head; new `attn_reduce.comp` combines them per (row, head).
  `vk_model.c`: partials buffer `[max_rows][nq][32][hd + 2]`; the split targets about 128
  workgroups per dispatch, chunks of at least one 128-position tile, at most 32
  (`DAVROS_VK_ATTN_SPLIT` overrides, 0 = off). `test_vk_model` part 6 runs it (auto split).
- RTX 3070 Ti, SmolLM2-135M Q8_0 (G = 3), attention ms per step, 2 rounds, head / gqa no split
  / gqa split: 1 row ctx 512 1.41-1.54 / 3.18-3.23 / 1.21-1.23; 1 row ctx 2048 4.76-5.02 /
  10.6-11.2 / 1.57; 16 rows ctx 512 2.36-2.46 / 3.48-3.53 / 2.49; 16 rows ctx 2048 7.84-9.66 /
  12.4-12.5 / 7.69-7.95. Correct for splits -1, 0, 2, 3, 7, 8 on SmolLM2-135M F16/Q8_0 and
  1.7B Q8_0 (relative L2 < 1e-3 at position 299).
- Default stays `head` until the A10G/Qwen2.5-7B (G = 7) and serving numbers are in.

### 2026-11-12 — libxtc crash handler next to the fault guard
- `http_server.c` `guard_main`: `xtc_crash_handler_install()` first, then
  `xtc_fault_guard_install()`. The guard's later `sigaction` takes SIGSEGV/SIGBUS/SIGFPE/SIGILL
  (containment in procs); the crash handler keeps SIGABRT, so aborts write the dump
  (backtrace, loops, procs) and still core. A segfault outside a proc still dies without a
  dump: the guard escalates with SIG_DFL instead of chaining (report 02, unchanged). Verified
  with a probe first (`/scratch/davros/aws/crashprobe.c`): proc fault contained with either
  order; thread SIGSEGV dies silently with either; SIGABRT dumps only with the crash handler.
- `davros.device.before_run` injection point (device thread, before each job; the Stage 2
  leftover); `DAVROS_TEST_FAULT=abort` aborts there; `tests/e2e_crash_dump.sh` (status 134,
  banner, backtrace, loops/procs; skips where the guard is off, i.e. sanitizer builds).
- `-rdynamic` (Makefile, CMake `ENABLE_EXPORTS`) so the backtrace names extern functions.

### 2026-11-12 — Stack reclamation on; blocking pool sizes itself
- `runtime/xtc_rt.c`: `xtc_stack_reclaim_enable(0)` (one-page live margin) unless
  `DAVROS_STACK_RECLAIM=0`; the fixed 4-thread blocking pool is gone: libxtc's default is
  max(4, CPUs) threads, growing to 64 when work queues (`DAVROS_BLOCKING_POOL=N` pins it).
  `tests/test_xtc_runtime.c` checks reclaim is on and fires for a fiber that parks after a
  deep call.
- Measured on the EC2 dev host (SmolLM2-135M Q8_0, `--parallel 16`), reclaim on vs off, 3
  rounds each: 200 connections parked mid-request-body 14.4 vs 14.4 kB each (fiber stacks 7.9
  vs 8.0 kB of that); 48 streams parked writing to slow readers, fiber stack RSS 8.9-9.2 vs 9.2
  kB each; c16 tok/s 1095 vs 1110 (within noise). Why no gain: request procs park at shallow
  depth (about 8 kB of stack touched); the deep work (template rendering ~192 KiB, tokenizer)
  runs on the blocking pool and the device thread, by design, so a parked fiber has almost
  nothing above a page to return. Kept on: it bounds the cost of any future deep path on a
  fiber, and it costs nothing measurable.
- Found on the way: under ASan with fake stacks (the default at -O0) libxtc's reclaim never
  fires, because the park takes the stack pointer from a local's address
  (`/tmp/libxtc-reports/16`, probe `reclaim_asan.c`). The test checks the count only when no
  fake stack is in use.

### 2026-11-12 — Serving cost of the request-proc changes (gate, registry, scope, userdata, mctx)
- ec2 c7i.8xlarge, SmolLM2-135M Q8_0, `--parallel 16 --threads 8` (server on CPUs 0-15,
  client on 16-23), `/scratch/davros/prof/load2.py` (64 output tokens, ~32-word prompts; c1: 12
  requests, c16: 64), base = master 0fa63f9 and new interleaved, 3 rounds each, two sets (another
  worker shared the host):
  - items 1, 2, 4, 5 (0ea93ef): c1 253.3 -> 254.6 out tok/s (+0.5 %), c16 866.5 -> 859.7 (-0.8 %);
  - all items (a9ac658): c1 258.7 -> 254.8 (-1.5 %), c16 912.4 -> 909.5 (-0.3 %).
  Round-to-round spread is 2-5 % at c1 and up to 13 % at c16, so no change is measurable. Per
  request the new work is a gate enter/leave (one mutex each), two `xtc_pg` joins/leaves (registry
  mutex), a scope open/close, one `xtc_reg_whereis` per engine lookup (about three per chat
  request) and two `xtc_mctx` allocations instead of `malloc`. That is microseconds against a
  250 ms generation.

### 2026-11-12 — Request buffers in the request proc's `xtc_mctx`, metered
- `request_main` takes `xtc_proc_mctx()`, attaches it to `ApiContext.req_mem` with
  `xtc_res_attach_mctx` (no cap: `mem_bytes = 0`; the body limit bounds each request) and
  registers it with `xtc_proc_recovery_track_mctx`. `req_alloc`/`req_free` put the request
  buffer (`read_request`; grown by alloc + copy, an mctx has no realloc) and the body copy
  (`copy_body`) there. New `/metrics` gauges `davros_request_buffer_bytes` and `_peak`
  (`xtc_res_used`/`xtc_res_high`). libxtc destroys the context at proc exit, so the scope's
  `req_free` calls are the normal path and the context is the backstop.
- `xtc_res_attach_mctx` is per context, but a context attached to a shared accountant counts
  every request proc together: the cap a server could set is server-wide, not per request.
- Kept on `malloc`: `ChatJob` and its `ChatRequest` (the engine frees an orphaned job with
  `free_fn` on the engine proc, after the request proc and its context are gone), the reply
  accumulator and response JSON (built by `jb_*`/`sse_*`, which `realloc`/`free` themselves).
- `test_server_procs`: the faulted request's buffer was charged (high-water >= 8 KiB) and
  `XTC_RES_MEM_BYTES` used is 0 after the faults and after normal requests.

### 2026-11-12 — Request id on the request proc (`xtc_proc_set_userdata`)
- `Conn.id` holds the request's public id (`chatcmpl-…` / `cmpl-…`) once `chat_job_build` made
  it; `request_main` points `xtc_proc_set_userdata` at it first thing (cleared in the at-exit
  hook before the Conn is freed). `req_log()` prefixes a line with the id of the proc it runs
  on; used for "the engine went down and none came back" and "ended before its reply was
  complete (a contained fault or a kill)". `test_server_procs` reads `xtc_proc_userdata` in the
  faulting proc and checks it against the id in the stream.
- Chosen over `xtc_pdict_put`: one pointer, no allocation, survives migration.
- Not in `/debug/procs`: `xtc_proc_info_t` has no userdata (or name or label) field and
  `xtc_inspect_procs` runs off the proc, where `xtc_proc_userdata` reads NULL
  (`src/ptc/proc.c:2085`). Added to report 03's list (a label in `xtc_proc_info_t` would cover
  it).

### 2026-11-12 — Request-proc heap released by an `xtc_scope`
- `request_main` opens an `xtc_scope` around `handle_connection` and defers `request_release`.
  The scope's recovery marker runs it on a contained fault or a kill, before the fd close and
  the at-exit hook (LIFO). What it frees hangs off the heap `Conn`: `recv_buf`, `body` (the
  NUL-terminated copy every handler makes, `copy_body`), `out` (a response being written:
  `send_json_heap`, `/metrics`, `/debug/*`, the final completion JSON, each SSE event), `chat`
  (the `ChatOut`, heap now instead of the stack, with the reply accumulator, the engine message
  being handled and the `ChatJob`). Code that frees one early sets its slot to NULL. The chat
  handler's ten hand-ordered frees on early returns are gone.
- Ownership (engine.h, design §3.4 rows 2/4/8): `ChatOut.job_state` is `CJ_OURS` until
  `engine_admit`, then `CJ_ENGINE` until DONE/REJECTED. `request_release` frees the job only
  when it is ours, or when its DONE/REJECTED is already in the mailbox
  (`xtc_recv_match(match_handback)`, the engine's send succeeded, so it will not free it).
  Otherwise the engine frees it: on the proc's DOWN (`orphaned`), or when the hand-back send
  fails.
- Tests (`tests/test_server_drain.c` renamed `tests/test_server_procs.c`, fault guard on via
  `DAVROS_FAULT_GUARD=1` under ASan): SIGSEGV at the new injection point
  `davros.request.pieces` (the engine holds the job) and at `davros.request.done` (handed back,
  reply text accumulated), and at the last piece with the engine's DONE already unread in the
  mailbox (`match_handback`: the job is the request's again, freed once). All are LSan-clean; with the scope removed, LSan reports 47 KB in
  11 allocations (the request buffer, ChatJob, ChatOut). The engine lets go of the job
  (`in_use` 0) and the server keeps serving.
- Not used: `xtc_proc_recovery_track` (one scope finalizer covers it), `xtc_bracket` (the
  handler is not one acquire/use/release).

### 2026-11-12 — Engine, listener and fence waiter named in the app registry
- `EngineShared.reg` = `xtc_app_registry(app)`. The engine registers itself as "engine" on every
  start, the fence waiter as "gpu-fence" when it is spawned, the listener as "listener", all with
  `xtc_reg_register_mon`; an `xtc_reg_reaper` (static child "reg-reaper", TEMPORARY, first in
  the spec array so it runs before the others register) drops a name when its proc goes DOWN.
  `engine_register_name` takes over a name still held by a dead predecessor: the supervisor's
  restart and the reaper's drop both react to the same DOWN, unordered.
- `engine_lookup` (`xtc_reg_whereis`, any thread; `EngineShared.pid` when no name is
  registered, so an incarnation whose registration failed is still reachable) replaces
  `EngineShared.pid` reads in
  `engine_admit`, `engine_call`, `engine_wait_restart` (still a 2 ms poll: no wait-for-name,
  report 08), the fence waiter's DONE, the request path, `/ready`, `/metrics` mailbox depth and
  the PSI callback. `EngineShared.pid` stays for `/debug/procs` labels (x2-svc's file) and
  tests. A request that arrives while no engine is registered (between a crash and the restart,
  the reaper having dropped the name) waits for the new one with `engine_wait_restart`: before,
  the dead pid stayed published, and the request followed the restart through the DOWN its
  monitor got at once, so the behaviour is the same.
- The reaper is a supervised child, not a plain proc: a proc that never returns kept the
  single-loop app's loop running after the supervisor gave up (the restart-intensity test hung).
  It does not return on the shutdown message; the listener kills it after its drain.
- `test_engine_restart` checks that "engine" names the new pid after a kill and after a fault;
  `test_server_procs` checks "engine" and "listener".

### 2026-11-12 — Request procs drained at shutdown with an `xtc_gate`
- `ApiContext.req_gate` (`xtc_gate_create` in `api_server_start`). The listener enters it for
  each request proc before spawning it (so a proc spawned just before the shutdown message is
  drained too) and the at-exit hook `request_exited` leaves it, so a contained fault or a kill
  counts too. The hook now also frees the heap `Conn` (allocated by
  the listener, replaces `ConnArgs`) and the request buffer, which `Conn.recv_buf` owns.
- On `XTC_APP_SHUTDOWN_MSG` the listener runs `drain_requests`: `xtc_gate_close`, a 0.5 s
  grace, then `xtc_exit_pid` for the procs still reading a request (xtc_pg group
  `davros.requests.reading` in the app registry; nothing in flight), `xtc_gate_drain` up to 28 s
  (`SHUTDOWN_DRAIN_NS - SHUTDOWN_FORCE_NS`, inside `xtc_app_shutdown`'s drain phase so the
  listener returns before it would be force-killed), then kills what is left (group
  `davros.requests`) and waits 1 s more. Before, the listener returned at once and the loop
  stopped when the engine returned; request procs still writing were frozen and freed by
  `xtc_loop_fini` without their at-exit hooks.
- The drain runs on the listener, not in `api_server_stop`: `xtc_gate_drain` also works on a
  plain thread (condvar path, `src/ptc/sync.c:1915-1972`), but the drain has to begin after the
  engine has its shutdown message and end before `xtc_app_shutdown`'s drain deadline, and the
  listener is the static child that sees both.
- `tests/test_server_drain.c` (now `test_server_procs.c`) runs the server with no model (fake exclusive runner,
  `/v1/completions`): a stream parked mid-generation finishes with `[DONE]`, a queued request
  gets 503, an idle connection is closed, `xtc_gate_count` reaches 0; a generation that ignores
  the cancel is killed at a 1 s test deadline (`ApiContext.request_drain_ns`). libxtc gap:
  `xtc_net_listen` refuses port 0 (`src/io/io_net.c:448`), so the test tries fixed ports.

### 2026-11-12 — GPU step completion through `xtc_accel_wait_fence`
- libxtc built `--with-accel=auto` on Linux (Makefile `XTC_CONF`, CMake). `gpu/vk`: exportable
  SYNC_FD fence (`VK_KHR_external_fence_fd`), `vk_submit_async` / `vk_submit_collect`;
  `vk_model_forward_begin` / `_end`; `batch_core_iterate_async` / `batch_core_complete` /
  `batch_core_pending` / `batch_core_gpu`. Engine: the device thread submits the step and
  returns; `on_device_done` hands the fd to a `gpu-fence` proc (spawned per incarnation,
  monitored, scheduling class of the engine) that parks in `xtc_accel_wait_fence` and sends
  `ENGINE_FENCE_DONE`; the engine then submits `batch_core_complete` to the device thread.
  The engine owns the fd. Restart: the waiter is not linked to the engine, reports to
  `sh->pid`; a new engine re-monitors it (dead -> immediate DOWN -> a new waiter on the same
  fd), `dev_idle` is false while a fence is pending; a due collect is dropped and
  `batch_core_reset` discards the step. Fallbacks: no accel in libxtc (NOSYS probe), no fence
  export, `DAVROS_VK_NO_FENCE_FD=1`, or no waiter: the old synchronous wait.
- `/debug/procs` role `gpu-fence`; `/metrics` `davros_gpu_fence_waits_total`; injection point
  `davros.engine.fence_sent` (`DAVROS_TEST_FAULT=fence`); `tests/e2e_engine_restart.sh` takes
  `E2E_SERVER_ARGS` and `E2E_TEST_FAULT`. `DAVROS_FENCE_TRACE=1` prints per-hop latencies.
- RTX 3070 Ti, SmolLM2-1.7B Q8_0, 3 interleaved rounds of 256 tokens: c1 fence 102.7 / 100.6 /
  102.7 vs device-thread wait 104.9 / 102.6 / 107.0 tok/s (-2.6%); c4 186.6 / 200.5 / 199.8 vs
  198.3 / 193.6 / 195.0 (same within noise). Where the c1 time goes (DAVROS_FENCE_TRACE, 512
  steps): GPU 8.75 ms per step; device-thread DONE -> engine 29 us; fence signal -> waiter ->
  engine 4 us; engine -> collect submitted 4 us; collect on the device thread 142 us (43 us to
  wake the device thread from its condition variable, 76 us copying logits and sampling, the
  rest the DONE back). Before, the collect work ran right after the device thread's own wait
  with no second hand-off.
- Then pipelined (same day, `device_run_core_next`): one device job per step collects the
  step whose fence signalled and submits the next, so there is one hand-off to the device
  thread per step again. `add_pending_to_core`, `submit_next`; `step_seconds` observed at the
  fence (device job + GPU time). Interleaved, 6 rounds each (two runs of 3): c1 fence 108.9
  (104.0-111.6) vs device-thread wait 106.8 (102.0-110.5) tok/s; c4 196.7 (190.6-205.6) vs
  198.1 (191.6-203.9). Same within noise.
- Makefile: test binaries are compiled as C and linked with `$(CXX)`; Ubuntu clang 18 did not
  link clang's UBSan C++ runtime with `clang -lstdc++` (16 tests failed to link on the EC2
  dev host). `tests/test_vk_model.c`: helpers inside the Vulkan guard (unused-function
  warnings without VULKAN=1). Two `BatchCoreOptions` initialisers name the new field.

### 2026-11-12 — GQA-grouped attention kernel kept as `--gpu-attention gqa`
- Owner direction: keep the GQA-grouped kernel that was reverted on 2026-11-11 for being slower,
  so it can be improved. `src/gpu/shaders/attn_gqa.comp` (one workgroup per (row, KV head); G =
  nq/nk as spec constant 1, at most 8), `vk_model_set_attention`/`vk_model_attention`,
  `DAVROS_VK_ATTN=gqa`, `--gpu-attention`, `/v1/config` `features.device.attention`.
  `test_vk_model` part 6 checks it against the CPU over 300 positions.
- RTX 3070 Ti, SmolLM2-135M Q8_0 (G = 3), attention ms per step, head vs gqa: 1 row ctx 512
  0.89 vs 1.84, ctx 2048 2.94 vs 6.44; 16 rows ctx 512 1.54 vs 2.27, ctx 2048 5.39 vs 7.50.
  With a run-time G (before the spec constant) gqa was 2.45 / 8.21 / 2.91 / 9.85.

### 2026-11-12 — A10G serving report; matvec reduces through shared memory; version stamp
- `docs/reports/serve-gpu-a10g-2026-11-12.md`, data in
  `benchmark_results/serve_2026-11-12-a10g/` (g5.2xlarge, terminated with its key pair and
  security group the same day).
- `matvec.comp`: per-thread partials in shared memory, summed by one thread per (weight row,
  input row); `vk_model.c` rows-per-workgroup no longer depends on the subgroup size.
  `test_vk_ops` 49/49 and `test_vk_model` 43/43 on arnold's UHD 630 (was 31/49 and 12/16)
  and GTX 1050 Ti (NVK).
- Makefile: `build/.version` (rewritten when `git describe` changes) is a prerequisite of
  `build/cli/main.o`.

### 2026-11-11 — Top-p sorts only the nucleus prefix
- `sampling/top_p.c`: halve a probability threshold from the max until the candidates at or
  above it hold top_p + 1e-3; partition them to the front and sort only those (the first m
  of the full order); fall back to the full sort if the float running sum misses top_p, or
  when more than a quarter of the candidates pass (flat distributions). Comparator ties break
  on token id (a total order; glibc's qsort was stable, musl's and the BSDs' are not).
- Real logits (SmolLM2-1.7B, T=0.7): 40k of 49k candidates within 20 nats, nucleus 2-84.
- `tests/test_sampling.c` `test_top_p_matches_full_sort` (1200 draws vs an independent full
  sort); `/scratch/davros/prof/topp_prop.c` 12000 draws old vs new, 0 mismatches.
- `tests/test_vk_model.c` part 5: 300 positions in 32-row steps (three attention tiles).
- Tried and reverted: GQA-grouped attention (one workgroup per KV head, K/V loaded once per
  group): fewer workgroups per row (nk = 4 on Qwen2.5-7B) made it 4x slower at one sequence.

### 2026-11-11 — Vulkan decode: matvec occupancy, logits readback
- `matvec.comp`: RPW (8) weight rows per 256-thread workgroup, LOCAL/RPW threads per row,
  partials meet in shared memory (was: one subgroup per two rows). `vk_model_forward`: the
  classifier writes device memory, one copy to a host-cached buffer (`VK_BUF_READBACK`); the
  staging buffer is host-cached too. Before, the classifier wrote host-visible uncached memory
  over PCIe and the host read it back write-combined (Qwen2.5 152k vocab: 3.7 ms GPU + 56 ms
  host per 16-row step).
- A10G, ctx 512, decode tok/s at 1/4/16 sequences: SmolLM2-1.7B Q8_0 115/211/315 ->
  139/317/493; Qwen2.5-7B Q8_0 39/69/123 -> 43/104/216. llama.cpp Vulkan (7d7f028, same GPU,
  llama-batched-bench S_TG at npp 512): 162/536/711 and 60/192/230.
- `tools/bench_serve.py --gpu`: davros `--device vulkan`, llama-server `-ngl 99`; davros now
  gets `--ctx-size` = `--ctx` like llama-server's per-slot context.

### 2026-11-11 — One exact F16 converter (`core/f16.h`)
- `include/core/f16.h` `tn_f16_to_f32`; the private converters in `core/gguf_loader.c`,
  `core/lora_load.c`, `math/{matmul_f16,batched_matmul_f16,matmul_q8_0,matmul_q5_0,
  matmul_q5_1,matmul_q5k,matmul_q2_0,matmul_q2_0_vnni}.c` call it. `tests/test_f16.c`.
- Verified: GPU vs CPU logits on Qwen2.5-0.5B Q8_0 1.5e-2 -> 6e-6 relative L2 (A10G);
  Qwen2.5-0.5B Q8_0 CPU perplexity 19.8971 before and after (default path was exact).

### 2026-11-11 — Vulkan: cooperative-matrix matmul
- `src/gpu/shaders/matmul_cm.comp` (16x16x16 f16 -> f32 subgroup matrices; shapes by spec
  constants: 64x128 tiles for prefill, 16x64 for decode batches of 5..64 rows), enabled by
  `vk_open` when the device lists that configuration with subgroups of 32
  (`vk_has_coopmat`, `DAVROS_VK_NO_COOPMAT=1` turns it off). Built without spirv-opt
  (llama.cpp issue 10734). `vk_pipe_new` takes up to 8 spec constants.
- `tests/test_vk_ops.c`: matvec, tiled matmul and both coopmat shapes against a CPU reference
  for F32/F16/Q8_0 weights, partial tiles, plain and accumulating (49 on llvmpipe, 109 on
  the RTX 3070 Ti).
- RTX 3070 Ti, SmolLM2-1.7B Q8_0: 16-sequence decode 270 -> 377 tok/s, 128-row prefill
  900 -> 2250 tok/s.

### 2026-11-11 — Vulkan backend (`--device vulkan`)
- New: `include/gpu/{vk,vk_model}.h`, `src/gpu/{vk,vk_model}.c`, `src/gpu/shaders/*.comp`
  (matvec, matmul, rmsnorm, rope, kv_store, attn, silu_mul, add; `common.glsl`),
  `tools/spv_to_c.py`, `tests/test_vk_model.c`. Makefile `VULKAN=1` (`GLSLC`, `VK_HEADERS`,
  `VK_LOADER`), CMake `-DDAVROS_VULKAN=ON`; without them the gpu sources compile as stubs.
- `engine/batch_core`: `BatchCoreOptions.gpu`, a slot index per row, the GPU forward in
  `step()`, no host KV commits and no prompt store on the GPU. `api/http_server`
  `start_parallel` builds the batch core even at `--parallel 1` on a GPU. `cli/main.c` opens
  the device, sizes the per-slot context to device memory, uploads the model, frees it after
  the server stops. `--device`, `--list-devices` (args, help, `davros_config.c`),
  `/v1/config` `features.device`. `tests/e2e_parallel.sh` takes `E2E_PARALLEL_ARGS`.
- `DAVROS_VK_PROFILE=1`: GPU timestamps per dispatch (`vk_model_profile_report`).
- Verified: `test_vk_model` 33/33 on llvmpipe (werk, floki), Intel Iris Xe and RTX 3070 Ti
  (floki) for SmolLM2-135M Q8_0/F16 and 1.7B Q8_0 (relative L2 < 3e-5, same argmax, 16 greedy
  tokens identical); `E2E_PARALLEL_ARGS="--device vulkan" tests/e2e_parallel.sh
  models/smollm2.gguf` 6/6 on llvmpipe (GPU text identical to the CPU server's).
- RTX 3070 Ti, SmolLM2-1.7B Q8_0, ctx 512: decode 110 tok/s (1 sequence), 270 tok/s (16);
  llama.cpp Vulkan (7d7f028) on the same GPU: tg128 145 tok/s, 16 sequences 651 tok/s, pp512
  6554 tok/s against davros's 900.

### 2026-11-10 — Jinja engine rewritten against Jinja2; corpus test; chat_template_render()
- `src/tokenizer/chat_template.cpp` rewritten (limits from SECTION 0 kept and extended:
  steps 100k, work bytes 128 MiB, nested-value limit that also forbids cycles, scope arena
  released per loop iteration). `include/tokenizer/chat_template.h`: supported-syntax list,
  `ChatTemplateInput` and `chat_template_render()` (messages/tools/extra as JSON, sanitizer
  hook, fixed clock, error buffer). `chat_template_apply()` keeps its signature and prints
  `[chat-template] line N: ...` on failure.
- Corpus: `tests/assets/chat_templates/` (75 templates from llama.cpp 7d7f028, MIT, plus
  Jinja2 3.1.6 expected output), `tools/chat_template_reference.py`,
  `tests/test_chat_template_corpus.c`. Score: 72/72 basic, 72/72 content parts, 69/69 tools
  (of 75; the rest raise in Jinja2 too). Before: 19/75 identical, 46/75 kept the text.
- SmolLM2 f16/Q8_0: rendered prompt and token ids byte-identical before/after.

### 2026-11-10 — Chat-template render limits (security)
- `src/tokenizer/chat_template.cpp`: SECTION 0 limits (AST height 128, eval/exec frames 128,
  500k steps, 256 MiB work bytes, 64 MiB per string, value nesting 64, `range()` 65 536 items),
  overflow-checked integer arithmetic, KMP substring search, table-based strip, by-reference
  reads (`eval_ref`). Corpus output byte-identical before/after (75 templates, 4 messages and
  64×64 KiB messages).
- Tests: four new cases in `tests/test_chat_template.c`.

### 2026-11-10 — Chunked prefill in generate_ex
- `transformer/generate.c`: `prefill_chunked` feeds prompt rows 128 at a time to
  `transformer_forward_multi_ex` (logits only for the last prompt row) when the model supports
  the batched forward; falls back to token by token otherwise or on any error. Found by the
  AWS baseline (TTFT 17.9 s for 512 tokens on SmolLM2-1.7B with `--parallel 1`, 3.1 s with the
  batch core). `tests/test_prefill_chunked.c`: text equal to the token-by-token path (short,
  one chunk boundary, several chunks; greedy and seeded; f16 and Q8_0). Measured on werk:
  500-token prompt 3.1 s → 0.5 s (8 threads, Q8_0, wall clock minus load).

### 2026-11-10 — The engine under deterministic simulation (ROADMAP Stage 2.5)
- `tests/dst/engine.c`: the real `engine.c` under libxtc's single-thread deterministic
  scheduler (`xtc_sim_exec_run`, 3 loops) with a simulated device proc (`EngineDeviceOps`),
  seeded request scripts (wait, cancel, exit early, read late with a 4-message mailbox),
  seeded engine kills; invariants I1-I6 (one answer per live request; early leavers freed
  once; units/queue back to 0; FIFO starts; restarts == kills; nothing runs after its
  answer); replay check on a sample of seeds.
- `engine.c`: `EngineDeviceOps` seam; planted bugs `DAVROS_DST_BUG(1..4)` (0 outside a DST
  build); `engine_admit()` + `EngineShared.inbox` (the bug the sweep found).
- Build: `make check-dst [DST_SEEDS=n]`, `make check-dst-bugs` (each planted bug must fail
  the sweep), sim libxtc in `build-dst/`; CMake `-DDAVROS_DST=ON` → ctest `dst_engine`; CI.
- Measured: 3000 seeds, 3000 distinct schedules, about 1 s per 1000 seeds; planted bugs 1-4
  caught at seeds 2, 1, 1 and 3.

### 2026-11-10 — POST /tokenize, /detokenize (ROADMAP Stage 3.0)
- New `api/tokenize_endpoint.{h,c}` (vLLM shapes; BOS per `add_bos_token`; ids range-checked;
  each piece decoded on its own so a mid-text BOS keeps its space); `json_field_int_list`;
  routes run on the blocking pool; OpenAPI entries.
- Tests: `tests/test_tokenize_endpoint.c` (round trips incl. UTF-8, control chars and a
  special-token string; BOS rule; 400 cases).

### 2026-11-10 — Per-request seeds (ROADMAP Stage 1.7); exact integer parsing
- `sampling/rng`: `rng_fresh_seed`, `rng_seed_from_string` (SplitMix64; seeds < 2^53).
  `gen_session`, `best_of`, `reasoning_generate` use `rng_fresh_seed` instead of `time(NULL)`.
  Server: seed from the request id when none is given; `X-Davros-Seed` on 200 responses.
  `json_parse`: `parse_integer` (strtoll) for `seed`, `parse_int` (clamped) for int fields.
- Tests: `test_api_server json_parse_integers`; `e2e_completions.sh` seed check (9/9).

### 2026-11-10 — Serving metrics (ROADMAP Stage 2.4)
- New `core/hist.{h,c}`: fixed-bucket atomic histogram with Prometheus rendering (vLLM's
  bucket bounds, extended down for CPU latencies). `api/metrics`: request histograms and
  counters (`metrics_record_generation/itl/rejection`, `metrics_render_serving`). Request
  procs time arrival, start, first and last token (`chat_out_timing`). Engine:
  `step_seconds`/`step_rows` per batched step (`batch_core_last_rows`). `/metrics` adds
  engine mailbox depth/peak (`xtc_proc_mailbox_stats`); body on the heap (64 KiB).
- Tests: `test_metrics` (bucket semantics, serving block, truncation); `e2e_completions.sh`
  metric counts; 80 requests from vLLM's request functions: 80 TTFT/e2e samples, 2480 ITL
  samples (= 80 x 31), queue/step/token histograms populated, prefix hits 1068/2300 tokens.

### 2026-11-10 — POST /v1/completions (ROADMAP Stage 3.0, first part)
- `api/http_server.c`: `ChatJob.completions`; `completion_prompt` (string or one-string
  array); `raw_prompt` generation (no template, no chat stops); `completion_json` /
  `sse_event` for `text_completion` bodies and chunks (finish chunk + usage chunk with no
  choices + `[DONE]`); `echo`/`suffix` refused; ids `cmpl-…`. OpenAPI entry; CI step.
- Tests: `tests/e2e_completions.sh` (7 checks); vLLM's `endpoint_request_func.py` driven by
  `/scratch/davros/benchclient/vllm_client_check.py`: openai and openai-chat 40/40 each at
  concurrency 8 with `--parallel 4`.

### 2026-11-10 — Refuse unsupported chat request fields (ROADMAP Stage 1.6)
- `api/json_parse.c` records the first known-but-unsupported field in
  `ChatRequest.unsupported` (`n` > 1, `logprobs`, `top_logprobs`, `tools`/`functions`,
  `tool_choice`/`function_call` other than none/auto, `logit_bias`, `response_format` not
  text/json_object, `stream_options` keys other than `include_usage`); `http_server.c`
  answers 400 `invalid_request_error`/`unsupported_parameter` with `param`. OpenAPI and
  WEBUI_GUIDE list them. Test: `test_api_server` `json_parse_unsupported_fields` (11 refused,
  13 accepted forms).

### 2026-11-10 — libxtc P3: engine restart, fault containment, hang and stall watchdogs
- `engine/engine.c`: tables in `EngineShared.state`; `begin_recovery`/`finish_recovery`;
  critical sections; injection point `davros.engine.device_done`; hang watchdog
  (`step_timeout_s`, `on_hang`); `engine_wait_restart`, `engine_shared_fini`.
  `engine/device_worker.c`: atomic owner + `device_worker_set_owner`. `engine/batch_core.c`:
  `batch_core_reset`.
- `api/http_server.c`: TRANSIENT children, fault guard proc (+ signal-stack restore), stall
  budget + `davros_loop_stalls_total`, `davros_engine_restarts_total`, app-failure exit,
  request procs track fd + at-exit connection count, listener counts via the atomic,
  `engine_restarted`/`retryable` errors, `Retry-After` on 503, `GET /ready`,
  `DAVROS_TEST_FAULT`; `api_server_stop` frees caches and settings. `--step-timeout` (args,
  schema, `/v1/config`). Env booleans accept 1/0. `main` exits 1 when the app failed.
- Tests: `tests/test_engine_restart.c` (kill, contained fault, request-proc fault, intensity,
  hang), `tests/e2e_engine_restart.sh` (in CI), `test_davros_config` env booleans,
  `test_openapi` `/ready`.

### 2026-11-10 — GGUF reader: refuse crafted files; pass load errors through
- `core/gguf_reader.c`: refuses arrays of arrays, tensor sizes that overflow `size_t`
  (`tn_size_mul_overflow`), `n_dims > 4`, GGUF v1, and tensor data not aligned for its type
  (`gguf_type_align`). Malformed-file returns are `TN_ERR_INVALID_WEIGHTS` (were
  `TN_ERR_INVALID_ARGS`). `cli/model_load.c` returns its callees' error codes; `cli/main.c` routes a
  `FUGG` magic to the GGUF reader. `core/platform.h`: `_MSC_VER` tested before C11 for
  `TN_THREAD_LOCAL`. `lut_mm_avx512bw` returns `int` (-1 on workspace allocation failure).
- Tests: `test_gguf_header.c` +6 cases, `test_ternary_lut_avx512bw.c` +1.
- Verified: see the `fix(loader)` commit bodies (gcc and clang release/test/debug, golden,
  `golden_regression` 26/26; 21/21 local GGUFs still parse).

### 2026-11-10 — Portability audit Phase 0 leftovers (0.3–0.6, 0.8, 0.9)
- `core/gguf_reader.{h,c}`: little-endian byte assembly for every header field; magic compared as
  bytes (`gguf_magic_ok`, also `cli/main.c`'s format sniff); big-endian files ("FUGG" magic or a
  byte-swapped version) and big-endian hosts (`tn_big_endian_host_error`, checked first in
  `main()`) refused with a message; `general.alignment` honoured (`GGUFHeader.alignment`); scalar
  metadata reads bounds-checked; a file with no tensors needs no padding (llama.cpp vocab
  GGUFs: 0/19 → 19/19 parse). `GGUF_MAGIC` replaced by `GGUF_DEFAULT_ALIGNMENT`.
  New `tests/test_gguf_header.c`.
- `core/gguf_quant.c`: IQ2_XXS grid indices read as bytes (no `aux8` view of `aux32`); new
  bit-exact test against llama.cpp's `dequantize_row_{iq2_xxs,iq3_xxs,iq1_s}`.
- `core/platform.h`: `TN_THREAD_LOCAL`, `TN_PREFETCH_T2`; prefetch macros are no-ops without
  GCC/Clang. `tokenizer_decode.c` uses `TN_THREAD_LOCAL`; ARM ternary kernels use
  `TN_PREFETCH_T2` (same locality 1 as before); `__builtin_memcpy` → `memcpy`
  (`parallel_matmul.c`), `__builtin_sqrtf` → `sqrtf` (vision). LUT AVX-512BW kernel allocates with
  `tn_aligned_alloc`. `mapped_file.c` drops `MADV_ZERO_WIRED_PAGES`. Three unused-variable
  warnings on non-x86 builds silenced (`calibration.c`, `simd_dispatch.c`, `parallel_matmul.c`).
- Verified (werk, Xeon 8375C): gcc and clang `make release/test/debug`; golden "Paris";
  `golden_regression` 26/26. x86 gcc objects of every kernel file disassemble identically to
  `3bd65cd`; A/B tok/s (6 interleaved rounds, 128 tokens, 8 threads on CPUs 16–23): f16
  225.4 → 222.0 (−1.5 %, sd 2.6/4.7), Q8_0 148.3 → 150.1 (+1.2 %, sd 2.8/1.6), i.e. noise.
  aarch64 cross build (gcc 16.2, `-march=armv8.2-a+dotprod`, libxtc with `--host`) builds without
  warnings; golden prompt under `qemu-aarch64 -cpu max` prints "Paris". s390x cross build
  (gcc 15.3) exits 1 with "davros does not support big-endian hosts yet".

### 2026-11-10 — Loader review fixes (branch s1-loader)
- Buffer bounds exported: `QWEN3MOE_MAX_*` (`include/transformer/qwen3moe_attention.h`),
  `Q35_MAX_*` (`include/transformer/qwen35_attention.h`), `MOE_MAX_EXPERTS`
  (`include/core/moe_config.h`, used by `moe_router.c`, `moe_ffn.c`, `moe_config.c`).
- `moe_config_from_gguf()`: `wide_head_shape_check()` (generic wide-head path and qwen3moe),
  `qwen35_shape_check()`, `moe_shape_check()` (expert count/top-k/widths, MLA widths vs
  `hidden_dim`, `dim`, `dim/n_heads`). `config_from_gguf()` refuses `head_count_kv` that is 0 or
  does not divide `head_count`. `weights_from_gguf()` returns `moe_config_from_gguf` errors.
- MoE: gate/up expert type mismatch refused (`expert_gate_up_types_ok()`); `moe_ffn.c`
  `expert_w13_type()` per layer for the batched Q4_K branch, pre-quantize and prefetch.
- Tables: `tensor_table_ok()` / `tensor_decode_f32()` accept `token_embd`/`output` with rows >=
  `vocab_size` in the generic loader and `load_bf16_embedding_and_output()`.
- `q2_0_size(hdr, t, align, &out)` (`core/gguf_reader.c`): overflow-checked; returns -1, which
  `gguf_read_header` reports as a size overflow.
- Tests: `test_gguf_loader_checks.c` (wide-head, qwen35, MoE/MLA limits; bad KV head count;
  padded tables; V2-Lite legacy header accepted), `test_gguf_loader_qwen3moe.c` (gate/up
  mismatch, per-layer type, down type, padded tables), `test_gguf_q2_0_layout.c` (overflow).

### 2026-11-10 — Loader checks (branch s1-loader)
- Q2_0 layout detection: `GGUFTensor.q2_0_group`, `q2_0_size()` in `core/gguf_reader.c`,
  `gguf_dequant_q2_0_g64()`; qwen35 refuses the 64 layout. Test `test_gguf_q2_0_layout`.
- Shape checks: `tensor_shape_ok()` / `tensor_elems_ok()` / `tensor_has_data()` in
  `core/gguf_loader.c`, applied in `LOAD_PROJ`, `load_proj_typed`, `norm_to_f32`, `tensor_to_f32`,
  the DS2/Q3MOE projection macros, embeddings/output and expert stacks. Unused-tensor report:
  every lookup goes through `loader_find_tensor()` (file-static bitmap during
  `weights_from_gguf()`); `weights_gguf_last_unused_count()` for tests. Test
  `test_gguf_loader_checks`.
- Architecture allow-list: `gguf_arch_check()` (`k_supported_archs`, `k_refused_archs`) called
  first in `config_from_gguf()`; returns `TN_ERR_UNSUPPORTED`.
- MoE expert dequant: `gguf_dequant()` type dispatch (`core/gguf_quant.c`) used by
  `dequant_expert_weight()`; expert stacks of a type without a size are refused at load.
- Head width: `moe_config_from_gguf()` reads `key_length`/`value_length`/`rope.dimension_count`
  for every generic-path arch (`arch_uses_generic_loader()`); wide heads use the qwen3moe
  attention (QK-norm now optional there).
- Q8_0/Q5_0/Q5_1 zero-copy in `LOAD_PROJ` (`WEIGHT_TYPE_Q8_0/Q5_0/Q5_1`, n_inner % 32 == 0).
  A/B on werk, SmolLM2-135M Q8_0, `taskset -c 16-23 --threads 8 --max-tokens 128 --ignore-eos`,
  8 interleaved rounds each vs master 3bd65cd: 140.0 ± 2.5 -> 272.3 ± 6.5 tok/s; max RSS
  696 -> 308 MiB. Greedy text identical for ~45 tokens, then diverges (Q8_0 activations).

### 2026-11-10 — Tokenizer review fixes: malformed UTF-8, early overflow, `<unk>`
- `tokenizer_encode.c`: BPE pre-tokens are decoded and re-encoded (U+FFFD per malformed byte)
  before the byte map (`put_pretoken`); `encode_fragment` refuses a fragment that cannot fit
  (`kept_bytes` / `max_token_len` > room left), BPE/WPM loops stop at the first overflow, a
  discarded WordPiece word drops its overflow too; `grow()` uses `tn_size_mul_overflow`.
  `tokenizer_index`: `merge_partial` (a merge whose result is no token disables the bound).
- `tokenizer_gguf.c`: token type UNKNOWN is a special, marked control.
- Tests: `test_tokenizer_types` (malformed UTF-8, every cap on SPM and BPE texts, 4 MiB with
  cap 16 under 1 s, `<unk>`, WordPiece cap with `[UNK]`), `test_tokenizer_vocab` (malformed
  strings with llama.cpp ids for SmolLM2, llama-bpe, gemma-4).
- Measured (werk, one core): reviewer's fuzz vs llama.cpp, 0 diffs on 3,000 invalid-UTF-8
  strings each for SmolLM2, llama-bpe, gemma-4, llama-spm, phi-3, bert-bge and on 3,000 valid
  strings for 13 vocabs (llama-spm was 712). 8 MiB, cap 4096: 0.04 s, +8 MB for SPM, BPE and
  gemma-4 (branch head 2.5-3.4 s, 450-740 MB; master 0.1-0.9 s); bert-bge 0.27 s (master 0.21 s).
  100 KB encode speed unchanged within 3 % (SmolLM2 9.3 ms, Llama 3 5.5 ms, Llama 2 26.4 ms,
  Gemma 4 17.6 ms), same ids.

### 2026-11-10 — Tokenizers match llama.cpp: SPM, WordPiece, Gemma 4, all test pre-tokenizers
- New: `tokenizer/unicode.{h,c}` + generated `unicode_tables.inc` (`tools/gen_unicode_tables.py`;
  category flags, simple lowercase and NFD first code point, equal table by table to
  llama.cpp@7d7f028 `unicode-data.cpp`), `tokenizer/tokenizer_index.{h,c}` (open-addressing
  token-text and merge-pair hash maps, byte-token ids, specials bucketed by first byte).
- `tokenizer_encode.c`: GGUF vocabularies dispatch on `Tokenizer.vocab_type` to ports of
  llama.cpp's SPM, BPE and WPM sessions (heap of bigrams, same tie order); legacy `.bin`
  tokenizers keep the old path. Phi-3 added tokens strip following whitespace (llama.cpp's
  RSTRIP by `general.name`).
- `pretokenize.c`: llama.cpp's flag table instead of hand-picked ranges; pipelines for
  falcon, qwen35, deepseek-llm, deepseek-coder and the newline split (gemma4); starcoder,
  refact, command-r, mellum2 map to the smollm pipeline; a name table with llama.cpp's per-name
  options (`ignore_merges`, default `add_bos`); `pretok_lookup()` flags unknown names, which the
  loader logs.
- `tokenizer_gguf.c`: vocab type from `tokenizer.ggml.model` (`gemma4` is BPE), merge-rank table
  replaces merge scores, `add_space_prefix`, WordPiece normalizer keys, `unknown_token_id`;
  Gemma 4 forces BOS as llama.cpp. `tokenizer_decode.c`: U+2581 → space for SentencePiece-style
  vocabularies; `<0xHH>` only for exactly 6-byte pieces.
- Tests: `test_tokenizer_vocab` (llama.cpp's 15 test vocabularies; skipped without
  `DAVROS_VOCAB_DIR`), `test_tokenizer_types` (synthetic SPM/WPM/gemma4/gpt2 GGUFs, round trips),
  `test_unicode`; `test_pretokenize` covers the new pipelines.
- Scores, encode (decode): every vocab 46/46 (qwen35 50/50); decode 46/46 except bert-bge 3/46
  (WordPiece detokenization is lossy; llama.cpp round-trips 4/46). Before: llama-spm, phi-3,
  bert-bge 1/46, gemma-4 12/46, command-r/deepseek-*/starcoder/refact 41/46, falcon and
  llama-bpe 45/46, qwen35 45/50. Also identical to `llama-tokenize` on a 100 KB English text and
  a 54 KB random mixed-script text for all 18 test vocabularies with merges or scores, and for
  SmolLM2.
- Speed (102 KB text, one core, werk Xeon 8375C, 6 interleaved rounds, best of 5 each): SmolLM2
  53.7 → 9.5 ms, Llama 3 176.0 → 5.7 ms, Qwen2 192.9 → 10.2 ms, GPT-2 46.5 → 9.2 ms; load
  28 → 19 ms (SmolLM2), 123 → 84 ms (Llama 3).
- Verified: `make release/test/debug` gcc 14.4 and clang 21.1, no warnings, 93 test binaries;
  `test_tokenizer_vocab` with fixtures under ASan (gcc and clang); a 36k-string random-byte fuzz
  over 12 vocabularies under ASan/UBSan; golden "Paris" (f16 and Q8_0); `golden_regression`
  26/26.

### 2026-11-09 — libxtc P1/P2: server on fibers, engine proc, device worker
- New: `api/conn_io.{h,c}` (fiber-aware read/write with deadlines), `engine/engine.{h,c}`
  (admission, cancel, delivery), `engine/batch_core.{h,c}` (threadless port of
  `api/batch_scheduler.c`), `engine/device_worker.{h,c}` (compute thread),
  `tests/test_engine.c` (from `test_batch_scheduler.c`, `test_gen_queue.c`, `test_cancel.c`),
  `tests/e2e_server_io.sh`. Removed: `api/gen_queue`, `api/cancel`, `api/batch_scheduler`.
- `api/http_server.c` rewritten around a `Conn` (fd + deadline): listener proc, one request proc
  per connection, chat via engine messages, blocking work on `xtc_blocking_run`.
  `sse_stream`/`static_assets` gained `_dl` writers. `ApiContext.running` is atomic.
- Flags `--client-timeout`, `--max-connections` (args, schema, `/v1/config`, help, docs);
  `/metrics` gains `davros_connections`. CI runs `test_engine` with the Q8_0 model and
  `e2e_server_io.sh`.
- Verified (werk, gcc 14.4 + clang 21.1): `make release/test/debug` both compilers, no
  warnings; `make test-tsan` (non-fiber tests); `make dist` (ldd unchanged); CMake + ctest
  90/90; installer 12/12; golden "Paris"; `golden_regression` 26/26; `e2e_parallel`,
  `e2e_api_concurrency`, `e2e_json_mode`, `e2e_prompt_cache`, `e2e_server_io` pass;
  `test_engine` 30/30 with f16 and Q8_0 (gcc and clang ASan). Throughput A/B vs `e312a93`
  at `--parallel 4`: +0.4% ± 1.5% (noise); device hand-off 0.27% of busy time.

### 2026-11-08 — Rename Project Zero → davros (fork)
- Files: `src/config/pz_config.c` → `davros_config.c` (+ header, test), wordmark
  `docs/design/brand/davros-wordmark.txt`; deleted `cli/program_name.{c,h}`,
  `tests/test_program_name.c`, the green wordmark PNG, CODEOWNERS, FUNDING.yml. ~190 tracked text
  files rewritten (identifiers, env vars, paths, metrics, prose); webui bundle regenerated.
- Update/installer default to Codeberg (`UPDATE_DEFAULT_API_BASE`, `DAVROS_INSTALL_WEB`);
  `release_links` Forgejo layout + tests.
- Verified (werk, Xeon 8375C, gcc 14.4 + clang 21.1): `make release/test/debug` both compilers,
  `make test-tsan` (under `setarch -R`), `make dist` (no dynamic libstdc++/libgcc), CMake build +
  ctest 91/91, `tools/test_install.sh` 12/12, golden "Paris", `golden_regression.sh` 26/26,
  `e2e_parallel`/`e2e_api_concurrency`/`e2e_json_mode`/`e2e_prompt_cache` pass. No tok/s A/B:
  the host was at load 60–180 from other jobs; the rename touches no kernel.

### 2026-10-22 — Parallel serving: `--parallel N` (Phase 23 stage 2b, step 2)
- New `api/batch_scheduler.{h,c}`; `transformer_forward_multi_ex` (logits row mask) +
  `transformer_forward_multi_supported`; GenSession `prepare/start`, `input_rows`, `needs_logits`;
  `run_state_kv_release` + `tn_mem_release`; `kv_strategy_bytes_per_token/budget_tokens`; GenQueue
  units/capacity; multi-entry cancel registry + shutdown; server start/stop (drain), `/v1/config
  features.parallel`, `/metrics` slot gauges, `pz config` `parallel`/`parallel-batch` (saveable from
  Settings → Server defaults). Fixes: stream write failure, shutdown use-after-free, best-of-max range.
- Tests: `test_batch_scheduler` (model-backed, TSan), `test_gen_queue` units, `test_cancel`
  concurrency, `test_api_info`, `tests/e2e_parallel.sh` (7 checks).

### 2026-10-22 — GenSession: generation as a step-wise state machine (Phase 23 stage 2b, step 1)
- `transformer/gen_session.{h,c}` (begin/input/consume/end) holds everything `generate_ex()`
  did; `generate_ex()` is now a 6-line driver loop, so the coming parallel API scheduler runs the
  same prompt, sampling, stop and stats code. Chat stops moved out of the shared Tokenizer
  (`tokenizer_chat_stops_new`, `tokenizer_is_eog(tok, id, stops)`, `FSMState.chat_stops`); prompt
  encode-failure message now says the prompt doesn't fit the context. Output byte-identical to the
  previous binary on 12 cases (greedy, seeded sampling, JSON, stops, raw, penalties, system prompt).

### 2026-10-22 — README: two unsourced claims checked against history and re-measured
- Dense claim "+32%/+4%/+15%" traced to the first 2026-06-21 SmolLM2-135M sweep (superseded by
  README's own best-of-3 table: +8/+2/−5/−4%). Re-measured same-host today (4-vCPU Xeon, best of 3,
  300 tok, fixed length): PZ vs llama.cpp +13/+18/+5/−3% at T=1..4 — shape confirmed, numbers
  replaced; raw logs `benchmark_results/h2h_smollm2_135m_2026-10-22/`.
- RAM table traced to the initial commit and PERFORMANCE_CEILING_REPORT §A1 (early build, i5);
  not testable here, kept and labelled with source/date.

### 2026-10-22 — Guided setup for non-technical users (Decision A)
- `pz_config_wizard_ex` + `STEPS` table, `cli/model_catalog` (catalog, recommendation, verified
  download), `core/sha256`, chat-page launch, installer hand-off wording; CMake sources; README,
  CHANGELOG, plan. `test_config_cmd` 39/39; live pty run with a real 2.2 GB download + verify.

### 2026-10-22 — Chat-mode end of turn from undeclared CONTROL tokens (Falcon3 `>>UNUSED_1<<`)
- `tokenizer_chat_stops_new()` / `tokenizer_is_eog()` (tokenizer_load.c; originally a setter on the Tokenizer, see GenSession entry); every generation loop
  uses `tokenizer_is_eog` (generate, spec_decode, fsm, reasoning, agent); `--ignore-eos` masks the
  chat stops too. `tests/test_chat_stops.c` (12). Falcon3 stops at "Paris" with no `--stop`;
  Qwen3 `<think>`, SmolLM2, golden, e2e unchanged.

### 2026-10-22 — Standing rule: review README before every major commit (DoD #7)
- engineering-rules DoD #7; docs adapters; CLAUDE.md/AGENTS.md/copilot entrypoints; review-and-verify
  checklists (Claude skill, Copilot prompt, Antigravity workflow). README itself updated by a
  separate review pass.

### 2026-10-22 — Standing release-maintenance rules; v0.1.0 triage
- `docs/RELEASING.md` § Maintaining published releases (immutability, notice-only note edits,
  fix triage, advisories, yanking, supported versions, pre/post-release checks, deprecations);
  engineering-rules § Releases; docs adapters; `SECURITY.md` supported versions; CLAUDE.md summary.
  v0.1.0 triage recorded in decision-log.

### 2026-10-22 — Prompt-injection fix (Decision B)
- `tokenizer_neutralize_control()` + placeholder decoding in `tokenizer_encode`, old reject guard
  removed (supersedes PR #44's relaxation, merged first so the owner's merge of #48 stays clean);
  `Tokenizer.special_is_control`; callers: `generate.c` (all template messages), `spec_decode.c`,
  API legacy formats (`http_server.c`, fail closed), `agent/output_inject.c` (tool output, RAG).
  `tests/test_prompt_injection.c` (11 checks; CI golden job step). Falcon3 chat still "Paris".

### 2026-10-22 — JSON mode always starts with { or [; seeded e2e test
- `sampling/grammar_json` root mode (`JSON_ST_ROOT`, `root` flag), `sampling/fsm` uses it and masks
  empty pieces; `tests/test_grammar_json.c` root tests, `tests/test_fsm.c` updated to the new
  contract; `tests/e2e_json_mode.sh` CLI cases get `--seed ${JSON_SEED:-42}`. Branch
  `claude/fix-json-mode-start` off master so master can take it alone.

### 2026-10-22 — Phase 40.4: install.sh
- `install.sh` (root), `tools/test_install.sh` (24 checks: install, discovery, upgrade, tampered
  archive, missing checksum entry, unsupported platform, version injection, --help piped,
  uninstall; dash + bash), CI job `installer` (shellcheck + test), release.yml ships `install.sh`
  (+ `SHA256SUMS` line), README Option A, RELEASING asset table, DoD #6 + config adapters.
  Real-repo check: v0.1.0 (old asset name) gets the "predates this installer" message.

### 2026-10-22 — Phase 40.3: value sources in /v1/config, save server defaults from the web UI
- `config/pz_config` provenance (`src`, `pz_config_mark_cli`, `pz_config_publish`), `cli/config_cmd`
  records it; `api/config_endpoint` (`config` block in `/v1/config`, `POST /v1/config/defaults`,
  cross-site guard), `json_fields` number-text/string-list helpers, `HttpRequest` Content-Type/Host,
  `--no-config-write` (+ schema key); web UI Settings → Server defaults; OpenAPI, WEBUI_GUIDE,
  plan. Fixed: schema rejected `repeat-last-n -1`. Tests `test_config_endpoint` (46), live curl,
  restart check, Playwright screenshots (light/dark).

### 2026-10-22 — Security-audit fuzzer fix
- `TN_SANITIZED` (core/platform.h); `main.c` opens the model before the hardware probe and skips
  first-run calibration (and any save) in sanitizer builds; `pz_config_prepare_argv` owns its
  returned argv (LeakSanitizer). Fuzzer on a fresh-HOME CMake ASan build: 2m16s → 0.97s, clean.

### 2026-10-21 — Phase 40.1/40.2: `pz config`
- `config/pz_config` + `cli/config_cmd`, main dispatch + argv merge, usage text, CMake sources,
  tests `test_pz_config` / `test_config_cmd`. gcc+clang release/test/debug, CMake, golden green;
  live precedence check (file 1 → env 2 → flag 3 threads).

### 2026-10-21 — Falcon3-1.58bit verified on our branch; CLI tokenization error message
- Falcon3-3B-Instruct-1.58bit (I2_S) generates coherently on our branch ("Paris", "Red, green,
  blue") — our stored-scale + interleaved I2_S decode is right for it (issues #41/#42). Its chat
  path fails in the injection guard (template writes <|user|> as plain text; not in vocab) —
  PR #44's tokenizer change fixes it (tested on a local branch, not merged pending the owner).
  The model ends turns with >>UNUSED_1<< (id 127), not its declared EOS: use --stop.
- `generate_ex` now reports a prompt it cannot tokenize instead of returning silently.

### 2026-10-21 — int4 KV AVX2/AVX-512 kernels
- New `include/math/kvq4_kernels.h`, `src/math/kvq4_avx{2,512}.c`; dispatch in simd_dispatch;
  kv_quant_ops uses `tn_kvq4_*`; Makefile AVX2/AVX512 TU lists + CMake PZ_DIST lists; test
  `test_i4_simd_kernels`. gcc+clang release/test/debug, dist, CMake, golden (f32 + i4) green.

### 2026-10-21 — Phase 40 planned; DoD #6; rea MCP; skill/tool map
- Plan Phase 40, engineering-rules DoD #6 + all adapters, `.mcp.json` rea, tool-sync-policy map.

### 2026-10-21 — CI fixes from dispatching every workflow on the branch
- macOS `posix_fallocate` → `F_PREALLOCATE`; `make coverage` → `run-tests` + lcov-2 unused-pattern
  handling; `fuzz_config.py` checks graceful rejection instead of timing out. Reproduced locally:
  coverage (lcov 2.0), security-audit CMake+ASan subset 8/8, fuzzer warm and cold cache.

### 2026-10-21 — Fix CI-only test_q2_0_matmul failure on VNNI runners
- `matmul_q2_0_uses_vnni()` (kernel TU decides; dispatcher + test use it). Reproduced CI's 32/35 with
  baseline flags, 35/35 after; gcc+clang `make test` green.

### 2026-10-21 — Build: `make test` sanitizes engine code; stamp tracks compiler + host ISA
- Makefile `test` → debug variant + `run-tests`; `VARIANT_ID` (variant, cc, `-march=native` ISA
  fingerprint, VNNI flags) in `build/.variant`. Found by a stale-object link failure after a VM
  CPU change. Verified gcc+clang release/test/debug green, 0 warnings, `nm` shows ASan in lib objects.
- Release archive also ships `CHANGELOG.md`; `/v1/update` release links + Settings → Updates live-checked.

### 2026-10-21 — Changelog guidance embedded in canonical docs
- New `docs/ai/changelog-guidance.md`; pointers from engineering-rules DoD #5, commit-log-guidance,
  session-start checklist, tool-sync-policy, RELEASING.md, all entrypoints and `docs` scoped rules;
  `update-changelog` skill/prompt/workflow; linter section-order + `[YANKED]` checks (10 tests);
  `CHANGELOG.md` entries rewritten to the rules (imperative, `**Breaking:**` for the rename).

### 2026-10-21 — CHANGELOG.md (Keep a Changelog), release notes from it, version links in the UI
- `CHANGELOG.md` (root; was `docs/CHANGELOG.md`), `tools/changelog.py` (check / notes) +
  `tools/test_changelog.py`, CI job `changelog`, release.yml `--notes-file`, `docs/RELEASING.md`
  § Versioning and the changelog, `update/release_links` + `tests/test_release_links.c`,
  `/v1/update release_notes_url/changelog_url`, Settings → Updates links, DoD #5 in all adapters.
- Rename audit follow-ups: `tests/monkey_tester.py` still looked for `./build/project-zero` (the
  old CMake target) and fell back to another binary; Phase 21 walkthrough's old model id example.

### 2026-10-21 — Phase 39: adaptive_ai_engine → pz
- Build (Makefile/CMake), `--version`, deprecation alias, tests/tools scripts, CI/release/templates,
  living docs + adapters renamed; historical records annotated. Per-group gates: gcc release
  build, `--version` + alias notice, `test_program_name`, golden "Paris", `golden_regression.sh`,
  `e2e_json_mode.sh`, workflow YAML parse.

### 2026-10-21 — superpowers + mattpocock/skills plugins enabled
- `.claude/settings.json` (new): official marketplace + both plugins at project scope; install
  notes for Copilot/Antigravity/Gemini/Codex in `tool-sync-policy.md`; adapters link to it.

### 2026-10-21 — MoE decode vs llama.cpp (DeepSeek-V2-Lite Q4_K_S)
- New: `transformer/moe_experts` (fused 2-dispatch experts), `math/q8_0_act` (Q8_0-activation
  Q5_0/Q5_1/Q8_0 dots, `WEIGHT_TYPE_Q5_0/Q5_1/Q8_0`), Q4_K `vpdpwssd` kernel, raw Q4_K/Q6_K LM head
  (`wcls_raw`), `load_proj_typed`, router gating/norm/scale from GGUF, `threadpool_dispatch_chunked`,
  faster Q6_K kernel; fixed VNNI self-test. Test: `tests/test_moe_experts.c` (also in TSAN_TESTS).
- Measured (Xeon 2.1 GHz, 4 vCPU, 64 tokens, runs with no disk re-reads; llama.cpp `-lm none`):
  T=1 base 2.46-2.51 / new 4.34-4.58 / llama 3.17-3.31; T=2 4.42-4.49 / 7.06-7.35 / 5.81-6.09;
  T=4 6.26-7.34 / 11.71-12.63 / 9.44-10.51 tok/s. RSS 12.0 -> 10.6 GB (llama 9.5).

### 2026-10-19 — 18-C decode-once Q4_K multi-token kernel
- `gemm8_q4k_x8_q8k_tokens()`: weight-side unpack once per super-block, all verify tokens reuse it;
  bit-identical; spec decode 6.70 → 7.56 tok/s (plain 14.0, so still not a win on this host).

### 2026-10-19 — LoRA (19-B): batched spec-decode path + Qwen3 attention
- Fixed: `--lora --draft-model` verified against the base model (batched path skipped LoRA).
- New: Qwen3 Q/K/V/O deltas; adapter header `q_dim` (`lora_load_ex`, converter `--q-dim`);
  load notice. Tests: `test_dense_batch_matches_sequential_with_lora`, `test_lora_load_q_dim`.

### 2026-10-19 — Phase 30 complete: PRM judge + step-level MCTS
- New: `reasoning/prm`, `reasoning/mcts`, `reasoning/mcts_options`; `GenerationParams.assistant_prefix`,
  `GenerationStats.hit_eos`; CLI `--mcts* --prm*`, request `"mcts"`, `/v1/config` mcts fields,
  web UI Settings → Tree search; `tests/test_mcts.c`.
- Verified: live CLI + API (stream and non-stream) with self-scoring and a GGUF judge.

### 2026-10-19 — Chat template from the front end; int4 KV cache
- New: API `"chat_template"` + `--no-request-template`, `/v1/config chat_template`, web UI Settings →
  Chat template (commit 18d7acd). `--kv-type i4` (`kvq_row_layout/kvq_store/kvq_dot_row/
  kvq_axpy_row`, `RunState.kv_row_bytes/kv_row_scales`), web UI "KV i4" tag.
- Faster: int8 KV dot (16-lane accumulators): 29 → 33.6 tok/s at ~1.9k context (f32 37).
- Verified: PPL i4 +6.2 % / +6.8 % (SmolLM2-135M / 1.7B), i8 ≤ 0.1 %; tests `test_kv_quant`,
  `test_forward_kv_i4_close_to_f32`, `test_request_params`, `test_api_info`.

### 2026-10-19 — Startup cost, GGUF stop tokens, chat-template override (commit e912a23)
- Why: head-to-head sweep (Addendum AL) showed decode parity but 3–4× the reference engines'
  wall time; BitNet chat answered nonsense / never stopped.
- New: `core/bw_cache` (per-host DRAM bandwidth, `PZ_BW_REPROBE`), `core/text_file`,
  `tokenizer_collect_eog()`, `--chat-template-file`, `docs/templates/bitnet-b1.58.jinja`,
  `tools/plot_sweep_svg.py`, `tests/test_startup_paths.c`.
- Fixed: O(merges×vocab) BPE merge lookup; bandwidth probe every start (2 GB RSS); full memset
  in `tn_aligned_calloc` (Linux: `MADV_DONTNEED`); per-field I2_S repack; GGUF `eos_list` empty.
- Verified: gcc+clang release/test/debug, TSan; outputs identical to the sweep on 3 models;
  golden Paris in chat mode on SmolLM2-135M/1.7B, Qwen2.5-0.5B, BitNet (with the template).

### 2026-10-19 — Reference-engine parity: I2_S, NEOX RoPE, pre-tokenizer, perplexity
- New: `core/gguf_i2s`, `GGUF_TYPE_I2_S`, `WEIGHT_TYPE_TERNARY`; `math/rope` NEOX +
  `rope_layout_for_arch` + `--rope-layout`; `tokenizer/pretokenize` (+ `Tokenizer.pretok_type`);
  `eval/perplexity` + `--perplexity --ppl-ctx --ppl-chunks`; `--raw-prompt`; `/v1/config
  runtime.rope_layout`; tests `test_gguf_i2s`, `test_pretokenize`.
- Fixed: sliding window auto-init in `transformer_forward*`; GGUF full-tensor bounds check;
  `gguf_meta_str` static-buffer reuse in the tokenizer loader.
- Verified: token-exact vs llama.cpp (8/8 × 4 models); PPL parity SmolLM2 63.84 vs 63.57;
  BitNet PPL 253.0 (PZ) vs 419.8 (bitnet.cpp) on identical tokens; golden Paris (SmolLM2,
  BitNet raw prompt). Reference engines built in `/home/user/ext` (not committed).

### 2026-10-18 — Block wordmark in the web UI (shared brand font)
- New: `brand/block_font` (glyphs moved out of `cli/banner.c`), `tests/test_block_font.c`
  (golden = `docs/design/brand/project-zero-wordmark.txt`), `/v1/config ui.logo` +
  `ui.logo_ascii`, `--ui-logo ascii|text`, `webui/src/lib/AsciiLogo.svelte` (top bar + empty
  state, transparent, accent-tinted), `docs/design/brand/` assets.
- Verified: served wordmark byte-identical to the reference ASCII; light/dark/mobile screenshots.

### 2026-10-18 — Full sequential sweep (Addendum AK, plan 34.3)
- `tools/bench_sweep_seq.py` (sequential, best-of-N, cooldowns, wait4 RSS/CPU, resumable) and
  `tools/make_sweep_screenshots.py --sweep/--hardware/--suite`; results, 20 screenshots, chart and
  system profile in `benchmark_results/sweep_2026-10-18/`; report addendum AK.

### 2026-10-18 — Phase 38: update notifications + calibration fix
- New: `update/semver`, `update/update_check`, `api/update_endpoint` (`GET /v1/update`,
  `POST /v1/update/check`), CLI `--check-update --no-update-check --update-interval
  --update-channel --update-repo --update-api`, web UI `UpdateBanner` + Settings → Updates,
  `tests/test_update_check.c` (TSAN_TESTS), `tools/screenshots/webui/update.spec.mjs`,
  `PZ_UPDATE_REPO` (Makefile/CMake), plan Phase 38.
- Fixed: calibration overriding the auto SIMD tier with noise ("scalar" on AVX-VNNI); JSON
  trailing-backslash over-read; CMake test working directory; CMake API source list.
- Verified: gcc+clang release/test/debug, TSan, CMake build + 77/77 ctest, golden Paris, live
  `--check-update` against this repo's Releases (v0.0.9 → v0.1.0 available, exit 3), live server
  `/v1/update`, UI screenshots light/dark + dismissal persistence.

### 2026-10-18 — Phase 31: disk-backed KV cache (--kv-offload)
- New: `memory/file_backed` (+ `tests/test_kv_offload.c`), `RunState.kv_offload_base/bytes`,
  `KVStrategyOptions.offload_dir` (disk-budgeted context cap), `run_state_kv_prefetch_layer`,
  `/v1/config runtime.kv_offload`, UI tag; CMake MEMORY_SOURCES.
- Verified: gcc+clang release/test/debug, TSan, golden Paris, identical output F32/i8 on/off disk,
  live server.

### 2026-10-18 — Phase 28: distributed pipeline inference
- New: `distributed/tensor_rpc` (framed TCP), `distributed/dist_plan` (parse, RAM planner,
  connect/INFO validation, worker loop, remote forward); flags `--rpc-worker --layers
  --rpc-bind-all --remote-layers --plan-layers`; forward-loop hook; `/v1/config
  runtime.distributed`; UI `dist N nodes` tag; `tests/test_tensor_rpc.c` (TSAN_TESTS); CMake
  DISTRIBUTED_SOURCES.
- Fixed: worker sliding-window init; prompt snapshots bypassed when distributed.
- Verified: gcc+clang release/test/debug, TSan, golden Paris, split == single md5, live server.

### 2026-10-18 — Fused Q6_K kernel (plan 37.17)
- New: `math/matmul_q6k` (+ `tests/test_q6k_matmul.c`), `WEIGHT_TYPE_Q6K`, loader/dispatch
  wiring (single + batched); added to the Makefile/CMake AVX2 TU lists.
- Verified: gcc+clang release/test/debug, TSan, dist build; SmolLM2-1.7B Q4_K_M 8.7 → 15.3 tok/s
  with the same greedy answer; golden Paris on both models.

### 2026-10-18 — Phase 18-B: batched Q4_K / Q4_K-x8 / F32 verify kernels
- New: `parallel_matmul_q4k_tokens`, `parallel_matmul_q4k_x8_tokens_preq`, `tn_matmul_f32_batch`;
  `tn_dense_matmul_dispatch_batch` uses them; `tests/test_q4k_batch_tokens.c` (bit-exact).
- Measured: spec decode 1.7B Q4_K_M + 135M draft 3.6 → 4.2 tok/s (identical output); still below
  plain decode (8.4) — compute-bound kernels; see plan 18-C.

### 2026-10-18 — Phase 23 stage 1: FIFO generation queue
- New: `api/gen_queue` (+ `tests/test_gen_queue.c`, added to TSAN_TESTS); `--queue-size`,
  `--queue-timeout`; chat handler parses before acquiring, streams `: queued N`; prompt-cache
  clear uses try-acquire; UI shows queue position; `/v1/config features.queue_size`.
- Verified: gcc+clang release/test/debug, TSan, live default-429 vs queued (both 122-chunk
  replies, one queue comment), two-tab browser drive, golden Paris.

### 2026-10-18 — Plan 8.5: int8 KV cache for the dense/GQA path
- New: `kv_cache/kv_quant_ops` (+ `tests/test_kv_quant.c`), `RunState.kv_type/key_cache_q/
  value_cache_q/key_scale/value_scale`, `KV_SCALE_IDX`, `--kv-type`, `/v1/config runtime.kv_type`;
  attention single + batched read/write branches; sizing accounts for int8; prompt store and
  tiled kernel gated to F32; startup line reports the real storage type.
- Verified: gcc+clang release/test/debug, TSan, golden Paris with both types, live server with
  i8 (prefix cache hit 36 tokens), ~10% decode gain at long context.

### 2026-10-18 — Phase 30 (first stage): best-of-N with likelihood scoring
- New: `sampling/logprob`, `reasoning/best_of`; `GenerationParams.compute_logprobs`,
  `GenerationStats.sum_logprob`; `--best-of`, `--best-of-max`; request `best_of`; response
  `best_of` object; `/v1/config` default/limit/feature; UI slider + footer note.
- Verified: unit tests (score modes, parse, log-sum-exp), gcc+clang test suites, live API (4
  candidates, 38/39 prompt tokens cached, streaming sends the winner), browser drive.

### 2026-10-18 — Phase 22-SSM: Mamba-1 support + vocabulary-driven chat format
- New: `transformer/mamba` (+ `tests/test_mamba.c`), `tools/mamba_reference.py`,
  `tests/e2e_mamba_reference.sh`; `MoEConfig.is_ssm` + `moe_is_recurrent()`;
  `TransformerWeights.mamba`, `RunState.mamba` (freed by the existing free functions);
  `weights_from_gguf_mamba()`; forward routing; `chat_template_detect_vocab/parse/name`,
  `--chat-format`, `/v1/models` `chat_format` + `recurrent`, UI tags.
- Fixed: arch-allowlisted MoEConfig population; empty-200 on un-tokenizable prompts.
- Verified: gcc+clang release/test/debug, TSan, golden Paris, numpy-reference e2e, prompt-cache
  e2e unchanged.

### 2026-10-18 — Phase 27: cache probe, tiled attention kernel, head-parallel attention
- New: `threading/cache_probe`, `transformer/attn_tiled` (+ `tests/test_cache_probe.c`),
  `tn_simd_backend_name()`; `attention.c` step 5 refactored into `attn_one_head()` dispatched
  over the pool (`attn_heads_task`); flags `--attn-kernel --attn-tile --attn-parallel-min-ctx`;
  `/v1/config` `runtime` block; UI model bar shows SIMD/threads/kernel; `test_forward` gains a
  parallel/tiled equivalence test and joins `TSAN_TESTS`.
- Verified: gcc+clang release/test/debug, TSan clean, golden Paris, A/B identical greedy output
  with 2.2× decode at ~1700 ctx.

### 2026-10-18 — Phase 26: multi-entry prompt snapshot store (LRU)
- New: `kv_cache/prompt_store` + `tests/test_prompt_store.c`; e2e interleaved-conversation check
  in `tests/e2e_prompt_cache.sh`; web UI `PromptCacheStatus.svelte`.
- Changed: `generate_ex()` (restore before the prompt loop, save after),
  `GenerationParams.prompt_store`, `ApiContext.prompt_store`, `--prompt-cache-mb`,
  `--prompt-cache-min-tokens`, `GET /v1/prompt_cache`, `POST /v1/prompt_cache/clear`
  (takes generation_mutex, 429 while busy), `/v1/config` `features.prompt_store`, OpenAPI.
- Verified: gcc+clang release/test/debug; golden Paris; e2e identical output with/without
  cache for sequential and interleaved conversations; browser shows stats and Clear works.

### 2026-10-18 — Phase 3.2 branchless scalar ternary matvec + debug→test link fix
- `src/math/ternary_matmul_branchless.c` (scalar dispatch target, 10× vs reference),
  `tests/test_ternary_branchless.c`; Makefile `SAN_LINK_FLAGS` for the two custom-linked tests.
- Verified: gcc+clang release/test/debug, plus debug→test order on both compilers.

### 2026-10-18 — Configurable context sizing + honest KV report
- `KVStrategyOptions` / `select_kv_strategy_ex()` / `kv_strategy_set_options()` /
  `kv_strategy_print()` in `kv_cache/kv_strategy`; `--ctx-size`, `--kv-ram-fraction`; both
  startup paths (native + GGUF) print the same honest line; scripts grepping "KV Strategy"
  also accept "KV cache:". Plan 2.4/2.5 marked done (as built), 8.5 opened.
- Verified: gcc+clang release/test/debug green (`test_kv_cache` 20/20 incl. new options test);
  CLI `--ctx-size 2048 --kv-ram-fraction 0.3` → "max context: 2048 … RAM budget 30%".

### 2026-10-18 — Phase 21.5: KV prefix reuse (context caching)
- New: `kv_cache/prefix_cache` (+ `tests/test_prefix_cache.c`), `tests/e2e_prompt_cache.sh`.
- Changed: `generate_ex()` (resume at the cached LCP, record forwarded tokens,
  `GenerationStats.cached_tokens`), `ApiContext.prefix_cache` (lazy, under generation_mutex),
  `ChatRequest.cache_prompt`, `ServerConfig.prompt_cache` / `--prompt-cache`, `/v1/config`
  (`defaults.cache_prompt`, `features.prompt_cache`), SSE/JSON usage
  `prompt_tokens_details.cached_tokens`, OpenAPI text, web UI toggle + "(N cached)" footer.
- Verified: gcc+clang release/test/debug green; golden Paris; e2e identical output on/off over
  3 turns; repeat 516-token request 8.6 s → 0.21 s; browser multi-turn shows cached tokens.

### 2026-10-18 — Phase 22-UI (front-end configurability) + Phase 33 (watermarking)
- Rationale: `decision-log.md` 2026-10-18; bugs found/fixed: `mistakes.md` 2026-10-18.
- New modules (each with its own test): `sampling/sampler_chain` (test_sampler_chain),
  `sampling/watermark` + `watermark_text` (test_watermark), `transformer/stop_seq`
  (test_stop_seq), `transformer/gen_params`, `api/request_params` + `api/json_fields`
  (test_request_params), `api/json_write`, `api/api_info` + `api/watermark_endpoint`
  (test_api_info).
- Changed: `generate.c` (`generate_ex()`, seed, history/system prompt, stop strings, stats),
  `constrained_sample.c` (`sample_constrained_chain()`), `json_parse.c` (new fields, `\u`
  decoding, null content), `http_server.c` (`/v1/config`, `/v1/watermark/detect`, real
  `/v1/models`, history forwarding, `current_pos` reset, usage/finish_reason), `sse_stream.c`
  (`*_ex` variants, input-sized token buffer), `openapi.c`, `server_config.*`, `args.*`,
  `main.c`, `repl.c`, `Makefile` (header deps), `CMakeLists.txt`, web UI (`SettingsPanel`,
  `RangeField`, `NumberField`, `WatermarkPanel`, `settings.js`, `App`, `ChatWindow`,
  `MessageBubble`, `ModelInfoPanel`, `api.js`; `SamplingControls` removed), regenerated
  `webui_bundle_generated.c`, `tools/screenshots/webui/chat.spec.mjs`.
- Verified: `make release/test/debug` green for gcc and clang (clean tree); golden "capital of
  France" → "Paris"; greedy output md5 identical to the previous commit; A/B tok/s within noise
  (3-run mean 86.8 base vs 85.6, SmolLM2-135M F16, 4 threads); live curl smoke of every new
  endpoint (multi-turn memory, stop strings incl. streaming, usage/finish_reason, watermark
  z=7.9 vs −2.2 plain, `\u00e9`); Playwright drive of the UI (settings, persistence badge,
  stop, watermark panel, dark mode, 390px width with no horizontal scroll, zero console errors).

### 2026-09-24 — Phase 19: LoRA adapters (hot-swappable low-rank fine-tunes)
- Full design rationale and deviations from the original plan stub: `docs/ai/decision-log.md`'s
  matching 2026-09-24 entry. The two bugs found and fixed during this phase (GQA `kv_dim`
  loader bug; a pre-existing, unrelated AVX-512VNNI CPUID-lies-on-virtualized-host bug found
  while verifying `make test`): `docs/ai/mistakes.md`'s two matching 2026-09-24 entries.
- New: `include/core/lora.h` + `src/core/lora_load.c` (`LoRAWeights`/`LoRAModule` structs,
  `lora_load()`/`lora_free()`, mmap-based `.lora.bin` loader mirroring
  `vision_weights_load.c`'s magic/header idiom); `include/math/lora_matmul.h` +
  `src/math/lora_matmul.c` (`lora_apply()`, format-agnostic F32 correction, thread-pool
  row-distributed, `tn_vec_dot()`-based); `tools/convert_lora.py` (HuggingFace PEFT adapter ->
  `.lora.bin`, no reshape/transpose needed since PEFT's own tensor layout already matches);
  `tests/test_lora.c` (`lora_apply()` unit correctness incl. disabled-LoRA edge cases,
  `.lora.bin` load-roundtrip, GQA `kv_dim` shape regression tests, `transformer_forward()`-level
  zero-behavior-change + real-effect tests).
- Changed: `include/core/run_state.h` (new `const LoRAWeights *active_lora;` field, zeroed by the
  existing `run_state_alloc_ex()` memset — zero-touched-call-sites for every existing caller);
  `src/transformer/attention.c`/`ffn.c` (single-token path only — one-line `lora_apply()` calls
  after each existing Q/K/V, O, gate/up, down dispatch block; no signature changes);
  `include/cli/args.h` + `src/cli/args.c` (`--lora <path>`, NULL/disabled by default, the only
  way to enable it — mirrors `--draft-model`'s own convention); `src/cli/main.c` (load/wire/free
  `lora`, mirroring the existing draft-model block's error-cleanup chain);
  `CMakeLists.txt` (`src/core/lora_load.c`/`src/math/lora_matmul.c` added to
  `CORE_SOURCES`/`MATH_SOURCES`; `Makefile` needed no change, auto-discovers via `find`).
- Verified: `make release/test/debug` green for gcc and clang (`test_lora` 184/184), a CMake
  sanity build, the existing golden-output check (`models/smollm2.gguf`, "What is the capital of
  France?", no `--lora`) confirming byte-identical output to before this phase, and a real
  end-to-end run against a downloaded HuggingFace PEFT LoRA adapter
  (`CTU-ai-lab/SmolLM2-135M-LoRA-Adapter`) on this project's own demo model — converts, loads,
  and generates coherently (that adapter's own `lora_B` tensors are all exactly zero, an
  untrained/placeholder adapter confirmed by inspecting the source safetensors directly, not a
  bug in this pipeline; the "LoRA measurably changes output" proof instead comes from
  `test_lora.c`'s synthetic nonzero-LoRA case).
- Scope: generic dense/GQA `attention_forward()`/`ffn_forward()` (single-token) only this pass —
  not MLA, not Qwen3-MoE, not Qwen3.5/3.6 hybrid, not MoE-FFN, not the batched speculative-decoding
  path. Documented as a follow-up ("Phase 19-B") in `IMPLEMENTATION_PLAN.md`, not silently dropped.

### 2026-09-24 — Phase 18 (speculative decoding) Stage 7: real-model benchmark + SIMD-accelerate the batched matmul kernels
- Full benchmark writeup (setup, correctness, the bug's before/after numbers, the full results
  and round-breakdown tables): `docs/reports/PHASE18_SPECULATIVE_DECODING_BENCHMARK_2026-09-24.md`.
  This entry stays the summary; that file is the detailed reference.
- What: downloaded two larger same-tokenizer siblings of the repo's existing demo model
  (`bartowski/SmolLM2-{360M,1.7B}-Instruct-GGUF`, F16, confirmed `vocab_size=49152`/gpt2 tokenizer
  matching `models/smollm2.gguf`) into `models/` (gitignored, not committed) to serve as verifiers,
  keeping the existing 135M model as draft -- the repo's only local model was already the smallest
  in its family, so no smaller sibling existed to use as draft (per Stage 5's own flagged
  limitation); flipped which role got downloaded instead.
- Correctness confirmed first: plain vs. speculative output byte-identical at `--temperature 0` on
  both pairs (135M+360M, 135M+1.7B) -- the real-model confirmation of Stage 5's synthetic
  greedy-equivalence proof. One ASan/UBSan smoke run with real (non-tiny-synthetic) tensor shapes
  came back clean -- the "real-model end-to-end check" Stage 5's own verification bar wanted and
  couldn't complete without a compatible model.
- Found and fixed a severe, real bug while benchmarking (full writeup in `mistakes.md`'s matching
  2026-09-24 entry): every Stage 1 batched-matmul kernel (`src/math/batched_matmul{,_f16,_classifier}.c`)
  was scalar-only, making the batched "verify" call *slower* than the sequential calls it replaces
  on real AVX-512 hardware -- speculative decoding was ~8-10x slower than plain generation before
  the fix. Rewrote all five kernels (ternary, F16, BF16, INT8, INT4) to dequantize each row to F32
  once per row then reuse the existing SIMD-dispatched `tn_vec_dot()` for the per-token dot
  products; also fixed `tests/test_batched_matmul.c` missing a `tn_simd_init()` call (caused a NULL
  function-pointer SEGV once the kernels started depending on it).
- Verified: `test_batched_matmul` 6/6 (unchanged numerical tolerance); full `make release/test/debug`
  green on gcc and clang; plain-vs-speculative output re-confirmed byte-identical on both real
  pairs after the fix. Step 25 ("verify batch") round cost dropped ~6.5x on the 360M pair
  (~790ms -> ~122ms); batching's savings vs. the sequential-equivalent cost grow with
  `spec_length` on the 1.7B pair (9%/33%/45% cheaper at spec_length 3/5/8).
- Benchmark result (honestly reported, matching Stage 5's own commitment): even after the fix,
  end-to-end throughput is still net *slower* than plain generation for both tested pairs on this
  4-core benchmark environment -- roughly 0.45-0.51x of plain for the 360M pair, 0.58-0.68x for the
  1.7B pair, across `--spec-length` 3/5/8. Root cause (not a further bug, a real characteristic of
  this workload/hardware combination): per-round draft-phase (sequential draft-model forwards) and
  corrective-commit overhead (one extra single-token forward per model per round) outweigh the
  now-real verify-batch savings at this core count (4) and these draft:verifier ratios and
  observed greedy acceptance rates (~37-65%, derived from `tokens_generated / step25.count`). The
  batched-verification mechanism itself is confirmed working as designed; whether it nets out
  ahead of plain generation depends on hardware (core count, memory-bandwidth pressure) and
  acceptance rate, consistent with the general literature on CPU speculative decoding.
- Why: user request, following up on Stage 5's flagged "no compatible draft model available"
  limitation -- "find a smaller draft model, test it, draw a detailed benchmark with and without."
- Areas: `models/` (new downloads, not committed), `src/math/batched_matmul.c`,
  `src/math/batched_matmul_f16.c`, `src/math/batched_matmul_classifier.c`,
  `include/math/batched_matmul.h`, `tests/test_batched_matmul.c`.

### 2026-09-24 — Phase 18 (speculative decoding) Stage 5.5: granular step-timing coverage everywhere, including the batched speculative path
- What: closes the `TN_STEP_TIMING=1` coverage gap found while answering the user's request for
  "full details in profile mode... the granulest steps" (see `mistakes.md`'s matching 2026-09-24
  entry for the investigation and root cause), and extends the same accounting into the
  batched/speculative path. Three parts, all reusing the existing `TN_STEP_TIMING=1` system
  (`include/core/step_timing.h`, `src/core/step_timing.c`) end to end — no new CLI flag, no new
  env var, no new reporting mechanism:
  1. `src/transformer/attention.c`'s `attention_forward()` (generic dense/GQA) and
     `src/transformer/qwen3moe_attention.c`'s `qwen3moe_attention_forward()` now carry the same
     `tn_step_timing_add()` brackets `mla_attention.c`/`qwen35_attention.c` already had, reusing
     the existing step IDs 4 (pre-attn RMSNorm), 5 (Q projection, covering QK-norm too), 9 (YaRN
     RoPE), 10 (KV cache write), 11 (attention score/softmax), 12 (post-attention output/residual).
  2. Every Phase 18 batched sub-function (`attention_forward_batch()` in `attention.c`,
     `mla_attention_forward_batch()` in `mla_attention.c`,
     `qwen3moe_attention_forward_batch()` in `qwen3moe_attention.c`, `ffn_forward_batch()` in
     `ffn.c`, `transformer_forward_batch()` in `forward.c`) now carries the same step IDs as its
     single-token counterpart, at **whole-batch-call granularity** (one measurement per
     architectural step spanning all `n_tokens` in the call, not per-token — per-token timing here
     would defeat the point of batching) so a user can directly compare "cost of this step per
     token, sequential vs. batched" from one report. Where a single-token step bracket covered
     work that a batched sub-function does in one fused per-token loop (e.g. `attention.c`'s
     original combined QK-norm+RoPE+KV-store loop), that loop was split into separate per-step
     loops (RoPE-only, then KV-store-only) so each step's bracket measures only its own work —
     a minimal, correctness-preserving restructuring (each token's writes are still independent
     across the split, same as before). `forward.c`'s `transformer_forward_batch()` header comment
     (previously: "Diagnostics ... are intentionally not threaded through this path") updated to
     describe the new coverage instead of its absence.
  3. Four new step IDs in `include/core/step_timing.h`/`src/core/step_timing.c`
     (`TN_STEP_24_SPEC_DRAFT_PHASE` .. `TN_STEP_27_SPEC_COMMIT`, `TN_STEP_COUNT` now 28) for
     speculative decoding's own round-level accounting, wired into
     `src/speculative/spec_decode.c`'s round loop: the `spec_length` sequential draft-model
     forward+sample calls → step 24; the `transformer_forward_batch()` verifier call → step 25;
     building the shifted `verify_check_logits` array + `accept_reject_round()` → step 26; the two
     corrective `transformer_forward()` commit calls (both models) → step 27. These deliberately
     overlap in wall-clock terms with steps 1-23 (a round's brackets still contain real
     Q-projection/RoPE/etc. time counted again under its own low-level step) — a second,
     complementary view of where a round's time goes, not a partition of it, exactly like existing
     brackets already coexist (step 14 doesn't exclude step 13's time).
- Verified: re-ran `TN_STEP_TIMING=1 ./adaptive_ai_engine --model models/smollm2.gguf --prompt
  "What is the capital of France?" --max-tokens 8 --temperature 0` — steps 4-12 now report real
  nonzero numbers (previously all exactly `0.000000ms`), confirming the concrete repro this stage
  fixes. Confirmed the four new speculative-decoding step IDs report nonzero values by running
  `TN_STEP_TIMING=1` against the `test_speculative` test binary directly (no compatible real
  `--draft-model` is available this session — see Stage 5's own entry above). Full bar: `make
  release/test/debug` green on gcc and clang (zero new warnings), plus a CMake sanity build, all
  clean. Since this stage's edits sit inside hot inference code, re-confirmed byte-identical golden
  output ("The capital of France is Paris.", 7 tokens) before/after on both compilers' debug
  (ASan/UBSan) builds and re-ran `test_forward_batch`/`test_speculative` (unaffected by pure-timing
  instrumentation) — proving the new brackets are a pure side-channel that changed no computed
  value, per this stage's own negative verification bar (it adds no new correctness contract of
  its own).
- Why: Stage 5.5 of the user-approved Phase 18 plan, added after the user explicitly asked for
  fuller profiling detail and selected "also instrument the new batched speculative-decoding path"
  when asked how far the fix should go.
- Areas: `include/core/step_timing.h`, `src/core/step_timing.c`, `src/transformer/attention.c`,
  `src/transformer/qwen3moe_attention.c`, `src/transformer/mla_attention.c`,
  `src/transformer/ffn.c`, `src/transformer/forward.c`, `src/speculative/spec_decode.c`.

### 2026-09-24 — Phase 18 (speculative decoding) Stage 5: draft loading + accept/reject loop, wired end-to-end
- What: `include/speculative/draft_model.h` + `src/speculative/draft_model.c` (new) —
  `DraftModel` struct and `draft_model_load()`, implemented entirely via Stage 3's
  `load_gguf_model(is_primary=false)` (zero duplicated GGUF-parsing code); refuses
  `has_linear_attn` draft models and vocab-size mismatches against the verifier at load time with
  a clear error message (draft and verifier must share a tokenizer for token-ID comparison to
  mean anything); best-effort loads the draft's own tokenizer (non-fatal on failure — only
  `vocab_size` is ever used for validation, decode always goes through the verifier's tokenizer).
  `include/speculative/accept_reject.h` + `src/speculative/accept_reject.c` (new) —
  `accept_reject_round()`: greedy path (checks each draft token against
  `sample_argmax(verify_check_logits[i])`, emitting the verifier's own argmax at the first
  mismatch or its bonus-token argmax if all accepted — by construction, teacher-forcing-equivalent
  to plain greedy generation, per Stage 2's batched/sequential equivalence proof) and stochastic
  path (`min(1, p_verifier/p_draft)` acceptance via `apply_temperature`+`softmax`, residual
  resampling `max(0, p_verifier - p_draft)` on reject via the same CDF walk
  `generate_with_callback` already uses for its non-top-p stochastic path).
  `include/speculative/spec_decode.h` + `src/speculative/spec_decode.c` (new) —
  `speculative_generate()`/`speculative_generate_with_callback()`, mirroring
  `generate()`/`generate_with_callback()`'s signatures plus `DraftModel *draft`/`int spec_length`.
  Refuses `mc->has_linear_attn` and nonzero `s->current_pos` (vision-prefill incompatibility) once
  at startup; reuses the existing prompt-encoding block verbatim for both models' prefill. Per
  round: draft phase (`spec_length` sequential draft-model forwards, saving raw pre-sampling
  logits), verify phase (one `transformer_forward_batch()` call), builds the shifted
  `verify_check_logits` array standard speculative-decoding verification requires (draft token `i`
  is checked against the verifier's prediction made *before* token `i` was fed, not after — row
  `i-1` of the batch output, or the carried-over last-verifier-logits for `i=0`) plus a separate
  `bonus_logits` pointer for the all-accepted case, calls `accept_reject_round()`, emits accepted
  + resampled/bonus tokens through the callback with the same per-token EOS-check/decode
  convention `generate_with_callback` uses, then runs one corrective `transformer_forward()` call
  on *both* models (not only the draft model, despite the original plan text only mentioning the
  draft side — worked out from first principles that the verifier's own KV cache also needs a
  correction commit whenever a draft token is rejected) at `pos + n_accept` feeding the
  just-decided token, before drafting the next round.
  `main.c`/`repl.c` — branch on `args.draft_model_path` at both existing `generate()`/
  `generate_with_callback()` call sites; the `else` branch is byte-identical to before.
- Found and fixed two real, pre-existing/unrelated bugs during this stage (see `mistakes.md`'s
  2026-09-24 entries for full writeups): `SpecBatchScratch.logits` (Stage 2) was a dead allocation
  never read or written by `transformer_forward_batch()` — removed the field entirely
  (`include/speculative/spec_scratch.h`, `src/speculative/spec_scratch.c`). More significantly,
  `generate_with_callback()`'s `total_steps = n_prompt + max_tokens` off-by-one silently generated
  `max_tokens + 1` tokens for every caller whenever `max_tokens` (not EOS) was the actual stopping
  condition — invisible on this repo's existing golden prompts (all EOS-terminated) but caught by
  this stage's own equivalence test, which deliberately disables EOS. Fixed in
  `src/transformer/generate.c` (`total_steps = n_prompt + max_tokens - 1`); this is a real,
  previously-shipped behavior change affecting `--max-tokens` semantics for the CLI, the REPL, and
  now the speculative path, all of which share this one function.
- New test `tests/test_speculative.c` (12 assertions) — 3 direct `accept_reject_round()` unit
  tests (all-accepted, rejects-at-first-mismatch, rejects-immediately), 1 full-pipeline greedy
  equivalence test (`speculative_generate()`'s output byte-identical to plain `generate()`'s, on
  independently-seeded tiny synthetic ternary draft + verifier models with EOS disabled — this is
  the test that caught the `generate.c` off-by-one), 1 vocab-mismatch startup-error test (real
  `models/smollm2.gguf`, skipped gracefully if the file is absent).
- Verified: `make release/test/debug` green on gcc and clang (zero new warnings), plus a CMake
  sanity build (`cmake --build`, all targets including `test_speculative`) — all clean, only
  pre-existing third-party (`stb_image_resize2.h`) and pre-existing test-file warnings present,
  nothing from this stage's files. Golden-output check (`models/smollm2.gguf`, "What is the
  capital of France?", `--max-tokens 16 --temperature 0`) unchanged on both compilers' debug
  (ASan/UBSan) builds: "The capital of France is Paris." at 7 tokens.
  Real-model end-to-end `--draft-model` check **not performed this stage**: the only model
  present in `models/` is `smollm2.gguf` itself (`Smollm2 135M 8k Lc100K Mix1 Ep2`, confirmed via
  its own GGUF metadata) — the SmolLM2 family's smallest published size is 135M, so no smaller
  same-tokenizer sibling exists to use as a draft model without downloading a same-size or larger
  model, which would demonstrate nothing about draft/verify speedup. Per the plan's own explicit
  instruction ("if none is readily available, flag this to the user rather than guessing a
  mismatched-vocab model"), this is flagged rather than worked around; correctness is otherwise
  fully covered by the synthetic-model equivalence test above, and the honest real-model
  speedup measurement remains outstanding pending a usable draft model.
- Why: Stage 5 of the user-approved Phase 18 plan.
- Areas: `include/speculative/{draft_model,accept_reject,spec_decode}.h`,
  `src/speculative/{draft_model,accept_reject,spec_decode}.c` (new), `src/cli/main.c`,
  `include/cli/repl.h`, `src/cli/repl.c`, `include/speculative/spec_scratch.h`,
  `src/speculative/spec_scratch.c`, `src/transformer/generate.c`, `tests/test_speculative.c` (new),
  `CMakeLists.txt`.

### 2026-09-22 — Phase 18 (speculative decoding) Stage 4: `--draft-model` / `--spec-length` CLI flags
- What: `include/cli/args.h` — `CliArgs.draft_model_path` (`char *`, default `NULL`) and
  `CliArgs.spec_length` (`int`, default 5). `src/cli/args.c` — `--draft-model <path>` (string flag,
  mirrors `--proj`'s pattern) and `--spec-length <N>` (validated int flag, mirrors `--port`'s
  pattern, rejecting `<= 0`), plus a new `"\nSpeculative decoding:\n"` `print_usage()` section
  documenting both flags, the draft/verifier tokenizer-match requirement, GGUF-only draft models,
  and the linear-attention-model refusal. `draft_model_path` defaults to `NULL` — the *only* way
  to enable speculative decoding is passing `--draft-model` explicitly; there is no default or
  embedded draft-model path, per the user's original hard requirement for this feature.
- New test `tests/test_args.c` (13 assertions) — no `parse_args()` test coverage existed at all
  before this stage; scoped here to the two new flags per the plan's Stage 4 requirement (a
  broader CLI-arg test sweep for the many pre-existing flags is a separate, real gap, out of scope
  for this change). Covers: flag sets the value, default when omitted, `--spec-length 0` and
  negative values rejected, missing value after either flag rejected.
- Verified: `make release/test/debug` green on gcc and clang, zero new warnings; `test_args` also
  builds and passes via the CMake test target (auto-discovered, no `CMakeLists.txt` change
  needed). No behavior change yet — `main.c` doesn't read `draft_model_path`/`spec_length` until
  Stage 5.
- Why: Stage 4 of the user-approved Phase 18 plan.
- Areas: `include/cli/args.h`, `src/cli/args.c`, `tests/test_args.c` (new).

### 2026-09-22 — Phase 18 (speculative decoding) Stage 3: factor GGUF model loading out of `main()`
- What: `include/cli/model_load.h` + `src/cli/model_load.c` (new) — `load_gguf_model()`, the
  GGUF-only half of main()'s old inline model-load block (mmap → GGUF header → Config/MoEConfig →
  weight alloc/load → KV-strategy sizing → RunState + MLA/Qwen3.5/Qwen3-MoE state allocation),
  returning a `LoadedModel` bundle. Takes `is_primary`: true (the verifier, main()'s only caller
  this stage) prints the usual load/config/profiler output and sizes the KV cache from free RAM;
  false (a future draft-model caller, Stage 5) loads silently and sizes context from a hint instead
  — a draft model never needs a large context, and `tn_hardware_profile_set_model_bytes()` must
  only ever reflect the verifier. `main.c`'s native raw-ternary `.bin` path is untouched in its own
  format-specific logic (config_read/weights_map) but now carries its own copy of the
  KV-strategy/RunState-allocation tail that used to be shared code after the format if/else —
  native `.bin` models have no draft-model use case, so `load_gguf_model()` doesn't cover them.
- Found and fixed a real, pre-existing latent bug while writing `loaded_model_free()`: its doc
  comment ("safe to call on a zeroed LoadedModel") requires `mapped_file_close()` to truly be
  safe on a zero-initialized `MappedFile` — but `mapped_file_close()`'s own existing doc comment
  already claimed exactly that, and it was FALSE: a zeroed struct has `fd == 0` (not -1) until
  `mapped_file_open()` has run, so `if (mf->fd >= 0) close(mf->fd)` would silently close fd 0
  (stdin). No existing call site ever triggered it (all guard on a prior successful open), making
  this session's `loaded_model_free()` the first real caller to rely on the promise. Fixed by
  gating the fd teardown on `mf->data` (only ever set together with `fd` on the single success
  path) in `src/memory/mapped_file.c`; added a regression test in `tests/test_mmap.c` that closes
  a zeroed `MappedFile` and asserts stdin's fd is still open afterward.
- Verified: golden-output equivalence — built the pre-Stage-3 commit (`69be1a5`) in a separate git
  worktree, ran the "What is the capital of France?" prompt (`--temperature 0`) against both
  binaries on the real SmolLM2-135M-Instruct GGUF demo model, diffed the full output with only
  hardware-measurement lines (free RAM/bandwidth/ceiling, which vary run-to-run regardless of
  code) excluded — zero differences, including the generated text itself
  ("The capital of France is Paris."). `make release/test/debug` green on gcc and clang, zero new
  warnings. CMake sanity build green (`project-zero` executable + all test targets).
- Why: Stage 3 of the user-approved Phase 18 plan — `load_gguf_model()` is what Stage 5's draft
  model loader will call (`is_primary=false`) to load a second, smaller GGUF model alongside the
  verifier with zero duplicated GGUF-parsing code.
- Areas: `include/cli/model_load.h` (new), `src/cli/model_load.c` (new), `src/cli/main.c`,
  `src/memory/mapped_file.c` (bugfix), `tests/test_mmap.c`, `CMakeLists.txt`.

### 2026-09-22 — Phase 18 (speculative decoding) Stage 2: `transformer_forward_batch()`
- What: `include/speculative/spec_scratch.h` + `src/speculative/spec_scratch.c` (new) — the
  `SpecBatchScratch` N-token-wide buffer bundle, owned entirely outside `RunState` so every
  existing single-token caller is untouched. `attention_forward_batch()` (`attention.c`, dispatches
  to `mla_attention_forward_batch()`/`qwen3moe_attention_forward_batch()`/a generic dense-GQA batch
  path, or refuses with the new `TN_ERR_UNSUPPORTED` for `has_linear_attn` models),
  `ffn_forward_batch()` (`ffn.c`, dense path fully batched, MoE path falls back to N sequential
  `moe_ffn_forward()` calls — documented limitation), and `transformer_forward_batch()`
  (`forward.c`) orchestrating embed → batched-layer-loop → per-token final RMSNorm → batched
  classifier matmul into a caller-owned `logits_out` buffer. `tn_dense_matmul_dispatch_batch()`
  added to `dense_matmul_dispatch.h` (F16 gets a real batch kernel; Q4_K/Q4_K_X8/Q2_0/F32 fall back
  to N sequential calls, matching Stage 1's documented scope).
- New test `tests/test_forward_batch.c` (23 assertions across 4 sub-tests): synthetic dense, MLA,
  and Qwen3-MoE (QK-norm) models, asserting `transformer_forward_batch()`'s output is
  bit-tolerance-identical to N sequential `transformer_forward()` calls (the teacher-forcing
  equivalence the whole feature depends on), plus a negative test confirming `has_linear_attn`
  models get a clean `TN_ERR_UNSUPPORTED` refusal, not a crash or silent wrong answer.
- Found and fixed a real, pre-existing production bug while debugging this test's Qwen3-MoE case:
  the AVX-512 8-wide tail of the BF16 (`parallel_matmul.c`) and F16 (`matmul_f16.c`) classifier
  matmul kernels silently dropped one of four horizontal-sum lanes for any `n` in `[8,15]` — see
  `docs/ai/mistakes.md`'s 2026-09-22 entry for the full root-cause writeup. Fixed both call sites;
  confirmed via full grep of every `_mm_movehl_ps` call site in `src/math/` that no other instance
  of the same bug pattern exists elsewhere. Also fixed a test-construction gap (all three synthetic
  models left `rope_yarn_attn_factor` at its zeroed default, degenerating RoPE to all-zero output
  in every test) so the equivalence tests actually exercise real RoPE rotation.
- Verified: `make release/test/debug` green on gcc and clang with zero new warnings; a `cmake
  --build` sanity pass confirms `CMakeLists.txt`'s new `SPECULATIVE_SOURCES` stays in sync. That
  same CMake pass also caught an unrelated, pre-existing bug: `src/math/ternary_matmul_lut_avx512bw.c`
  was missing from `CMakeLists.txt` entirely (present in the Makefile's `AVX512_TUS` since it was
  added, never ported to CMake), breaking the CMake build for `test_ternary_lut_avx512bw` — see
  `docs/ai/mistakes.md`'s 2026-09-22 entry. Fixed in the same pass.
- Why: Stage 2 of the user-approved Phase 18 plan — the load-bearing correctness proof (batched
  forward pass matches sequential forward pass, architecture-by-architecture) that Stages 3-6
  (CLI wiring, draft-model loading, accept/reject loop) build on.
- Areas: `include/speculative/spec_scratch.h` (new), `src/speculative/spec_scratch.c` (new),
  `include/transformer/forward.h`, `src/transformer/forward.c`, `include/transformer/attention.h`,
  `src/transformer/attention.c`, `include/transformer/mla_attention.h`,
  `src/transformer/mla_attention.c`, `include/transformer/qwen3moe_attention.h`,
  `src/transformer/qwen3moe_attention.c`, `include/transformer/ffn.h`, `src/transformer/ffn.c`,
  `include/transformer/dense_matmul_dispatch.h`, `include/core/error.h`, `src/core/error.c`,
  `src/math/parallel_matmul.c`, `src/math/matmul_f16.c` (bugfix), `tests/test_forward_batch.c`
  (new), `CMakeLists.txt`.

### 2026-09-22 — Phase 18 (speculative decoding) Stage 1: batched GEMM kernels
- What: `include/math/batched_matmul.h`, `src/math/batched_matmul.c` (ternary-packed),
  `src/math/batched_matmul_f16.c` (F16), `src/math/batched_matmul_classifier.c` (BF16/INT8/INT4).
  Each computes N candidate-token activations against one weight matrix in a single call instead
  of N separate single-vector calls, so each weight row is read from RAM once (stays resident in
  L1/L2 across the token loop) instead of N times -- the actual mechanism that makes speculative
  decoding's batched verify step cheaper than N normal forward-pass steps on this
  memory-bandwidth-bound engine. Portable C, correctness-first (no new ISA-tuned SIMD tiers this
  pass -- flagged as a documented Phase 18-B follow-up, matching the already-agreed
  MoE-FFN-batching and NEON-tier deferrals in this project's history).
- New test `tests/test_batched_matmul.c` (6 assertions): each batched kernel vs. N calls to its
  existing single-vector reference. Caught two real test-authoring bugs before they'd have masked
  real kernel bugs: (1) the ternary reference path initially called
  `parallel_ternary_matmul_packed()` without `tn_simd_init()` first, segfaulting on a NULL
  dispatch-table function pointer; (2) after fixing that, it still failed -- this dev machine has
  AVX-512 VNNI, so the dispatch-selected reference kernel quantizes activations to int8
  internally (~1% error vs. float32), which the batched kernel (plain float, no quantization)
  correctly does NOT match at a tight tolerance. Fixed by comparing against the exact float32
  scalar reference (`ternary_matmul_packed()`) directly, bypassing dispatch entirely -- the same
  fix `tests/test_packed_weights.c` already applied for the identical reason, per its own comment.
- Verified: `make release/test/debug` green on gcc and clang, zero new warnings; a `cmake --build`
  sanity pass confirms the three new files (added to `CMakeLists.txt`'s `MATH_SOURCES`) stay in
  sync with the Makefile's auto-discovery.
- Why: user chose Phase 18 (speculative decoding) as the next feature, explicitly requiring a
  real batched forward pass (not a sequential-verify scaffold) and a configurable
  `--draft-model` CLI path (never embedded). Full staged plan at
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 18 section (to be updated at Stage 6) and
  the session's approved plan file. This is Stage 1 of 6.
- Areas: `include/math/batched_matmul.h` (new), `src/math/batched_matmul.c` (new),
  `src/math/batched_matmul_f16.c` (new), `src/math/batched_matmul_classifier.c` (new),
  `tests/test_batched_matmul.c` (new), `CMakeLists.txt`.

### 2026-09-21 — Implemented the missing plain-NEON ternary matmul kernel (Phase 3.5)
- What: `src/math/ternary_matmul_packed_neon.c` (new) — fused unpack+matmul for 2-bit packed
  ternary weights using plain NEON (`vld1q_f32`/`vaddq_f32`/`vsubq_f32`/`vceqq_s32`), filling a
  dispatch tier `simd_dispatch.c` had documented ("NEON — stub, always compiled for ARM") but
  never actually implemented. Wired into `include/math/ternary_matmul_packed.h`,
  `simd_dispatch.c`'s dispatch table (between ARM dotprod and scalar) and its two stale comments,
  and `CMakeLists.txt`'s `MATH_SOURCES`.
- Why: user's instruction to continue implementation-phase work on CPU ternary. Found by auditing
  `IMPLEMENTATION_PLAN.md`'s Phase 3 against the real `src/math/` tree and the dispatcher's own
  code — any ARMv8-A CPU without the dotprod extension (Raspberry Pi 4, older Graviton, most
  ARMv8.0/8.1 boards) was silently running the engine's hottest function at scalar (1 MAC/cycle)
  speed instead of the documented NEON tier (4 MACs/cycle).
- Verified: new `test_neon_packed_matmul_matches_scalar` in `tests/test_packed_weights.c` (mirrors
  the existing AVX2 direct-kernel test); compiles to an empty TU and SKIPs correctly on this
  x86_64-only dev environment; full release/test/debug green on gcc and clang; `cmake --build`
  sanity pass confirms CMake/Makefile stay in sync. Not verified on real ARM hardware this pass
  (flagged, not claimed) — see `mistakes.md` 2026-09-21 for full detail and the honest
  not-yet-verified-on-real-ARM caveat.
- Areas: `src/math/ternary_matmul_packed_neon.c` (new), `include/math/ternary_matmul_packed.h`,
  `src/math/simd_dispatch.c`, `CMakeLists.txt`, `tests/test_packed_weights.c`,
  `docs/architecture/IMPLEMENTATION_PLAN.md` (Phase 3.4/3.5 corrected to describe what actually
  shipped — the Phase 10.5 packed-weight design, not the original unpacked-`int8` one).

### 2026-09-21 — Fixed a macOS-only test portability bug (`/etc/hostname` doesn't exist there)
- What: re-triggering `ci.yml` after the RLIMIT_AS fix (below) still failed `Build & Test (macOS)`, this
  time in `test_cmd_exec_adversarial`'s `test_symlink_escape_now_blocked` — it hardcoded a symlink to
  `/etc/hostname` as an "outside CWD" target, but that file doesn't exist on macOS/XNU. The production
  `path_escapes_cwd_via_symlink()` check was correct throughout (a dangling symlink can't leak data); only
  the test's fixture assumption was wrong.
- Fixed: the test now `mkstemp()`s its own ephemeral outside-CWD target under `/tmp` instead of assuming a
  system path exists, and cleans it up. 69/69 assertions pass; full release/test/debug green on gcc and
  clang. See `mistakes.md` 2026-09-21 for full detail.

### 2026-09-21 — Corrected RLIMIT_AS defense-in-depth claim after a real macOS CI failure exposed it as false
- What: manually triggering `ci.yml` (`workflow_dispatch`, after the fix below) surfaced a real
  `Build & Test (macOS)` failure: `test_rlimit_as_actually_enforced` — the XNU kernel does not enforce
  `RLIMIT_AS` on macOS/Darwin, unlike Linux (confirmed via the sibling `RLIMIT_CPU` test passing on the
  same runner in the same run, isolating the gap to address-space limits specifically).
- Fixed: `src/agent/cmd_exec.c`'s comment on the `setrlimit(RLIMIT_AS, ...)` call no longer claims
  blanket "defense-in-depth" — it now states plainly that the 256 MiB cap is a no-op on macOS and the
  parent's cooperative timeout/SIGKILL loop is the only real backstop there. `tests/test_cmd_exec_rlimits.c`'s
  `test_rlimit_as_actually_enforced` now skips gracefully under `#ifdef __APPLE__` instead of burning 15s
  and real unbounded memory growth on CI to reconfirm a known, documented negative every run.
- Explicitly deferred (not silently dropped): a real Darwin memory watchdog (poll `task_info()`/
  `proc_pidinfo`, kill on RSS threshold) is a genuine architectural addition, flagged rather than built
  in this pass. See `mistakes.md` 2026-09-21 for full detail, including the meta-lesson that this
  Linux-only dev environment cannot catch macOS-kernel-specific gaps — only real CI on a macOS runner can.

### 2026-09-21 — TS-2.6 API concurrency verification; fixed ci.yml never actually running
- What: `tests/e2e_api_concurrency.sh` (TS-2.6) verifies the API server's `generation_mutex` trylock
  serialization (a second concurrent request gets 429 while the first is in flight, never blocks) and
  that `FSMState` (stack-local per call) never leaks grammar progress between sequential JSON-mode
  requests of different shapes. 6/6 assertions pass against a real model.
- Found and fixed: `ci.yml`'s push/PR triggers are scoped to `branches: [master, main]`, so it had never
  run for any commit pushed to this session's feature branch. Added `workflow_dispatch: {}` (additive,
  doesn't change the existing triggers) so it can be verified directly. See `mistakes.md` 2026-09-21.

### 2026-09-19 — TS-3.2/TS-3.3: closed PATH-hijacking gap, verified rlimits, documented TOCTOU
- What: `src/agent/cmd_exec.c` gains `resolve_trusted_path()` — allow-listed commands now resolve
  against a fixed `{/bin, /usr/bin}` list and exec via `execv()`, never the inherited `$PATH` via
  `execvp()` (closes the "PATH hijacking" known gap). Added `tests/test_cmd_exec_rlimits.c` (TS-3.3:
  white-box verification that RLIMIT_CPU/RLIMIT_AS are actually enforced by the OS, plus the
  timeout/truncation/zero-timeout cases reachable through `execute_command()` itself) and
  `tests/test_cmd_exec_gaps.c` (TS-3.2: live PATH-hijacking regression test, AUTO_APPROVE-doesn't-
  weaken-policy verification, and TOCTOU documented as an explicitly-deferred architectural gap, not
  silently dropped).
- Verified: 12 + 6 new assertions pass, all pre-existing `cmd_exec` tests still pass, full
  release/test/debug green on gcc and clang. See `mistakes.md` 2026-09-19 for full detail.

### 2026-09-19 — CI integration: wired today's test infrastructure into GitHub Actions
- What: `make coverage` (new Makefile target); `.github/workflows/ci.yml` gains a CMake build-check job,
  a golden-output-regression job (`tests/golden_regression.sh` + `tests/e2e_json_mode.sh` against a
  cached real model), and a coverage-report job; `.github/workflows/security_audit.yml`'s "Math Kernel
  Unit Tests" TODO stub is filled in (real `ctest` run) and it gains a TSan job; new
  `.github/workflows/nightly.yml` (scheduled) runs extended grammar differential fuzzing and the
  differential-dequant-vs-real-ggml test.
- Found and fixed along the way: `tools/fuzz_config.py`'s "Run Core Fuzzer" step had been a silent
  no-op (stale binary path, swallowed exception, exit 0) for an unknown period — see `mistakes.md`
  2026-09-19.
- Verified: every underlying command run and confirmed locally (GitHub Actions itself can't run in this
  environment); full `release`/`test`/`debug` still green on gcc and clang after the Makefile change.

### 2026-09-18 — TS-2.3/2.4: added E2E JSON-mode test (CLI matrix + API response_format + non-JSON regression)
- What: `tests/e2e_json_mode.sh` covers the CLI `--json` flag across temperature {0.0, 0.7, 1.5},
  max_tokens (including a forced-truncation case), JSON-friendly/adversarial/prompt-injection prompts;
  the API's `response_format:{"type":"json_object"}` for both streaming and non-streaming; and a
  non-JSON regression check on both the CLI and API paths. 17/17 pass against a real model. No
  production bugs -- two test-tool bugs found and fixed (see `mistakes.md` 2026-09-18): truncation
  detection needed `>=` not `==` against the reported token count, and the server-readiness poll needed
  a ~60s budget, not 10s.

### 2026-09-18 — TS-2.2: added a real-vocab (49152-token) token-masking correctness check; no production bugs, confirms fsm.c/grammar_json.c correct
- What: `tools/fsm_real_vocab_check.c` loads the real embedded tokenizer from a GGUF model file and
  drives `fsm_compute_token_mask`/`fsm_advance` through 18 realistic JSON documents (all number forms,
  strings with escapes/unicode, nested objects/arrays), checking every case from the test plan: the
  no-deadlock invariant, EOS gating (exact equivalence with a trial-finalize, not an assumed shape),
  the scratch-copy non-destructive invariant, and multi-byte/byte-level-BPE token consistency.
- Result: 637/637 assertions pass against a real 49152-token vocab (gcc and clang, no warnings) — this
  run found two false assumptions in the *test itself* (fixed), not in the production code. See
  `mistakes.md` 2026-09-18 for the two subtleties (number-grammar closeability without finalize; a
  mid-number position can be a legitimate EOS-eligible stopping point).

### 2026-09-18 — TS-2.1: added grammar differential fuzzer, found and fixed a real JSON leading-zero bug
- What: `tools/grammar_json_verdict.c` (batch C harness driving the real `json_grammar_step`/
  `json_grammar_finalize`) + `tools/fuzz_grammar_json.py` (generator + differential comparison against
  `json.loads`, plus a prefix-truncation asymmetry check). Immediately found that the PDA accepted
  leading-zero numbers (`"01"`, `"09"`) as valid JSON, which RFC 8259 forbids and `json.loads` correctly
  rejects. Fixed with a new `JSON_ST_NUM_INT_ZERO` state (`include/sampling/grammar.h`,
  `src/sampling/grammar_json.c`) that, unlike `JSON_ST_NUM_INT`, does not accept a further digit after a
  leading `0`. Added `test_leading_zero_numbers_rejected` regression test.
- Verified: 0 disagreements across ~61,000 fuzzed candidates (5 seeds), 0 prefix-asymmetry violations;
  end-to-end confirmed on a real model with `--json`; full release/test/debug green on gcc and clang.
  See `mistakes.md` 2026-09-18 for full RCA.

### 2026-09-18 — TS-3.1 sandbox adversarial corpus: fixed a real exit-code bug + closed the symlink-escape gap
- What: `tests/test_cmd_exec_adversarial.c` (TS-3.1) table-drives the full adversarial argument corpus
  from the test plan against `src/agent/cmd_exec.c`. Found and fixed two real issues along the way:
  (1) `execute_command()` could report exit code 0 for a command that actually failed, because the
  read loop's pipe-EOF branch broke out without ever calling `waitpid()` — fixed by reaping the child
  there too. (2) The documented "symlink escape" known gap (a relative name that is itself a symlink
  pointing outside the CWD bypassed the lexical `..`/absolute-path check) is now closed: added
  `path_escapes_cwd_via_symlink()`, a `realpath()`+`getcwd()` prefix check.
- Affected: `src/agent/cmd_exec.c`, `include/threading/thread_pool.h` unaffected (separate fix earlier
  today). Needed `_DEFAULT_SOURCE` for `realpath()` under strict `-std=c99` on clang (gcc didn't need it).
- Verified: `test_cmd_exec_adversarial` 69/69, `test_cmd_exec` 22/22, full release/test/debug green on
  gcc and clang. See `mistakes.md` 2026-09-18 for full detail.

### 2026-09-18 — TS-5.3: added `make test-tsan`, found and fixed a real thread-pool data race
- What: added `CFLAGS_TSAN`/`LDFLAGS_TSAN` and a `make test-tsan` target (`Makefile`) scoped to the
  thread pool, parallel matmul, and API server concurrency surfaces (`audit_threadpool_stress`,
  `test_threading`, `test_api_server`, `test_q4k_x8_matmul`, `test_q2_0_matmul`) — TSan was previously
  entirely missing from this project's sanitizer coverage.
- Found: `ThreadPool.shutdown` (`include/threading/thread_pool.h`) was a plain `bool` read without the
  mutex in `worker_entry()`'s lock-free spin fast path while written under the mutex in
  `threadpool_destroy()` — a real data race (undefined behavior, not just a TSan nag) that could in
  principle let an optimizing compiler hoist the read out of the spin loop and hang shutdown. Fixed by
  making it `atomic_bool` with explicit acquire/release ops at every site, matching the struct's
  existing atomics. See `mistakes.md` 2026-09-18 for full details.
- Verified: `make test-tsan` now reports 0 races on gcc and clang; full `release`/`test`/`debug` still
  green on both compilers after the fix.

### 2026-09-18 — TS-1.1 differential dequant testing vs real ggml: found and fixed a genuine IQ4_NL bug + a Makefile build-staleness bug
- What: built a pinned llama.cpp/ggml reference (`4fea119de30f6a923992780f6fd5ccb0bee5d47d`) and wrote
  `tools/difftest_dequant.c` (TS-1.1), which quantizes a deterministic tensor with ggml's real
  `ggml_quantize_chunk()` and compares ggml's real `dequantize_row_<type>()` against this repo's
  `gguf_dequant_<type>()` for bit-exact equality across all 20 non-trivial types.
- Found: `IQ4_NL` used interleaved-pair nibble packing instead of ggml's split-half layout (this repo's
  own `IQ4_XS` decoder already used the correct layout for the same codebook). Fixed in
  `src/core/gguf_quant.c`; added regression coverage in `tests/test_gguf_quant_new_formats.c`
  (`test_iq4_nl_single_block`). All 20 types now bit-exact; see `mistakes.md` 2026-09-18 for full RCA
  and its relation to the 2026-09-17 open degenerate-output bug.
- Found (while validating the fix via `make release && make test && make debug`): `make debug` run
  after `make release` silently links stale, non-sanitized objects (0 ASan/UBSan symbols) because
  `build/%.o` paths are shared across CFLAGS variants and Make only checks mtimes. Fixed in `Makefile`
  with a `build/.variant` stamp that forces a clean rebuild on variant switch. See `mistakes.md`
  2026-09-18 for details. Verified release/test/debug all green, gcc and clang.
- Added: `tests/test_gguf_geometry.c` (TS-1.2, byte-exact geometry assertions via the real
  `gguf_read_header()` parsing path, 153 assertions) and `tools/difftest_dequant.c` (not a `tests/*.c`
  file — depends on an external llama.cpp checkout at `/tmp/llama-ref`, run manually, not part of
  `make test`).
- Closed the 2026-09-17 open bug (dense llama-arch models with IQ4_NL/IQ4_XS/Q3_K weights producing
  degenerate repeating-token output): re-downloaded `bartowski/SmolLM2-135M-Instruct-GGUF`'s Q3_K_S and
  IQ4_XS variants (TS-4 repro) and re-ran the exact original prompts after the IQ4_NL fix — both now
  produce fully coherent, correct output at `--temperature 0` with no degeneration over 40 tokens. The
  nibble-packing bug was the entire root cause.

### 2026-09-17 — Agent sandbox hardening: argument-level exec policy (Tier 1 item 3)
- What: `src/agent/cmd_exec.c`'s allow-list only ever checked the command *name*
  (echo/ls/cat/pwd/uname/date/id), never its arguments -- `cat`/`ls` could read any file the
  process could read, and a deployment with `PROJECT_ZERO_AGENT_AUTO_APPROVE=1` set gets zero
  human review of that before it runs (see `user_approval.c`). Added
  `exec_policy_allows_args()`: confines `cat`/`ls` path arguments to the CWD subtree (no
  absolute paths, no `~`, no `..` traversal segment), restricts `date` to read-only forms (no
  args or `+FORMAT` only, blocking `-s`/`--set`). Added `setrlimit(RLIMIT_CPU/RLIMIT_AS)` in
  the forked child as defense-in-depth independent of the parent's own timeout loop.
- Correction to the architecture doc's own framing: `CPU_LLM_TERNARY_ENGINE.md` calls the
  current exec path "terrifyingly dangerous" and frames it as `popen()`-based; it's actually
  `fork()`+`execvp()` (no shell), so there was never a shell-metacharacter injection vector --
  the real, confirmed gap was argument-level path confinement, not shell injection. Corrected
  in `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 14 section.
- Verification: 7 new assertions in `tests/test_cmd_exec.c` (path confinement, ".." detection
  including the "not actually traversal" edge cases like `"..."`/`"foo..bar.txt"`, the `date`
  restriction, confirming unrelated allow-listed commands aren't accidentally over-restricted,
  and an end-to-end check that `execute_command()` itself -- not just the policy function in
  isolation -- rejects `cat /etc/hostname`). Not verified via live LLM tool-call elicitation
  (coaxing a real small model into emitting a malicious `<exec>` tag deterministically isn't a
  reliable test) -- the security boundary itself is deterministic and fully covered by direct
  unit/integration tests of the sandbox.
- Why: user's `/goal` — Tier 1 item 3, completing all three Tier 1 items.
- Areas: `include/agent/cmd_exec.h`, `src/agent/cmd_exec.c`, `tests/test_cmd_exec.c`,
  `docs/architecture/IMPLEMENTATION_PLAN.md`.

### 2026-09-17 — Phase 20: Grammar-constrained JSON-mode decoding
- What: implemented grammar-constrained decoding for JSON output, wired into the CLI (`--json`
  flag, REPL `/json` toggle) and the API (`"response_format": {"type": "json_object"}`, matching
  OpenAI's actual request schema). Deliberately built a JSON-specific pushdown automaton
  instead of the plan's generic flat-FSM/BNF-compiler design — a flat FSM (no stack) cannot
  represent JSON's real, unbounded-nesting grammar without hard-coding a max depth, which the
  project's own "no hardcoding" rule exists to avoid. Full rationale and file map in
  `docs/architecture/IMPLEMENTATION_PLAN.md`'s Phase 20 section.
- Verified against a real downloaded model (`bartowski/SmolLM2-135M-Instruct-GGUF`, Q8_0), both
  via the CLI and the live API server: `response_format=json_object` produced
  `{"fruit_name": "apple", "fruit_color": "red", "fruit_calories": 500}` (clean, parses with
  `json.loads`), vs. the same prompt without it producing a stray ` ```json ` fence plus
  trailing prose that would break a naive parser.
- One related, deliberately-deferred observation from that testing: the CLI's startup
  banner/hardware-profile/model-config diagnostics print to stdout (not stderr), so
  `--json`'s own output is clean but piping `adaptive_ai_engine --json ... | jq` still needs to
  skip the banner first. Fixing that means auditing/redirecting many pre-existing `printf()`
  call sites in `src/cli/main.c` unrelated to this feature — flagged here rather than done as a
  drive-by change in this pass; the API path (already wired, returns clean structured JSON with
  no stdout concern at all) is the better-suited integration point for programmatic use anyway.
- Not wired into `src/agent/agent_loop.c` (which has its own, separate sampling cascade) --
  which part of an agentic turn should be JSON-constrained is a real design decision, not an
  oversight; left for a follow-up rather than guessed at.
- Why: user's `/goal` — Tier 1 item 2.
- Areas: `include/sampling/{grammar,fsm,constrained_sample}.h` (new),
  `src/sampling/{grammar_json,fsm,constrained_sample}.c` (new), `tests/{test_grammar_json,
  test_fsm}.c` (new, 47+25 assertions), `include/transformer/generate.h` + `src/transformer/
  generate.c` (new `json_mode` parameter), `include/cli/args.h` + `src/cli/{args,main,repl}.c`,
  `include/api/chat_request.h` + `src/api/{json_parse,http_server}.c`, `CMakeLists.txt`
  (SAMPLING_SOURCES), `docs/architecture/IMPLEMENTATION_PLAN.md`.

### 2026-09-17 — Phase 37 complete (all 16 GGUF quant sub-formats) + real-model test surfaced a new open bug
- What: implemented Q4_1, Q8_1, Q8_K, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S, IQ1_S/IQ1_M, IQ4_XS dequant
  functions (`src/core/gguf_quant.c`), completed the `GGUFType` enum, extracted BF16 dequant, and fixed
  a real bug found along the way (`gguf_block_size(Q8_1)` in `gguf_reader.c` was 40 bytes, should be 36 —
  the plan doc's own "d fp32 + s fp32" field description was wrong, both are fp16). All codebook tables
  for the IQ-family (iq1s_grid, iq2xxs/xs/s_grid, iq3xxs/s_grid, ksigns_iq2xs) were extracted
  programmatically from a freshly-fetched copy of llama.cpp's `ggml-common.h`, not hand-transcribed, to
  avoid errors across ~2500 hex table entries. New `tests/test_gguf_quant_new_formats.c` (64 assertions,
  ground-truth hand-computed expected values, not self-consistency checks). Also corrected two
  IMPLEMENTATION_PLAN.md mismarks found along the way: 37.2 (Q3_K) and 37.9 (IQ4_NL) were already fully
  implemented but marked "pending" — same doc-lag pattern as the earlier progress-audit session.
- Real-model testing (per explicit user instruction to test every substep against downloaded models, not
  just synthetic fixtures): downloaded 4 variants of `bartowski/SmolLM2-135M-Instruct-GGUF` (Q8_0, Q4_0,
  Q3_K_S, IQ4_XS). Q8_0/Q4_0 work correctly; Q3_K_S/IQ4_XS produce degenerate repeating-token output.
  Spent significant additional effort proving the new dequant code is NOT the cause (bit-exact verified
  against real file bytes at multiple tensor positions, matching an independent reimplementation of
  llama.cpp's actual algorithms) before concluding the root cause is elsewhere and logging it as an open,
  unresolved bug rather than either silently shipping a false "tested and working" claim or burning
  unbounded further time chasing it single-session. Full writeup: `docs/ai/mistakes.md` 2026-09-17 entry.
- Why: user's `/goal` — "complete tier 1 [doc-hygiene items already done + Phase 37 + grammar decoding +
  agent sandbox hardening]. Continuously keep testing every substeps using models downloaded sequentially."
- Areas: `src/core/{gguf_quant,gguf_loader,gguf_reader}.c`, `include/core/{gguf_quant,gguf_reader}.h`,
  `tests/test_gguf_quant_new_formats.c` (new), `docs/architecture/IMPLEMENTATION_PLAN.md`,
  `docs/ai/mistakes.md`. Models downloaded to `models/` for testing, deleted after (not committed,
  `models/` is gitignored).

### 2026-09-17 — IMPLEMENTATION_PLAN.md doc-hygiene sweep (progress audit follow-up)
- What: a full architecture/implementation-plan progress audit (live `make release`/`make test`
  run + cross-referencing `docs/architecture/IMPLEMENTATION_PLAN.md` against actual `src/`/
  `tests/`/`tools/` contents and the companion `docs/architecture/CPU_LLM_TERNARY_ENGINE.md`)
  found the plan doc had stalled updating its header-level ✅ marks around Phase 16-S/K-5, even
  though Phases 10, 11, 12, 13, 15, 16-D, 16-E, 17 (correctness only — perf still open), 24
  (YaRN — the single biggest miss, fully shipped with zero prior acknowledgment), 34.2b, 34.5,
  and 35 were all implemented, tested, and in some cases already documented as done in
  `CPU_LLM_TERNARY_ENGINE.md`'s own "Implementation Record" sections. Added ✅ markers with
  evidence (file paths, test files, decision-log dates) to all 12 headers. Also found and fixed
  a genuine cross-doc inconsistency: `IMPLEMENTATION_PLAN.md`'s numeric "Phase 22" (unbuilt
  Mamba/RWKV state-space support) collided with `decision-log.md`/`mistakes.md`/
  `change-trace.md`'s own pervasive use of "Phase 22" (sub-phases 22.0-22.5) for the
  already-shipped Web UI & API/DX hardening work — renamed the plan doc's phase to "22-SSM"
  with an explicit disambiguation note pointing at the other three docs, rather than touching
  their historical entries. (One earlier claim from the audit subagent — that Phase 15's header
  had a mojibake character instead of a ✅ — was checked and found to be a false positive from
  reading raw UTF-8 bytes via `cat -A`/`grep`; the header already had a correct ✅, left as-is.)
- Why: `docs/ai/tool-sync-policy.md`/`.claude/rules/docs.md` call for proactively keeping
  `docs/ai/**` and related canonical docs synced with reality, without being asked per-instance;
  user explicitly asked for this sweep after reviewing the audit.
- Areas: `docs/architecture/IMPLEMENTATION_PLAN.md` only (doc-only change, no engine code
  touched). No new bugs found beyond what the audit's "known open risks" list already covered
  (MoE perf gap, Qwen3-8B dense throughput gap, issue #32 segfault, classifier re-benchmark,
  pre-2026-07-17 ceiling claims needing re-verification — all pre-existing and already tracked
  elsewhere, not introduced by this sweep).

### 2026-08-04 — DeepSeek MoE benchmark run: project-zero vs colibri vs llama.cpp
- What: user asked to run DeepSeek MoE on project-zero, colibri (`shifulegend/colibri`), and
  llama.cpp and report results. Found colibri has no DeepSeek-arch loader (only GLM-5.2/Inkling/
  Kimi K3/OLMoE, one engine per family — DeepSeek referenced only as prior-art in `colibri.c`)
  and project-zero has no OLMoE-arch loader (`gguf_loader.c`'s MoE dispatch only special-cases
  `deepseek2`/`qwen35`/`qwen3moe`; an `olmoe`-arch GGUF hard-fails in the generic dense loader).
  Ran two pairwise comparisons instead of one 3-way table, both anchored on llama.cpp: (1)
  DeepSeek-V2-Lite-Chat Q4_K_S on project-zero (4.07 tok/s avg) vs llama.cpp (12.87 tok/s), T=4;
  (2) OLMoE-1B-7B-0924-Instruct on colibri (0.63 tok/s avg, 0.31-0.90 range) vs llama.cpp
  (27.50 tok/s), T=4. Full methodology, raw logs, and caveats (different CPU than the standing
  `BENCHMARK_SUMMARY.md` record; colibri's streaming design is built for disk-resident
  100B+-scale models, not this 6.9B one) in `benchmark_results/deepseek_moe_2026-08-04/README.md`.
- Why: user request, made directly in this session.
- Areas: `benchmark_results/deepseek_moe_2026-08-04/**` (new). No engine code changed — this was
  a measurement run, not a fix; the memory-bandwidth-bound MoE gap remains the open item tracked
  in `README.md`'s Help Wanted table and `docs/DEEPSEEK_Q8_HANDOVER.md`.
- Branch: `claude/deepseek-moe-benchmarks-j15vh5`.

### 2026-07-24 — Documented: no Claude/AI signature/attribution unless explicitly asked
- What: added a rule to `docs/ai/commit-log-guidance.md` (canonical) and mirrored it into the
  entry adapters (`CLAUDE.md`, `.claude/rules/core.md`, `.github/copilot-instructions.md`,
  `gemini/GEMINI.md`, `AGENTS.md`) — no Claude/AI signature or attribution (commit trailers,
  code comments, generated artifacts) unless the user explicitly asks for it in that instance.
- Why: user request, made directly in this session.
- Areas: docs/ai/commit-log-guidance.md, CLAUDE.md, .claude/rules/core.md,
  .github/copilot-instructions.md, gemini/GEMINI.md, AGENTS.md.

### 2026-07-24 — Full threads×SIMD×classifier sweep report (repo-only) + INT4-slower RCA
- What: full 52-config sweep report (`docs/design/reports/sweep-2026-07-24.html` +
  `.template.html`), raw CSVs (`docs/design/reports/sweep_2026-07-24/`), 5 terminal screenshots
  (`docs/design/screenshots/sweep_2026-07-24/`) — all committed in-repo, no external hosting.
- Why: user asked for a full threads×SIMD×classifier sweep of both engines with terminal
  screenshots and a final infographic, following the earlier F16/BF16 RCA below.
- Also: caught and fixed two methodology bugs found while building this report — an early-EOS
  short-generation measurement bug (fixed by moving to a 251-real-token run per config) and a
  concurrent-capture CPU-contention bug — both in `mistakes.md`. Root-caused why INT4 classifier
  measures slower than INT8/BF16 (nibble-unpack cost without AVX-512 VBMI + classifier already
  being cache-resident, so INT4's bandwidth saving buys nothing) — full analysis in
  `decision-log.md`; added as a Help Wanted item in `README.md` rather than fixed this pass.
- Areas: `docs/design/reports/sweep-2026-07-24.*`, `docs/design/reports/sweep_2026-07-24/*.csv`,
  `docs/design/screenshots/sweep_2026-07-24/*.png`, `docs/ai/mistakes.md`,
  `docs/ai/decision-log.md`, `README.md` (Help Wanted table + benchmark section notes).

### 2026-07-24 — Fixed FMA-latency-bound F16/BF16 GEMV kernels after user-requested RCA
- What: `parallel_matmul_f16` (`src/math/matmul_f16.c`) and `parallel_matmul_bf16`
  (`src/math/parallel_matmul.c`) AVX2/AVX-512 paths rewritten from a single FMA accumulator per
  row to 4 independent accumulators, matching llama.cpp/ggml's `ggml_vec_dot_f16` structure.
- Why: user asked why project-zero measured behind llama.cpp on a SmolLM2-135M F16 comparison and
  asked for an RCA before any fix. Repeated measurement showed the single-sample gap was noise at
  T=2 but a real ~13% gap at T=1 (zero thread-dispatch overhead), traced to the single-accumulator
  FMA dependency chain being latency-bound rather than throughput-bound.
- Areas: `src/math/matmul_f16.c`, `src/math/parallel_matmul.c`; `docs/ai/decision-log.md`,
  `docs/ai/mistakes.md`; `docs/design/reports/pz-vs-llamacpp-smollm2.html` (in-repo comparison
  report, moved off external artifact hosting per explicit instruction — all deliverables now
  live in the repo, nothing outside).
- Verified: 5-rep before/after T=1 and T=2 measurement (see decision-log), golden output
  unchanged, full gcc+clang release/test/debug clean, ASan/UBSan-clean real-model run.
- Branch: `claude/pr31-branding-cli-discussion-mwwe12`.

### 2026-07-24 — CLI banner always prints; Qwen3-MoE GGUF loader support added; rename deferred to roadmap
- What: (1) `tn_banner_print()` now shows the "PROJECT ZERO" banner for every invocation
  (TTY or piped/redirected), animated only in a real terminal — new `tn_banner_format_plain()`,
  new `tests/test_banner.c`. (2) Added `qwen3moe` GGUF architecture support (fixes issue #32):
  `MoEConfig.has_qk_norm`, new `src/transformer/qwen3moe_attention.c` +
  `src/core/qwen3moe_run_state.c` (dedicated buffers/KV-cache, mirroring the `qwen35`/MLA
  independent-head-dim precedent), new `weights_from_gguf_qwen3moe()` loader, new
  `tests/test_gguf_loader_qwen3moe.c` (synthetic GGUF fixture + real forward-pass token).
  (3) Documented the `adaptive_ai_engine`→`projectzero` rename as a deferred item in
  `.github/ROADMAP.md` (not implemented — research-only per explicit instruction).
- Why: (1) branding must not depend on the CLI's invocation path (user request, traced to
  `tools/make_screenshot.py` rendering redirected-stdout captures that never had a banner to
  begin with). (2) jpsoto's bug report — `qwen3moe` fell through to the generic dense loader,
  which expects `ffn_gate.weight` instead of the MoE router+stacked-expert tensors this arch
  actually has. (3) scoped/estimated in an earlier discussion; explicitly deferred, not executed.
- Areas: `src/cli/banner.c`/`.h`, `src/cli/main.c`, `tests/test_banner.c`;
  `src/core/gguf_loader.c`, `include/core/moe_config.h`, `include/core/weights.h`,
  `src/core/weights.c`, `src/transformer/attention.c`, `src/transformer/qwen3moe_attention.c`
  (+header), `src/core/qwen3moe_run_state.c`, `include/core/run_state.h`, `CMakeLists.txt`,
  `tests/test_gguf_loader_qwen3moe.c`; `.github/ROADMAP.md`; `docs/ai/decision-log.md`,
  `docs/ai/mistakes.md`, `docs/ai/project-overview.md`, `docs/design/review-2026-07-15.md`.
- Verified: `make release && make test && make debug`, gcc and clang, clean tree each time — zero
  new warnings, ASan/UBSan clean, all tests pass including the two new test files. Real-model
  golden-output verification of the Qwen3-MoE fix against the actual reported file is a tracked,
  not-yet-done follow-up (see decision-log's 2026-07-24 entry) — disk/network constraints in this
  session.
- Branch: `claude/pr31-branding-cli-discussion-mwwe12`.

### 2026-07-18 — README front door: Bonsai-27B x86 comparison promoted to hero + quick start
- What: added a hero block under the intro — the sweep3 headline claim (4.2-4.8x vs PrismML's
  own fork, 2.97 vs 0.70 tok/s @ t4, config + drift caveat stated, links to captures and the
  full section) with a copy-paste quick start (clone/build/curl model/run); intro line now
  names the Bonsai result alongside the BitNet one; `#bonsai` anchor added. Also removed the
  "95% of DRAM bandwidth ceiling" clause from the hero bullets — that figure predates the
  2026-07-17 probe fix (bandwidth was measured ~3x low, so the utilization claim doesn't
  survive re-derivation; see CEILING_CALCULATION.md §2/§5).
- Why: the Bonsai comparison is the repo's strongest current, fully-documented result; the
  README's own claim+proof rules (2026-06-20/21 decisions) require the hero to be the best
  verifiable claim with config stated and no stale numbers.
- Areas: `README.md`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-18 — 3-axis comparison sweep vs PrismML llama.cpp fork, screenshots + infographic
- What: 18 sequential same-session runs on Ternary-Bonsai-27B (60 tok, temp 0, one host):
  project-zero threads 0.96/1.73/2.50 + four t4 sentinels 2.73-3.12; SIMD@t4
  scalar/avx2/avx512f/vnni 2.82/3.05/2.88/3.08; classifier@t4 bf16/int8/int4 2.51/2.85/3.01.
  Fork (prism branch b1-79697f2): t1-t4 0.2/0.4/0.6/0.7 — project-zero 4.2-4.8x ahead at
  every thread count. Every run captured in a pty (screenshot PNG + raw bytes,
  `benchmark_results/sweep3_2026-07-18/`); capture tool gained opt-in PZ_CAPTURE_RAW_OUT.
  Infographic: `comparison.html` (published artifact) + `comparison_infographic.png`,
  README-linked. This host was host-A-class (L3 260 MiB, 41.9 GB/s fixed-probe).
- Fork gotchas recorded: rejects --no-conversation at runtime then loops printing prompts
  forever on closed stdin (produced a 5 GB log); needs -c 4096 (default 262K ctx = ~15 GB KV
  alloc, swap-thrash) and -st for one-shot runs.
- Process lesson (mistakes-grade, recorded here): a background llama-cli with no timeout sat
  swap-thrashing ~4 h while this session waited on its completion notification — long external
  runs need explicit timeouts and liveness checks (RSS/etime), and their output must be
  streamed/tee'd, never only piped to tail.
- Areas: `benchmark_results/sweep3_2026-07-18/**`, `tools/screenshots/cli/capture.mjs`,
  `README.md`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Ceiling push round 2: instrumentation + two evidence-based reverts + KV-line fix
- What: wired step timing into the qwen35 hybrid path (steps 4-12 + new DeltaNet steps 22/23);
  attribution: ~91% Q2_0 matmul / 6.4% scalar recurrence / <3% rest. Tried and REVERTED on
  measurement: A3a wide non-VBMI unpack (kernel is load-bound, not compute-bound — neutral)
  and sub-64-row inline dispatch (pool splitting wins even at 48 rows — slightly negative).
  Fixed the "KV Strategy: Quantized I8" line for qwen35 (F32 reality) and the ceiling doc's
  KV bound it had corrupted (32 → 128 KB/pos). Standing result unchanged: 3.56 tok/s vs 6.0
  ceiling (59%); doc now states that materially exceeding ~60% single-stream requires
  batched/speculative decode, not more kernel tuning.
- Why: user asked to aim for the ceiling; both negative results are recorded per the plan's
  "a documented dead end is a deliverable" rule (full data in CEILING_CALCULATION.md §7,
  lessons in mistakes.md).
- Verification: gcc release 0 warnings, test_q2_0_matmul 35/35 after each change and after
  each revert; interleaved same-session end-to-end A/Bs for every perf-relevant decision.
- Areas: `src/transformer/qwen35_attention.c`, `include/core/step_timing.h`,
  `src/core/step_timing.c`, `src/math/matmul_q2_0_vnni.c` (net: comment only),
  `src/cli/main.c` (KV line), `docs/architecture/CEILING_CALCULATION.md`, `docs/ai/*`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Ceiling spec + probe fix (~3x) + Q2_0 kernel optimization (+28% end-to-end)
- What: (1) `docs/architecture/CEILING_CALCULATION.md` — full spec/audit of the tok/s ceiling
  (probe methodology, 4 computation sites, per-model byte accounting, error bounds, bridging
  matrix). (2) Fixed `probe_dram_bandwidth()`'s ~3x accounting error (3 passes timed, 1 pass of
  bytes counted) + serialized volatile reads: same host 12.0 → 41.2 GB/s measured. (3) Optimized
  `dot_q2_0_row_vnni` (per-row float vector accumulator, F16C scales; `_ref` kept for A/B):
  micro-bench 1.32-1.68x (`tools/bench_q2_0`, `make bench-q2`), end-to-end 2.74/2.80 →
  3.56/3.54 tok/s (+28%), token-identical output, on the real downloaded 7.16 GB model.
  (4) calibration.c "Speed opt" line now prints computed values (was hardcoded "(INT8, ~+36%)").
  (5) Fixed stale 18B/64 block-layout comment in matmul_q2_0.h. Corrected README + RCA claims
  built on the broken probe numbers ("2.74 was at the bandwidth wall" → ~40% of true BW; honest
  ceiling ~6-7 tok/s, current utilization 59%).
- Why: user asked for detailed ceiling documentation, an independent review, and gap-bridging;
  the probe accounting bug surfaced during the planned probe improvement.
- Verification: clean gcc release/test 46/46 green (a mixed clang/gcc `build/` from earlier
  compiler cycling first produced a bogus `test_simd_vnni` link failure — the documented
  mtime-staleness Makefile trap; clean rebuild resolved it); clang compile-checks of changed
  TUs zero-warning; interleaved same-session model A/B ×2 rounds; `TN_STEP_TIMING=1` breakdowns.
- Areas: `src/core/hardware_profile.c`, `src/core/calibration.c`, `src/math/matmul_q2_0_vnni.c`,
  `include/math/matmul_q2_0.h`, `tools/bench_q2_0.c`, `Makefile`, `CMakeLists.txt`,
  `docs/architecture/CEILING_CALCULATION.md`, RCA report, README, mistakes.md.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Fix hardware profiler's hardcoded Data/token + ceiling; correct all ceiling-based claims
- What: `hardware_profile.c` computed `weight_bytes_per_tok`/`theoretical_ceiling` from
  compile-time BitNet-2B constants for every model (Ternary-Bonsai-27B: "1149 MB" instead of
  ~6.8 GB → ~6x-overstated ceiling; SmolLM2: 4.5x *under*stated). Added
  `tn_hardware_profile_set_model_bytes()` (recomputes bytes/ceiling/`model_fits_l3`/summary;
  `rebuild_summary()` extracted from the two duplicated snprintf blocks), called from `main.c`
  after GGUF weight load with real model sizes (embedding/head adjustment for Q2_0-native models,
  materialized-classifier aware; MoE overcounts, TODO). Startup box now labels its figure
  "(pre-load est.)"; corrected `[profile]` line prints post-load. Corrected the RCA report
  (§5 addendum: real ceilings, ~1.5–2x kernel headroom on host-B class, 2.74 tok/s was at host
  A's bandwidth wall) and the README's ceiling-derived claims.
- Why: found while answering "what changes reach the tok/s ceiling" — the target itself failed
  a dimensional sanity check; bug-fix policy requires fixing on discovery.
- Verification: gcc release + test 46/46 green; clang release/debug green (clang `make test`
  blocked by the container's missing clang ASan runtime — known, decision-log 2026-06-19);
  `make demo` end-to-end: corrected line prints, golden output ("Paris") intact.
- Areas: `src/core/hardware_profile.c`, `include/core/hardware_profile.h`, `src/cli/main.c`,
  `docs/ai/mistakes.md`, `docs/reports/RCA_QWEN_TOKS_DROP_2026-07.md`, `README.md`.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-17 — Consolidated RCA report for the 2.74 → ~1 tok/s Ternary-Bonsai drop
- What: Added `docs/reports/RCA_QWEN_TOKS_DROP_2026-07.md` — a single consolidated root-cause
  analysis of the post-classifier-work throughput drop, independently re-verifying the
  evidence already recorded in `mistakes.md`/`decision-log.md` (hot-path diff audit of
  `ce8e90d..HEAD`, the commit-bisection screenshots incl. the pre-VNNI control leg, and the
  host-A hardware profile recovered from git history via `git show 591333d:...pz_t4_peak.png`).
  Conclusion unchanged and now falsifiably documented in one place: host performance-profile
  change (L3 260→33 MiB, DRAM 16→~11-12 GB/s, first-touch stalls), not a code regression.
- Why: the question keeps being re-asked; scattered evidence made the answer look like an
  assertion rather than a proof. Report includes the restore/improve action plan
  (`--classifier int8/int4` same-session A/B; Q2_0 LM-head unpack profiling once a stable
  host is available).
- Areas: `docs/reports/RCA_QWEN_TOKS_DROP_2026-07.md`, README Qwen-section link.
- Branch: `claude/qwen-performance-drop-rca-pepnfp`.

### 2026-07-16 — Qwen 3.5/3.6 hybrid-attention support (Ternary-Bonsai-27B) + benchmark
- What: Full engine support for Qwen 3.5/3.6's hybrid Gated-DeltaNet/Gated-Attention
  architecture and PrismML's Q2_0 ternary GGUF packing — new
  `src/transformer/qwen35_attention.c`, `src/core/qwen35_run_state.c`, `src/math/matmul_q2_0.c`,
  `src/core/gguf_quant.c`'s `gguf_dequant_q2_0`, plus `MoEConfig`/`TransformerWeights`/`RunState`
  extensions (`has_linear_attn`, `q35_*` fields) mirroring the existing `has_mla` pattern. Ran the
  real downloaded `prism-ml/Ternary-Bonsai-27B-gguf` end-to-end and fixed 6 real bugs surfaced
  only by that real run (parser infinite loop, unexecuted macros, dotted-set namespace mutation,
  a whitespace-control lexer bug, an OOB cache write, and a transposed conv1d tensor read) — full
  writeup in `mistakes.md` (2026-07-16, "Qwen 3.6 integration: 6 real bugs"). Added
  `tests/test_chat_template.c` (18 cases). Built PrismML-Eng's `llama.cpp` fork (`prism` branch,
  group-128 Q2_0) as a benchmark/correctness comparator on the identical file.
- Why: task requested running this specific converted model in the engine, identifying other
  engines that can run it, and benchmarking against one of them.
- Areas: `src/transformer/`, `src/core/`, `src/math/`, `src/tokenizer/chat_template.cpp`,
  `include/`, `tests/test_chat_template.c`, `Makefile`, `CMakeLists.txt`, `docs/ai/mistakes.md`,
  `docs/ai/decision-log.md`.
- Result: gcc+clang release/test/debug all green; model produces coherent reasoning output
  matching the reference engine's continuation of the identical prompt token-for-token up to the
  point checked; project-zero's (unoptimized) Q2_0 kernel is markedly slower than the reference
  engine's on this 4-core host — see the benchmark artifact for the actual numbers.

### 2026-07-16 — Graceful --server shutdown (SIGINT/SIGTERM handler + flag-polling loop)
- What: `main.c`'s `--server` block used a bare `pause()` with no signal handler installed, so
  Ctrl+C (SIGINT) or `kill` (SIGTERM) used the default disposition — immediate process
  termination — meaning `pause()` never returned and `api_server_stop()` plus all of `main()`'s
  cleanup (`tokenizer_free`, `gguf_header_free`, `mapped_file_close`, `run_state_free`, etc.,
  several of them freshly added earlier the same day) was unreachable dead code in server mode.
  Added a `sigaction`-installed handler for SIGINT+SIGTERM that sets a
  `volatile sig_atomic_t g_shutdown_requested` flag (the only async-signal-safe action a handler
  can take), and replaced the bare `pause()` with `while (!g_shutdown_requested) pause();`.
  Scoped entirely inside the `--server` branch, installed right before the wait — REPL and
  one-shot `--prompt` Ctrl+C behavior (immediate kill) is unchanged.
- Making that dead code reachable for the first time immediately surfaced two more real,
  previously-latent bugs (documented in full in `docs/ai/mistakes.md`, 2026-07-16):
  1. `api_server_stop()`'s `close(ctx->server_fd)` alone doesn't reliably unblock the listener
     thread's concurrent blocking `accept()` on Linux — confirmed by an actual hang (process
     still running well past a generous timeout after SIGINT). Fixed by calling
     `shutdown(ctx->server_fd, SHUT_RDWR)` before `close()`.
  2. Testing the debug/ASan/UBSan build's server path for the first time (previously untestable —
     no reachable clean-shutdown path) surfaced a genuine unrelated UBSan finding: two GGUF
     metadata numeric-array reads in `src/tokenizer/tokenizer_gguf.c` (`scores`, `token_type`)
     did a raw pointer-cast-and-index over a zero-copy mmap pointer with no alignment guarantee
     — an unaligned load. Fixed via `memcpy` into a local, the same idiom already used elsewhere
     in this file (`str_cursor_next`) and in `gguf_reader.c`'s own scalar-field readers.
- Verification: all six gcc/clang × release/test/debug combinations green (clean `make clean`
  between each); golden "capital of France" output and tok/s unaffected; graceful SIGINT shutdown
  (exit code 0, "Shutting down..." printed, `api_server_stop()` actually runs) manually verified
  against gcc release, gcc debug (ASan/UBSan), and clang debug (ASan/UBSan) builds — no sanitizer
  errors in any of them, confirming the three fixes together.
- Affected files: `src/cli/main.c`, `src/api/http_server.c`, `src/tokenizer/tokenizer_gguf.c`,
  `docs/ai/mistakes.md`.

### 2026-07-16 — Animated GIF of the CLI banner reveal + shimmer for the README
- What: a single screenshot can't show the banner's slide-up reveal or its post-reveal shimmer,
  so added `tools/screenshots/cli/capture-gif.mjs` — a new sibling to `capture.mjs` that captures
  `script(1)`'s *timed* output (`--log-timing`, not just the final bytes) and replays it
  frame-by-frame through the same xterm.js/Playwright harness, screenshotting after every timed
  write, then encodes the frames into an animated GIF via the new `gifenc`/`pngjs` dev
  dependencies (pure-JS, no native deps — `pngjs` decodes each PNG screenshot back to raw RGBA
  for `gifenc` to palette-quantize and encode). Replay is trimmed to the chunk containing a
  configurable marker string (default `"Project Zero Engine"`, the line printed immediately
  after `tn_banner_print()` returns) so the GIF captures exactly the animation, not whatever
  prints next.
- Two real bugs found and fixed while building this (screenshot review caught both, same as the
  Phase 22.4 design-QA pattern): (1) the crop's row offset assumed `script(1)`'s own "Script
  started on ... [COMMAND=...]" header line always occupies exactly one terminal row — false;
  it wraps across a variable number of rows depending on the command's string length (long
  absolute paths push it past 100 columns easily), so a fixed "skip 1 row" offset cut into the
  banner. Fixed by detecting the banner's actual start row at runtime: do one non-timed full
  write of the whole animation slice into a throwaway page, then scan for the first row
  containing a `'#'` glyph column (the banner's own block-font content — the header line never
  contains one). (2) the crop's per-row pixel height was computed from `#term`'s own bounding
  box, which includes `capture.html`'s 16px CSS padding on all sides — dividing a padded box by
  the row count overestimates each row's height and throws the crop off by a visible row.
  Fixed by measuring `.xterm-screen` (the unpadded rendered-rows container) instead.
- Output: `docs/demo_banner_shimmer.gif` (14 frames: ~11 real animation frames at their actual
  45ms/90ms timings, plus 2 held frames on the settled state before the loop repeats), embedded
  in the README's UI/UX section above the existing static banner screenshot.
- Verification: visually confirmed by loading the actual generated GIF in a real (non-headless
  logic) browser page at multiple playback timestamps — an early frame shows the partial
  bottom-up reveal in progress, a late frame shows the fully legible, correctly-cropped
  "PROJECT ZERO" banner with no header-line leakage.
- Affected files: `tools/screenshots/cli/capture-gif.mjs` (new), `tools/screenshots/cli/
  package.json`, `tools/screenshots/cli/package-lock.json`, `docs/demo_banner_shimmer.gif` (new),
  `README.md`.

### 2026-07-16 — Fixed two real ASan leaks + added canonical bug-fix policy + web UI how-to guide
- What: the ~1.2MB ASan leak noticed during Phase 22.5 verification was fixed rather than left
  as a documented-but-unfixed finding. Root causes: (1) `tokenizer_free(&t)` in `src/cli/main.c`
  was gated on `args.tokenizer_path`, which is unset for the common GGUF-auto-load tokenizer
  path — now called unconditionally (safe: `t` is zeroed before either load path, and
  `tokenizer_free` no-ops cleanly on a zeroed struct). (2) `GGUFHeader`'s heap-allocated
  string-metadata copies had no free function at all — added `gguf_header_free()`
  (`src/core/gguf_reader.c`/`.h`), called from `main.c`'s cleanup path and both GGUF-parse-failure
  early returns. Verified clean (zero LeakSanitizer output) on both the one-shot `--prompt` and
  REPL paths after the fix, where both previously leaked on every run.
- Added `docs/ai/engineering-rules.md` § "Bug-fix policy" (any bug found gets fixed in the same
  pass, even pre-existing/unrelated ones — only large architectural fixes get deferred, and only
  with an explicit flag to the user). Synced to `CLAUDE.md`, `.claude/rules/core.md`,
  `.github/instructions/core.instructions.md`, `.agents/rules/core.md`. Recorded as a process
  decision in `docs/ai/decision-log.md` and the leak root-causes in `docs/ai/mistakes.md`
  (both 2026-07-16).
- Added `docs/WEBUI_GUIDE.md` — the how-to guide that was missing: starting the server/web UI,
  every web UI control (composer, Stop, Params sliders, theme toggle, image upload, model info
  panel), REPL commands (`/quit`, `/context`, `/think`, `/agent`, `/memory ...`), CLI flags
  (`--color`, `--web-ui`, `--static-dir`, `--cors*`, `--api-key`, `--metrics`), and an HTTP route
  reference table. Linked prominently from the top of the README's UI/UX section (previously
  that section was screenshots + short blurbs only, with no actual usage walkthrough).
- Verification: gcc + clang × release/test/debug all green; golden "capital of France" output
  and tok/s unaffected; fresh screenshots confirm the REPL (banner/spinner/shimmer) still
  renders correctly post-fix.
- Affected files: `src/cli/main.c`, `src/core/gguf_reader.c`, `include/core/gguf_reader.h`,
  `docs/ai/engineering-rules.md`, `CLAUDE.md`, `.claude/rules/core.md`,
  `.github/instructions/core.instructions.md`, `.agents/rules/core.md`,
  `docs/ai/decision-log.md`, `docs/ai/mistakes.md`, `docs/WEBUI_GUIDE.md` (new), `README.md`.

### 2026-07-16 — Phase 22.5 (continued): Live generation spinner + banner shimmer
- What: user asked for a "moving logo" like Claude Code's animated working indicator, on top of
  the one-time startup banner reveal. Added `tn_live_stats_spinner_frame()` (pure function of
  tick count, cycles through a standard 10-frame braille spinner) to `include/cli/live_stats.h`/
  `src/cli/live_stats.c`; `tn_live_stats_render()` gained a `color_enabled` parameter and now
  prepends the bold-cyan spinner glyph (distinct from the dim stats text and the green banner
  accent) before the `[N tok, X tok/s]` status line, advancing once per streamed token. Updated
  the one call site (`src/cli/repl.c`'s `ReplGenContext`/`repl_token_callback`) to thread
  `color_enabled` through. Also extended `tn_banner_print()` (`src/cli/banner.c`) with a bounded
  3-cycle dim/bold "shimmer" once the reveal finishes, rather than freezing instantly — capped at
  3 cycles (not indefinite) since the REPL blocks on stdin for the first prompt right after,
  so continuous animation would need a background thread, out of scope for a startup flourish.
- Added `tests/test_live_stats.c` (new — `live_stats.c` previously had no dedicated unit test)
  covering the new pure spinner-frame function: non-null/non-empty frames, period-10 cycling,
  variation across the cycle, and the existing tick/init counters. `tn_live_stats_render` itself
  remains manual/screenshot-verified only, same as the rest of this file's terminal-side-effect
  code.
- Verification: gcc + clang × release/test/debug all green (clean between each); golden
  "capital of France" output and tok/s unaffected; a pre-existing, unrelated ASan leak in
  `tokenizer_load_from_gguf`/`strdup` (~1.2MB, same byte/allocation count with and without this
  change) was confirmed present on the prior commit too — not introduced by this work. Screenshot
  at `docs/design/screenshots/07-cli-spinner-and-shimmer-2026-07-16T01-44-29Z.png` shows the
  spinner live during a streaming response; addendum in `docs/design/review-2026-07-15.md`.
- Affected files: `include/cli/live_stats.h`, `src/cli/live_stats.c`, `src/cli/repl.c`,
  `src/cli/banner.c`, `include/cli/banner.h`, `tests/test_live_stats.c` (new),
  `docs/design/review-2026-07-15.md`, `README.md`.

### 2026-07-16 — Phase 22.5: Animated ASCII-art CLI startup banner
- What: identified a remaining UI/UX gap — leading CLI/LLM tools (e.g. Claude Code) show an
  animated ASCII-art name banner on startup; project-zero had none. Added
  `include/cli/banner.h`/`src/cli/banner.c`: a hand-crafted 5-row block font (no figlet/external
  font dependency) covering the letters needed for "PROJECT ZERO", composed programmatically
  (`compose_banner`) so letter concatenation itself can't misalign — only the individual glyphs
  need to be correct. `tn_banner_print()` reveals the banner bottom-row-first over
  `GLYPH_ROWS` frames (~45ms/frame via `nanosleep`, not `usleep` — removed from POSIX.1-2008 and
  undeclared under this project's strict `_POSIX_C_SOURCE=200809L`), giving a "slide up into
  place" effect using only cursor-up + per-line clear (portable across real terminals and
  xterm.js). Wired into `src/cli/main.c`: shown for REPL and `--server` mode, suppressed for
  one-shot `--prompt` runs (matches Claude Code's own interactive-vs-scripted banner behavior),
  gated on `is_tty` so no escape codes ever leak into piped/redirected output. Registered
  `src/cli/banner.c` in `CMakeLists.txt`.
- Bug found and fixed during first real-terminal capture: the glyph separator was a literal
  `' '` character, but the row-printing function only treats `'.'` as blank (anything else prints
  as `'#'`) — every inter-letter gap rendered solid, garbling the banner. Fixed by using `'.'` as
  the separator. Full writeup in `docs/ai/mistakes.md` (2026-07-16).
- Verification: gcc + clang × release/test/debug all green (clean `make clean` between each,
  per the repeated stale-object lesson this project has hit before); golden "capital of
  France" output and tok/s unaffected (this is CLI-startup-only code, no generation-path
  changes); real terminal screenshot captured via `tools/screenshots/cli/capture.mjs` and
  hand-verified against the expected per-letter glyph layout — see
  `docs/design/screenshots/06-cli-startup-banner-2026-07-16T01-03-52Z.png` and the addendum in
  `docs/design/review-2026-07-15.md`.
- Affected files: `include/cli/banner.h`, `src/cli/banner.c` (new), `src/cli/main.c`,
  `CMakeLists.txt`, `docs/design/review-2026-07-15.md`, `README.md`.

### 2026-07-15 — Phase 22.4: Design QA, regression re-verification, README
- What: Wrote `docs/design/ui-ux-principles.md` (the checklist every UI/UX screenshot is graded
  against — best-practice checklist, explicit anti-patterns, a concrete "avoid the generic
  AI-generated look" list, symmetry/Gestalt principles). Built the screenshot capture tooling
  (`tools/screenshots/webui/chat.spec.mjs` — Playwright directly against a live server;
  `tools/screenshots/cli/capture.mjs` — `script(1)` + `@xterm/xterm` in a headless Playwright
  page, chosen over a hand-rolled ANSI-to-HTML converter so cursor movement/in-place updates
  render pixel-accurately). Captured and reviewed real screenshots of both the web UI (empty
  state, streaming, Stop button, sampling params, dark theme) and the CLI (color, markdown
  rendering, live tok/s) — full pass/fail writeup in `docs/design/review-2026-07-15.md`. Added a
  "UI/UX" section to `README.md` with the accepted screenshots.
- The design-QA pass caught two real issues, not just cosmetic nits — proof the gate does what
  it's meant to: (1) `webui/src/lib/ImageUpload.svelte` used a 📎 emoji as its only icon,
  violating the anti-pattern list I'd just written — replaced with an inline SVG. (2) A real bug:
  the REPL's live tok/s status line (`\r` + overwrite) was clobbering the actual streamed
  response text, since both wrote to the same terminal row with no forced newline between them —
  only visible in a real screenshot, not in any unit test. Fixed in `src/cli/live_stats.c` via
  save-cursor/jump-to-last-row/restore-cursor (full writeup in `docs/ai/mistakes.md`).
- Regression safety net (mandatory per the Phase 22 plan): re-ran golden-output checks (Paris/
  Berlin) on both the CLI and HTTP API paths after all Phase 22 structural changes (concurrency
  rearchitecture, vision-pipeline extraction, live-stats fix) — unchanged. Also caught and fixed
  a purely self-inflicted verification mistake twice during this phase: switching compiler/build
  type (e.g. `make debug CC=clang` → `make release CC=gcc`) without `make clean` in between
  leaves stale object files linked into what looks like a "release" build but is actually still
  ASan/UBSan-instrumented — always `make clean` between differing CC/build-type combinations.
- `npm audit` note carried over from 22.2 still applies (dev-dependency-only, SSR-specific
  advisories that don't apply to this static SPA).
- Verified: `make release/test/debug` green on gcc and clang after the `live_stats.c` fix; live
  end-to-end re-verification of the web UI (Playwright) and CLI (real terminal capture) with the
  fix applied, confirmed correct.
- Areas: `docs/design/{ui-ux-principles,review-2026-07-15}.md` (new), `docs/design/screenshots/`
  (new, 6 images), `tools/screenshots/**` (new), `src/cli/live_stats.c` (bug fix),
  `webui/src/lib/ImageUpload.svelte` (emoji→SVG fix), `README.md` (new UI/UX section),
  `docs/ai/mistakes.md`.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.2: Web chat UI (Vite+Svelte, embedded bundle) + image upload
- What: Added `webui/` — a Vite+Svelte SPA (chat window, streaming responses, sampling
  controls, dark/light theme, model info, image upload) built via `npm --prefix webui run
  build`. The build output is embedded into the C binary as a generated, git-committed TU
  (`src/api/webui_bundle_generated.c`, produced by the new standalone tool
  `tools/gen_webui_bundle.c`) so ordinary `make release`/`cmake --build` never need Node —
  only `make webui-bundle` (opt-in, never in `all`/`release`/`test`) does. `GET /` and
  `GET /assets/*` are served by the new `src/api/static_assets.c` (falls back to `index.html`
  for unknown top-level GETs, i.e. client-side SPA routing; supports `--static-dir <path>` to
  serve from disk in dev mode instead of the embedded bundle). `GET /` now serves the UI instead
  of the old health-check-alias JSON — `GET /health` is unchanged and remains the real check.
  New flags: `--web-ui <auto|on|off>` (default auto), `--static-dir <path>`.
- Image upload: extended `chat_request`'s JSON parser (`src/api/json_parse.c`) to accept the
  OpenAI "content parts" array form (`[{"type":"text",...},{"type":"image_url",...}]`) alongside
  plain-string content, added a new `src/api/data_url.c` base64 `data:` URL decoder (none
  existed in the codebase before), and extracted `main.c`'s ~150-line inline vision block (Phase
  34) into a reusable `src/multimodal/vision_pipeline.c` — both the CLI (`--image`) and the
  HTTP API now call the same `vision_pipeline_run()`. The server decodes an uploaded image to a
  temp file, runs the vision pipeline, and injects the result into the KV cache before
  generation, exactly mirroring the CLI's `--image` behavior; gracefully degrades to text-only
  with a logged warning if the server has no `--vision`/`--proj` configured.
- Deliberate deviations from the original plan, both justified and documented here rather than
  silently assumed: (1) the plan's "web UI framework: llama.cpp uses SvelteKit" was matched with
  a **plain Vite+Svelte SPA** (no SvelteKit/SSR) since this server only needs static files — SSR
  would add machinery with no benefit here. (2) "load the vision model once at startup" was
  **not** implemented as a persistent in-memory model; `vision_model_load_encoder/projector` are
  `mmap`-based (confirmed by reading `vision_weights_load.c`), so reloading per-request is cheap
  (an mmap() call + OS page cache), and keeping `vision_pipeline_run()`'s combined load+run
  interface (matching the CLI's existing, already-tested pattern) was simpler and lower-risk than
  splitting load/run across the connection-thread boundary.
- `npm audit` flags 7 moderate/high advisories in the pinned Svelte 4 / Vite 5 dev-dependency
  tree; all are either dev-server-only (esbuild, not exposed since this is a static build with no
  dev server shipped) or Svelte SSR-specific (this is a pure client-side SPA, no SSR at all) — a
  deliberate, documented trade-off against a costly Svelte 5 rewrite for zero applicable benefit.
- Verified: real end-to-end Playwright testing (not just unit tests) against a live server —
  page load, sending a message, streaming response, Stop button (mid-generation cancel), sampling
  params panel, dark/light theme toggle all confirmed working via screenshots. `curl`/`curl --raw`
  confirmed `GET /`, `/assets/*`, `--web-ui off` (404s), and `--static-dir` dev-mode serving.
  Golden output (Paris/Berlin) re-verified unaffected by the vision-pipeline extraction on both
  the CLI and (new) HTTP API paths. Image upload's graceful-degradation path (no
  `--vision`/`--proj` configured) verified end-to-end with a real base64 PNG; the full
  image-understanding path is *not* end-to-end verified in this environment (no vision.bin/
  projector.bin/vision-capable GGUF available to download) — the extracted logic is otherwise
  unchanged from the already-tested CLI code path (`tests/test_vision_components.c`,
  `test_vision_e2e.c`), so this is a scoped, disclosed gap, not a silent one.
- `make release/test/debug` green on gcc and clang throughout. New tests:
  `tests/test_static_assets.c` (hand-written fake manifest, not the real bundle — keeps
  `make test` Node-free), `tests/test_data_url.c`, and content-parts-parsing cases added to
  `tests/test_api_server.c`.
- Areas: `webui/**` (new), `tools/gen_webui_bundle.c` (new), `src/api/{static_assets,data_url,
  webui_bundle_generated}.c` + `include/api/{static_assets,data_url,webui_bundle}.h` (new),
  `src/multimodal/vision_pipeline.c` + `include/multimodal/vision_pipeline.h` (new, extracted
  from `main.c`), `src/api/{json_parse,http_server}.c`/`include/api/{chat_request,server_config}.h`
  (content-parts parsing, vision wiring), `src/cli/{args,main}.c`/`include/cli/args.h` (new
  flags), `CMakeLists.txt` (new sources), `Makefile` (`webui-bundle` target), `.gitignore`
  (`webui/node_modules/`, `webui/dist/`).
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.3: CLI/REPL polish (color, progress, live tok/s, markdown)
- What: Added `--color <auto|always|never>` (respects `NO_COLOR`), a coarse 4-stage model-load
  progress indicator (TTY in-place `\r` updates, plain one-line-per-stage otherwise), a live
  tok/s indicator updated per-token during REPL generation, and incremental markdown rendering
  (bold, inline code, fenced code blocks) for REPL output — handling constructs whose delimiters
  are split across separate streamed token pieces (e.g. `"**bo"` + `"ld**"`). Regrouped
  `--help` output into sections (Model & Generation / Hardware / Server / Multimodal / Memory &
  RAG / Output) with worked examples. Only the REPL path is affected — the one-shot `--prompt`
  path and the HTTP API's SSE callback are untouched, matching the plan's scoping.
- A manual TTY smoke test (via `script`) surfaced a real UX rough edge in the first cut of the
  markdown renderer: an unterminated code fence (common whenever `max_tokens` cuts generation off
  mid-block) buffered the ENTIRE rest of the response until the final flush, defeating live
  streaming. Fixed with a bounded safety valve (`MD_MAX_PENDING_UNCLOSED`, 4 KiB) — an opening
  marker that hasn't found its close within that many buffered bytes is flushed as plain text
  instead of waiting indefinitely, covered by a new test
  (`test_unclosed_fence_eventually_flushes_without_waiting_for_end`).
- Why: closes the CLI-polish gap vs. leading engines (colored output, progress bars, live stats,
  markdown rendering) identified in the original UI/UX audit.
- Areas: `src/cli/{color,progress,live_stats,md_render}.c` + matching headers (new),
  `src/cli/{args,main,repl}.c`/`include/cli/args.h` (new `--color` flag, progress-stage hooks,
  REPL composite callback), `CMakeLists.txt` (four new CLI sources registered),
  `tests/test_{color,progress,md_render}.c` (new).
- Result: `make release/test/debug` green on gcc and clang; new unit tests cover color
  resolution, progress-line formatting, and markdown rendering (including the split-delimiter
  and unclosed-construct edge cases); manual REPL smoke test under a real pty (`script`)
  confirmed live progress stages, live tok/s updates, and markdown styling all render correctly;
  one-shot `--prompt` golden output (Paris, 64 tok/s) unaffected.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.1: HTTP API hardening + concurrency rearchitecture
- What: Added CORS (`--cors`/`--cors-origin`), optional API-key auth (`--api-key`), `/metrics`
  (Prometheus text exposition, `--metrics`), `/docs` + `/openapi.json` (static OpenAPI 3.0 +
  hand-rolled docs page, no Swagger-UI dependency), and `POST /v1/chat/completions/cancel`
  (stop an in-flight generation). Rearchitected `http_server.c` from one serial listener thread
  to a detached-per-connection-thread model, with a `generation_mutex` serializing only the
  actual `generate_with_callback` calls (a second concurrent chat request gets `429` immediately
  rather than blocking). `generate_with_callback`'s `TokenCallback` now returns `int` (0 =
  continue, nonzero = stop early) so cancellation can actually halt the generation loop, not just
  the client's view of it. Raised `HTTP_MAX_BODY_BYTES` 512 KiB → 8 MiB ahead of Phase 22.2's
  image uploads.
- Real end-to-end testing (live server + `curl`/`curl --raw` against the SmolLM2-135M demo
  model) surfaced and fixed four pre-existing HTTP protocol bugs the "untested socket layer"
  label had been masking — see `docs/ai/mistakes.md` (2026-07-15 entry) for the full list
  (recv-loop hang on bodyless GETs, `Content-Length: 0` sent before the real non-streaming body,
  a false `Transfer-Encoding: chunked` claim over unframed bytes, and no `SIGPIPE` handling).
  Also fixed a bug introduced by the new cancel feature itself: the id registered internally was
  the raw id, but clients only ever see the `"chatcmpl-"`-prefixed id in the stream, so a client
  echoing it back to the cancel endpoint would never match — fixed by registering under the same
  public, prefixed id the client observes.
- Why: closes the biggest UI/UX gap vs. leading engines (CORS/auth/metrics/docs/cancel) and is a
  prerequisite for Phase 22.2's web UI (needs real CORS + a working stop button).
- Areas: `src/api/{server_config,cors,auth,metrics,openapi,cancel,http_server,sse_stream}.c` +
  matching headers, `src/transformer/generate.c`/`include/transformer/generate.h` (callback
  return type), `src/cli/{args.c,main.c}`/`include/cli/args.h` (new flags), `CMakeLists.txt`
  (six new API sources registered), `tests/test_{cors,auth,metrics,cancel,openapi}.c` (new).
- Result: `make release/test/debug` green on gcc and clang (ASan/UBSan); a ThreadSanitizer build
  of the full engine showed zero race warnings under concurrent traffic (metrics/models/health/
  docs requests firing while a generation held the mutex, correctly getting `429` for concurrent
  generation attempts); golden output ("Paris"/"Berlin") unchanged through both the CLI and the
  now-hardened API; manual verification of CORS allow/deny, auth 401/200, streaming, non-
  streaming, and mid-stream cancellation all confirmed working via live curl sessions.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-07-15 — Phase 22.0: docs groundwork for Web UI & API/DX hardening
- What: Recorded the Phase 22 plan (web chat UI via Vite+Svelte embedded in the binary, HTTP API
  hardening with a concurrency rearchitecture, CLI/REPL polish, mandatory design-QA + regression
  screenshots) before any code changes. Justified and documented the `api` scope in
  `tool-sync-policy.md` (adapter files to be added once 22.1 lands).
- Why: `docs/ai/**` is canonical and updated before code per policy; this is a large multi-phase
  effort and needs the decision trail written down first.
- Areas: `docs/ai/decision-log.md`, `docs/ai/project-overview.md`, `docs/ai/tool-sync-policy.md`.
- Branch: `claude/project-zero-ui-ux-gaps-h54mdc`.

### 2026-06-19 — Portable `make dist` build + GitHub Release pipeline
- What: Added a portable distribution build and a release workflow that attaches a prebuilt
  x86-64 Linux binary to a GitHub Release. New `make dist` target compiles the bulk at
  `-march=x86-64-v2` with per-file SIMD ISA flags (AVX2/AVX-512/VNNI) so runtime `simd_dispatch`
  lights up the best tier on the host; `simd_dispatch.c` is compiled at the baseline with
  `-DTN_FORCE_DISPATCH_ALL` (new guard, no SIMD codegen there) so all branches are present;
  static `-static-libstdc++ -static-libgcc` leaves only libc/libm deps. Added a `--version`/`-v`
  flag (works without `--model`) and a `-DDAVROS_VERSION` build stamp (banner no longer hardcodes
  "Phase 16"). CMake gains an off-by-default `PZ_DIST` option mirroring the Makefile.
- Why: user asked for a prebuilt x86-64 binary on a GitHub Release, tested thoroughly; the
  existing `-march=native` release is not distributable on varied CPUs.
- Areas: `Makefile` (dist target, per-TU ISA rules, version stamp), `src/math/simd_dispatch.c`
  (`TN_FORCE_DISPATCH_ALL`), `src/cli/{args.c,main.c}` + `include/cli/args.h` (`--version`),
  `CMakeLists.txt` (`PZ_DIST`, `PZ_VERSION`), `.github/workflows/release.yml` (new),
  `.github/workflows/ci.yml` (dist build-check), `docs/RELEASING.md` (new).
- Result: gcc release/test(46)/debug/dist and clang release/debug/dist green; portable binary
  links only libc/libm; golden output (France→Paris, Germany→Berlin) correct across
  scalar/avx2/avx512f/vnni and T=1/2/8 on the SmolLM2-135M F16 model.
- Commit/PR: on branch `claude/x86-64-github-release-8xduj2`.

### 2026-06-14 — Docs reflect dense GGUF support (SmolLM2 + generic loader)
- What: README, ROADMAP, and project-overview said the engine runs only BitNet and
  DeepSeek-V2-Lite, but the benchmark docs (`.claude/BENCHMARK_SUMMARY.md`,
  `docs/PERFORMANCE_CEILING_REPORT.md`) already benchmark **SmolLM2-135M-Instruct F16**
  (dense GGUF) up to 83.79 tok/s, and `config_from_gguf()` in `src/core/gguf_loader.c` is
  architecture-agnostic. Added a third support tier: dense GGUF transformers (Llama-family)
  via the generic loader, with SmolLM2 as the verified model and other architectures flagged
  as loads-but-untested. MoE/MLA acceleration remains DeepSeek-V2-specific.
- Why: docs understated actual, already-tested capability; user asked for the correct picture.
- Areas: `README.md` (intro, new "Dense GGUF Models" section, footer), `.github/ROADMAP.md`
  (perf snapshot), `docs/ai/project-overview.md` (Purpose). Lean adapters (AGENTS/copilot/
  GEMINI/CLAUDE) left as-is per tool-sync-policy — they describe the targeted/special-cased
  architectures, not an exhaustive model list. Historical benchmark addenda left untouched.
- Branch: `claude/readme-llm-support-docs-3tg13v`.

### 2026-06-14 — README accuracy pass + repo best-practices + docs reorg
- What: (1) Corrected README intro to match canonical scope (BitNet + DeepSeek-V2-Lite
  GGUF + vision/agentic/RAG), kept "written in C", reframed Python as temporary
  dev/test tooling (zero-Python goal), added LLM-agnostic goal. (2) Reconciled the
  Phase 21 HTTP API claim to 🔄 partial/experimental across README, ROADMAP, and
  project-overview (it is real and wired but serial/loopback-only/untested-in-CI).
  (3) Added community-health files: `.github/CODEOWNERS`, `.github/dependabot.yml`,
  `.github/ISSUE_TEMPLATE/config.yml`, `.editorconfig`, `CITATION.cff`. (4) Moved 27
  archival/design/report `.md` files out of the repo root into
  `docs/{architecture,phases,reports,weight-loading}/` and `docs/`, leaving 8 entry-point
  docs at root; rewrote all inbound markdown links path-aware and fixed 4 dangling links
  (verified 0 dangling repo-wide).
- Why: README/roadmap/overview contradicted each other and the tree; root had 35 `.md`
  files hurting discoverability; repo was missing standard GitHub best-practice files.
- Areas: `README.md`, `.github/ROADMAP.md`, `docs/ai/project-overview.md`, `.editorconfig`,
  `.github/CODEOWNERS`, `.github/dependabot.yml`, `.github/ISSUE_TEMPLATE/config.yml`,
  `CITATION.cff`, and `docs/{architecture,phases,reports,weight-loading}/**`.
- Branch: `claude/readme-accuracy-review-y9jk7u`.

### 2026-06-07 — Document branch-hygiene convention
- What: Added a "Version control & branch hygiene" section to `engineering-rules.md` (delete
  merged branches; enable auto-delete-head-branches; avoid flag/placeholder branches; don't
  commit artifacts/models/logs).
- Why: post-merge cleanup surfaced redundant branches; this sandbox's git proxy blocks ref
  deletion, so the convention + the repo auto-delete setting prevent future accumulation.
- Areas: `docs/ai/engineering-rules.md`. Canonical-only (adapters stay lean per tool-sync-policy).

### 2026-06-07 — Cross-tool AI development system
- What: Added `docs/ai/**` canonical docs + Claude/Copilot/Antigravity adapters.
- Why: one source of truth; continuity across Claude Code, GitHub Copilot, Antigravity.
- Areas: `docs/ai/`, `CLAUDE.md`, `.claude/rules/`, `.claude/skills/`, `.github/`, `AGENTS.md`,
  `gemini/GEMINI.md`, `.agents/`.
- Commit/PR: (this change) — see commit checkpoints in PR to `master`.

### 2026-06-07 — Green CI + regression verification (PR #6, merged `cb9fa52`)
- What: Fixed the CI cascade and verified no regression across SmolLM2/BitNet/DeepSeek.
- Why: CI had never run to completion; ensure merge-safety and no regression.
- Areas: `tests/test_blackbox.c`, `tests/audit_sliding_window_crash.c`,
  `tests/test_vision_components.c`, `Makefile`, `src/core/run_state.c`,
  `docs/REGRESSION_VERIFICATION_2026-06-07.md`.
- Result: all 7 CI checks green on PR #6 and on `master`; secrets scan clean (215 commits).

### 2026-10-07 — `safe_alloc` foundation + Q2_0 batch-matmul allocation carve
- What: new `include/memory/safe_alloc.h`, `src/memory/safe_alloc.c`,
  `tests/test_safe_alloc.c`; `run_state.c` now uses the shared `tn_alloc_too_large()`;
  `matmul_q2_0_vnni.c` carves one checked allocation instead of five `malloc`s;
  `generate.c` uses `tn_safe_malloc` for the required prompt-token buffer.
- Why: deterministic OOM trapping (macOS over-commit) + fewer hot-path allocations, per
  `engineering-rules.md` (trap absurd allocations; reuse existing helpers).
- Areas: `include/memory/`, `src/memory/`, `src/core/run_state.c`,
  `src/math/matmul_q2_0_vnni.c`, `src/transformer/generate.c`, `tests/test_safe_alloc.c`.
- Verified: `make release` clean for gcc and clang; `test_safe_alloc` 40/40 under ASan/UBSan.

### 2026-10-29 — Reader-facing docs rewritten to the owner's style rule
- What: `docs/BENCHMARK.md` rewritten (one section per machine, tables, links to data; investigation
  narratives replaced by links to `mistakes.md` and the RCA report); "real" removed from README,
  WEBUI_GUIDE and benchmark-folder READMEs; 2026-10-22 single-run screenshot numbers no longer
  shown in place of best-of-3; rule added as DoD #7 "Reader-facing docs style".
- Why: owner review — every line must say something the reader needs.
- Areas: `README.md`, `docs/BENCHMARK.md`, `docs/WEBUI_GUIDE.md`, `benchmark_results/*/README.md`,
  `docs/ai/engineering-rules.md`, `.claude/rules/docs.md`, `AGENTS.md`, `.github/copilot-instructions.md`.
