# The Intel NPU through OpenVINO: a `davros-openvino` backend module

Status: 2026-11-25 (ROADMAP 5.7). `davros-openvino` exists: `--device openvino` runs prompt
chunks of a dense Llama-family model on the NPU while the CPU decodes (prefill-only placement,
"The module as built" below). The probe and the prompt-chunk graph are measured under
"Measured".
The host is wini (Windows 11, Core Ultra 7 258V "Lunar Lake", Arc 140V 16 GB, Intel AI Boost
NPU, 31.5 GB, NPU driver 1005540 as OpenVINO reports it). OpenVINO 2026.4.1 is unpacked under
`C:\Users\gregb\dv4` as below; nothing else was installed.

## Install (wini, done 2026-11-24 with the owner's approval)

The archive needs no installer and no admin rights. It unpacks to one directory, and the
module finds its DLLs through that directory.

```powershell
# OpenVINO 2026.4.1 runtime, Windows x64, MSVC dynamic CRT (/MD, matches davros's CMake build)
$u = 'https://storage.openvinotoolkit.org/repositories/openvino/packages/2026.4.1/windows/openvino_toolkit_windows_2026.4.1.22982.07f9c262b05_x86_64.zip'
curl.exe -fL -o $env:USERPROFILE\dv4\ov.zip $u
(Get-FileHash $env:USERPROFILE\dv4\ov.zip -Algorithm SHA256).Hash
# expect 501EDF3A46210DED7D78A6D7D630F5EE4DEF80598B8AA0EF358A6CD435264084
tar -xf $env:USERPROFILE\dv4\ov.zip -C $env:USERPROFILE\dv4
```

That gives `openvino_toolkit_windows_2026.4.1...\runtime\{include,lib\intel64\Release,bin\intel64\Release}`:
the C API headers (`openvino/c/*.h`), `openvino_c.lib`, and the DLLs, including
`openvino_intel_npu_plugin.dll`. The archive is 230 MB (sha256 above, from
storage.openvinotoolkit.org). The NPU plugin uses the NPU driver already on the host; the
driver is not part of OpenVINO.

## What the NPU can and cannot do

The NPU runs compiled graphs only. It has no public kernel language. The driver compiles a
graph (OpenVINO IR) into a blob, which takes seconds to minutes the first time. OpenVINO caches
the blob when `CACHE_DIR` is set. Shapes are fixed at compile time. llama.cpp's OpenVINO backend
therefore runs the NPU with a fixed prefill chunk of 256 rows and no stateful KV, and validated
Llama-3.x, Qwen2.5/3, Phi and Gemma-3 on a Lunar Lake NPU with Q4_0 weights (Q6_K requantized
to Q4_0 with 128-wide groups); see `docs/research/models-and-accelerators.md` "Intel NPU".

This makes the NPU a prefill device. One decode row through a graph built for 256 rows wastes
the NPU, and a graph built for one row pays the launch cost (a few hundred microseconds) on
every token, a cost a decode step on the CPU does not have.

## The OpenVINO C API has no graph builder

The C API (`src/bindings/c/include/openvino/c/`, tag 2026.4.1) reads, compiles and runs
models, but it cannot construct one op by op: that is the C++ `ov::op::v*` API. The two ways
to give it a model without a file on disk:

1. `ov_core_read_model_from_memory_buffer(core, xml, len, weights, &model)` with IR v11 XML
   that the module writes into a string, and a weights `ov_tensor_t` made with
   `ov_tensor_create_from_host_ptr` over the module's packed weight buffer. The XML names each
   constant by offset and size into that buffer.
2. A small C++ TU inside the module, built against OpenVINO's C++ headers, that builds the
   `ov::Model` with `ov::op::v0::Parameter`, `v0::MatMul` and friends.

The module uses (1). IR XML is a documented, versioned format (`<net version="11">`, layers and
edges), the writer is a few hundred lines of C, and the module keeps davros's C-only rule (the
CUDA module's one C++17 TU aside). The `.bin` half of IR is exactly the weights tensor, so
the module never copies weights through a file.

## Weights on the NPU

The NPU plugin's weight compression wants symmetric INT4 or INT8 with per-group scales,
expressed in IR as a `Constant` of type `u4`/`i4`/`i8`, a `Convert` to f16, a `Multiply` by an
f16 scale constant (and a `Subtract` of a zero point for u4), then `MatMul` with
`transpose_b=true`. The plugin pattern-matches that subgraph into its compressed matmul.

- GGUF Q4_0 maps directly: 32 weights per block, f16 scale, values `q - 8`. Repack to
  `u4[rows][cols]` plus `f16[rows][cols/32]` scales and a constant zero point of 8. No
  requantization, so the NPU computes on the same codes as the CPU's Q4_0 kernel.
- GGUF Q8_0 maps to `i8[rows][cols]` plus `f16[rows][cols/32]`.
- K-quants (Q4_K, Q6_K) have nested scales the pattern does not express. Requantize them to
  Q4_0 at upload, as llama.cpp does, through `DvHost.dequant` and a Q4_0 quantizer (the
  CPU's `quant/kquant.c` has `quantize_row_q4_0_ref`). That changes the numbers: the NPU part's
  output is then compared by cosine similarity, not bit for bit.

The repacked weights live in host memory (the NPU shares RAM on Lunar Lake). A Q4_0
SmolLM2-1.7B is about 1 GB; the repack doubles that while the part exists, because the CPU keeps
its own copy for decode.

## The module as built (2026-11-25)

The plan below this section was written before the module; where they differ, this section is
what the code does.

- **A prefill part, not a layer range.** `DvBackendOps` gained two ops (ABI 10, appended after
  placement's ABI 8 ops and the encoder ops of ABI 9; a module of ABI 7 to 9 from the same
  build loads with them absent):
  `prefill_begin(part, DvPrefill)` and `prefill_end(part)`. A prefill part holds every layer and keeps no KV. `DvPrefill` carries one
  sequence's chunk (its embeddings, its start position) and two callbacks, `kv_get` (layer l's K
  or V of positions `[0, pos0)`, laid out `[n_kv][stride][head_dim]`) and `kv_put` (the chunk's
  K or V, same layout), both called on the caller's thread inside begin and end. So the KV
  stays in the host's `RunState`, contiguous or paged, where the CPU decodes from it; nothing
  moves between devices but the rows. `begin`/`end` and the step interface are unused (begin
  refuses).
- **The graph (`src/ov/ov_graph.c`).** Built from the loaded `TransformerWeights`, every layer
  for C rows, stopping before the final norm (the host runs the head with the CPU's kernels).
  Inputs: the embeddings, the RoPE cos and sin tables (host-computed for the rows' positions),
  an additive mask `[C][P + C]`, and with P > 0 each layer's past K and V `[n_kv][P][hd]`.
  Outputs: the hidden states and each layer's K (after RoPE) and V of the chunk. Q8_0 keeps its
  codes, Q4_0 its nibbles (u4, zero point 8); other types are dequantized through
  `DvHost.dequant` and stored as i8 blocks of 32 with an f16 scale (amax / 127), not as Q4_0.
  Q4_K that the loader repacked for its x8 kernel (any AVX2 host) is read back to GGUF rows
  first (`dv_q4k_unpack_x8`).
- **One graph per past length.** P = 0 (a chunk at position 0), then C, 2C, 4C, ... below the
  context, and the context itself: a chunk at `pos0` runs on the smallest P >= `pos0` with the
  rest of the past masked. Each compiled graph holds its own copy of the weights (on the NPU a
  graph's blob is about the model file's size) and P positions of past K and V inputs, so the
  host caps the last P at what takes at most half the free RAM (`prefill_graph_past`, printed at
  start) and a chunk past it runs on the CPU. `part_memory` reports what the module holds (the
  CPU plugin's IR weights, the mapped cache files, the past inputs); the plugin's own copy is not
  reported by OpenVINO. The IR's weights are freed after the compile except on the CPU plugin,
  which reads them as constants from then on. The graphs are made on a thread of the module and kept in the
  davros cache (`$DAVROS_CACHE_DIR/openvino`, else `$XDG_CACHE_HOME/davros/openvino`,
  `%LOCALAPPDATA%\davros\openvino`, `~/.cache/davros/openvino`) as `<key>.ovblob` files the
  module writes itself (`ov_compiled_model_export_model`, then a rename) and reads with
  `ov_core_import_model`. The key hashes the graph's IR, its weights, the device and the line
  `device_driver` gives (the plugin's build and the NPU's `NPU_DRIVER_VERSION`), so a new driver
  or OpenVINO compiles afresh. The thread first loads every cached graph at normal priority,
  then compiles the rest at idle priority (below); the start-up log says which graph came from
  where, and warns when the cache cannot be written. `--device-cache-mb` bounds the cache
  (default 32768 MiB, about two SmolLM2-1.7B models with every graph: one takes about 16 GB on
  the NPU; 0 for no cap): after each graph it writes, the module removes the least recently
  used `.ovblob` files (a load marks its file used) until the rest fit, never a graph of the
  running part and no file that is not a graph (`ov/ov_cache.c`). The cap reaches the module
  through `DvHost.device_cache_bytes` (ABI 23). `prefill_begin` answers 1
  ("not now") for a P whose graph is not ready and the batch core runs that chunk on the CPU,
  so the server answers at once and the NPU joins when ready (`/metrics`
  `davros_prefill_device_declined_rows_total`).
- **Placement (`engine/prefill_dev.c`, `batch_core.c`).** With a prefill device the model runs on
  the CPU (no device parts, the batch core even at `--parallel 1`). Each step, the oldest job
  whose next rows are prompt rows sends its next C rows (`--parallel-batch`, 256 by default with
  `--device openvino`) or the rest of its prompt to the device, if at least the floor's rows, and
  the CPU runs the step's other rows (decode rows of other requests) at the same time; the device's chunk is
  collected after the CPU's rows. Other jobs' device chunks wait for a later step instead of
  running on the CPU. A request with a LoRA adapter, steering or prompt logprobs stays on the
  CPU. The floor (row 5-47) is where the CPU's prompt step of k rows takes as long as one device
  chunk: the batch core times the device's chunks and the CPU's prompt steps (a start-up line at
  16 and 64 rows, then served steps) and moves it between 1 row and C, 32 until both are timed;
  `features.device.prefill.floor` shows it. On wini it settles near 32 for both SmolLM2 sizes, so
  serving there measured the same as a fixed 32; it moves where a device or CPU is slower.
- **Off (row 5-48).** Under `--placement auto` (the default) the same two costs decide whether
  the device takes chunks at all: once its chunk takes more than 1.1 times the CPU's step over
  as many rows, it turns off and back on only when its chunk is no dearer than the CPU's (each
  change moves new requests' KV to another cache key, so it does not flip on noise). While it
  is off, a request that starts is the CPU's, as on a server without the device: its KV is keyed
  as the CPU's and reused block by block, not by chunks; the chunks of requests already running
  run on the CPU too (they leave the disk store and block cache, as after a declined chunk).
  Every 32 prompt chunks the CPU runs, one goes to the device as a probe: the device runs the
  job's next chunk but the job does not take its rows (no logits; the CPU computes them in a
  later step, over the K and V the device wrote, which no row read), in a step laid out as when it
  is on, so its time is the one it would serve at; a timed probe replaces the device's cost, so
  a device that got faster comes back at once. `--placement single` never turns it off. The
  server says so at start, logs each change, and shows `features.device.prefill.may_off` and
  `off` in `/v1/config`; `davros_prefill_chunks_total{by="device"|"cpu"}` counts the chunks.
- **The prefix cache.** A row's bits depend on which device ran it and on the chunk it ran in,
  so with a prefill device cached KV is reused only up to a multiple of the chunk C: a prompt's
  chunks start at 0, C, 2C, ... on every run, cold or warm. The block cache gets only blocks a
  cold run fills the same way (the slot's `canon`: reused aligned blocks, then each whole
  device chunk in order); a declined chunk, decode rows and a chunk cut short by the pool stop
  it, and such a job's KV skips the disk store too. A block another request registered first
  stands in for the slot's own in the chain (a short prompt that shares a long one's opening).
  A preempted job's prompt recompute runs on the device in the same chunks. `KvKey.dev` (a hash
  of the module, device, driver line and C) keeps device KV apart from the CPU's in every cache,
  the disk store included. The cost is reuse below one chunk: measured in the report.
- **Text.** Greedy text can differ from a CPU-only server's, for two reasons. The larger one is
  the CPU's: its Q8_0 and Q4_0 kernels round each activation to 8 bits before the dot product,
  and the graph does not. On one 256-row SmolLM2-135M Q8_0 chunk the NPU's K and V are within a
  worst row cosine of 0.99995 of the CPU's with unrounded activations
  (`tn_q8_0_f32_activations`), while the CPU's own 8-bit path is 0.9727 from it; with
  unrounded activations on the CPU the NPU server's text equals the CPU-only server's on 5 of 5
  prompts (2 of 5 as shipped), and on 5 of 5 for Llama-3.2-1B Q8_0 with OpenVINO's CPU plugin.
  The smaller one is the NPU's f16 (its plugin refuses an f32 precision hint): on SmolLM2-1.7B
  Q8_0 3 of 4 prompts match either way, a different one differing, so there the f16 decides some
  near ties too. Short prompts (under the floor, 32 rows until it is measured) never reach the device. Running the CPU-only
  server's prompt rows on unrounded activations was measured and not kept: one more prompt in
  eight agrees, at 3-3.7x its prompt time. Measurements: `docs/reports/npu-openvino-wini-2026-11-25.md`.
- **Completion.** `prefill_begin` hands the host the chunk's wait (`DvHost.wait_offload`): the
  engine runs it on libxtc's blocking pool while the device thread goes on (the step is left in
  flight once the CPU's rows are done, as a GPU stage's is), and calls `prefill_end` once it
  returned. A caller that does not take the wait gets the old way: `prefill_end` blocks in
  `ov_infer_request_wait_for`. No fence fd either way.
- **Compiling beside serving.** The NPU's compiler runs on the CPU. A compile runs at idle
  priority (nice 19 on Linux) and the compiler gets `COMPILATION_NUM_THREADS` 1
  (`DAVROS_OV_COMPILE_THREADS` overrides) where the device lists the property: at normal
  priority a SmolLM2-1.7B compile slowed the CPU's decode from about 8 to 0.12 tok/s and a
  request ran past `--step-timeout` (both under Windows power throttling, before davros opted
  out of it; the opted-out CPU decodes that model at 30-40 tok/s). At one compiler thread a 135M
  graph takes 27-88 s. A 1.7B graph took 23-35 minutes (15 at full speed), measured under Windows
  power throttling. Loading a cached graph runs at normal priority: at idle priority, through
  OpenVINO's own `CACHE_DIR`, a cached 1.7B graph took 106-261 s against 0.4 s at normal priority
  (also measured under the throttling).

## The module (plan, 2026-11-24)

`davros-openvino.dll` (`.so` on Linux), loaded by `dv_backend_load("openvino")` like
`davros-vulkan`. It links `openvino_c` and nothing of davros, and gets what it needs through
`DvHost` (ABI 7). The main binary links nothing new.

| `DvBackendOps` | What the module does |
|---|---|
| `list` | `ov_core_create`, `ov_core_get_available_devices`; one line per device whose name starts with `NPU` (and `GPU.*` when asked, see below); -1 with the reason when `openvino_c.dll` or the NPU plugin is missing |
| `open` | the core, `CACHE_DIR` = `<davros cache dir>/openvino`, `PERFORMANCE_HINT=LATENCY` |
| `supported` | dense decoder layers with RMSNorm, RoPE, GQA and a SiLU MLP (Llama, Qwen2/3, SmolLM2, Mistral); weights Q4_0, Q8_0 or a K-quant to requantize; NULL or the reason |
| `part_create` | repack the layer range's weights; write the IR; read and compile it for a static `[C][dim]` input, C = the chunk (`max_rows`, 256 by default); one infer request |
| `begin` | copy n <= C rows into the input tensor, pad to C, `ov_infer_request_start_async`; `*fence_fd = -1` is not possible (the step is not done), see "Completion" |
| `end` | wait for the callback, return `[n][dim]` hidden states |
| `same_kernel_rows` | `max_rows`: every step runs the same graph |

### What the graph holds

What runs today (`tools/ov_prefill.c`): every layer of the range in one static graph for a chunk
of C rows starting at position 0, attention included, with a causal mask and the RoPE tables as
constants. The chunk is the whole context, so no KV enters the graph. This proves the ops, the
weight pattern and the numerics; it serves only a first prompt chunk.

What a backend part needs puts the KV in the graph as explicit inputs: `K_past`, `V_past` of
static shape `[n_kv_heads][P][head_dim]` for a fixed past capacity P, a mask input for the
valid positions, the positions as an input (RoPE computed in the graph), and K and V of the
chunk as outputs. The host writes the chunk's K and V into the KV of the device that decodes
those layers. P must be fixed at compile time; one graph per power-of-two P (512 .. max_seq)
bounds the number of compiles.

Splitting each layer into two graphs around a CPU attention (an earlier plan) is not needed: the
NPU compiles the attention.

### Completion

`begin`'s contract asks for a pollable fd or -1 when the step already finished. OpenVINO
completes on an OpenVINO thread and has no pollable fd on Windows, so the module hands the host
the chunk's wait instead (`DvHost.wait_offload`, as CUDA does; row 2-09): `prefill_begin` starts
the request and passes `chunk_wait`, which calls `ov_infer_request_wait_for` with the host's
slice. The engine's waiter runs it on libxtc's blocking pool, the CPU step whose chunk it is
stays in flight meanwhile, and the device thread is free; `prefill_end` then only collects. This
needs no libxtc change (`xtc_blocking_run` works on Windows).

## Placement

Placement (5.4) chooses parts per device from measured step times (`placement_cost_fit`). The
NPU enters as a prefill-only part:

- a step whose prefill rows reach the chunk floor (say 64) sends its prefill rows through the
  NPU part, and the decode rows of the same step run on the CPU (or the Arc) as now;
- the NPU part returns hidden states and K/V rows; the CPU part that owns the layers' KV stores
  them, so a slot's KV never moves (backend.h's rule);
- the planner measures the NPU part at C and C/2 rows at start, and uses it only when a chunk on
  the NPU plus the hand-off beats the same chunk on the CPU while the CPU decodes.

The interface needs one addition for that, ABI 8: a `min_rows` in `DvPartSpec` (the part
refuses smaller steps) and a batch-core path that splits a step's rows between two parts that
hold the same layers. That is the larger part of the work and comes after the module proves a
speed-up.

The Arc 140V is also an OpenVINO device (`GPU.0`). The same module could compile the same
graph for it; that is not the plan (davros's Vulkan module already runs the Arc for decode and
prefill), but it gives a second check of the IR writer on a device with dynamic shapes.

## Measured (wini, 2026-11-25): where the chunk's time went

Profiled with `ov_prefill`'s `DAVROS_OV_PROFILE=1` (OpenVINO `PERF_COUNT`, device time per op
type and per node), the 275 ms SmolLM2-135M chunk of 2026-11-24 was RoPE: the gather,
broadcast and concat form put eight Multiply nodes per layer on the NPU's DSP ("Shave") at
about 2 ms each, 96% of a layer's device time, while the projections ran on the matrix engine
("DPU") in 0.07 ms. Two changes, both in the graph:

| Change | 1 layer, 256 rows | 30 layers, 256 rows | compile, 30 layers |
|---|---|---|---|
| before (gather RoPE, MatMul-Softmax-MatMul) | 23.5 ms | 275 ms | 673 s |
| RoPE as `x * cos + (x R) * sin`, R a fixed `[hd][hd]` +-1 matrix (a DPU matmul) | 1.47 ms | 31.2 ms | 81 s |
| and attention as one opset13 `ScaledDotProductAttention` | | 27.3-29.9 ms (8 600-9 400 rows/s) | 86 s |

Tried and not kept: an RMSNorm form OpenVINO's RMS fusion matches (Power on the DSP, no
gain); `NPU_USE_NPUW=YES` (27 -> 38.9 ms a chunk); `NPU_USE_NPUW=YES,NPUW_FOLD=YES`
(compile 86 s -> 5.3 s, but 109 ms a chunk; SmolLM2-1.7B 886 s -> 47 s, 143 ms -> 346 ms).

With the KV graph (inputs and outputs above): 135M chunk 1 (P 0) 26.7 ms, chunk 2 (P 256,
reading chunk 1's KV) 31.2 ms, hidden states worst row cosine 0.99998 against davros's CPU,
last-row argmax equal. SmolLM2-1.7B Q8_0, one chunk: 142.8 ms (1 793 rows/s), MatMul on the
DPU 80% of device time, logits cosine 0.999998.

## Measured (wini, 2026-11-24)

OpenVINO lists `CPU GPU NPU`. All runs at 8 CPU threads. These runs were measured under
Windows power throttling, which `ov_probe` and `ov_prefill` did not opt out of then (they do
now, as davros does): Windows ran them throttled when started over ssh. While the first probe
ran an MSVC build shared the host. The re-review of 2026-11-27 timed the same CPU matmul
through a launcher that opts the process out (`ecooff.exe`, three rounds against three
throttled ones, wini under the benchmark lock, load 51-53% with Defender scanning): 39.7, 48.4
and 52.3 ms opted out against 86.8, 90.6 and 99.2 ms throttled, so the quiet-host row's 92.8 ms
was a throttled number. Its NPU figure was not remeasured.

| What | NPU | davros CPU | Other |
|---|---|---|---|
| Q4_0 matmul 256 x 2048 -> 8192 (`ov_probe`), quiet host | 3.27 ms median (2628 GOP/s), rel L2 2.6e-4 | 37.3-38.0 ms (226-230 GOP/s) with the opt-out, 3 rounds, 2026-11-28; 84.6-92.1 ms (the build without it, same session) | |
| Same, during a build | 7.27 ms | 254 ms | Arc via OpenVINO 19.2 ms, OpenVINO CPU 23.9 ms |
| SmolLM2-135M Q8_0, 1 layer, 256-row graph (`ov_prefill`) | compile 16 s; 17.2 ms per chunk; worst row cosine 1.000000 | | |
| SmolLM2-135M Q8_0, 30 layers, 256-row graph | compile 673 s (first time; the blob cache serves later runs); 275 ms per chunk (930 rows/s); last-row argmax ' Paris' as the CPU, logits cosine 0.999995 | 5-row prompt 136 ms | OpenVINO CPU 85 ms per chunk |

The go/no-go below passes on the matmul by about 11-15x against the opted-out CPU (NPU
2.49-3.29 ms against CPU 37.3-38.0 ms, three rounds,
[raw](../reports/npu-openvino-wini-2026-11-25/rerun-2026-11-27/ov-probe-optout-2026-11-28.txt); 28x
against the throttled one). The whole-model graph is slower per row than the projections
alone suggest (930 rows/s against 78 000 for one matmul's rows): 4394 nodes,
the f32 activations between ops and the attention's [heads][C][C] scores are the suspects, not
measured yet. A 256-row SmolLM2-135M chunk on davros's CPU path has not been timed on the same
build; that comparison decides whether the module is worth building for small models.

## Order of work and the go/no-go

1. Done: `tools/ov_probe.c` compiles one Q4_0 matmul `[256, 2048] x [2048, 8192]`
   (SmolLM2-1.7B's FFN gate) for the NPU from in-memory IR and times it against davros's CPU
   Q4_0 matmul on 256 rows, 8 threads. The bar was 2x; it is about 11-15x (NPU 2.49-3.29 ms
   against CPU 37.3-38.0 ms with the opt-out, 2026-11-28; 28x against the throttled 92.8 ms).
2. Done: one layer of SmolLM2-135M Q8_0 against the CPU forward of the same layer.
3. Done: the whole model's first chunk on the NPU, last-token logits against the CPU.
4. Done (2026-11-25): the profile (RoPE on the DSP, fixed); the chunk is 9x faster.
5. Done (2026-11-25): the KV graph, the module behind `--device openvino` with prefill-only
   placement. Not done: decode on the NPU (a 1-row graph), splitting one step's prompt rows
   between the NPU and the CPU, the planner choosing the NPU from measured step times, K-quant
   models as Q4_0, Qwen3 with a head width other than dim / heads (Qwen3-0.6B), the Linux NPU
   (the Linux runtime is verified against the CPU plugin only: no Linux host here has an Intel
   NPU). Done (2026-12-10, row 5-49): Qwen2's biases, Qwen3's QK-norm and YaRN in the graph;
   `ov_prefill` matches the CPU exactly on the CPU plugin at f32 with
   `DYNAMIC_QUANTIZATION_GROUP_SIZE=0` (the plugin's default quantizes activations: Qwen3-1.7B
   0.97), and `DAVROS_OV_LAYERS=n` cuts both sides to n layers to find a diverging one.

## Risks

- The NPU compiler's op set and compression patterns change with the driver. Record the driver
  version (`NPU_DRIVER_VERSION` property) with each measurement, and key the blob cache by it.
- First compiles are slow. The server must compile in the background and serve from the CPU
  until the graph is ready, not hold `/health` for it.
- 230 MB of runtime makes the module a separate download, as CUDA is.
- K-quant models lose bit-identity on the NPU part (requantized to Q4_0).
