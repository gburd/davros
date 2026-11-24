# The Intel NPU through OpenVINO: a `davros-openvino` backend module

Status: design, 2026-11-24 (ROADMAP 5.7). Nothing here runs yet. The host is wini
(Windows 11, Core Ultra 7 258V "Lunar Lake", Arc 140V 16 GB, Intel AI Boost NPU, 31.5 GB).
wini's NPU driver is installed (Device Manager lists "Intel(R) AI Boost", status OK; the driver
store holds `npu_level_zero_umd`, `npu_d3d12_umd` and the driver compiler), and
`ze_loader.dll` sits in System32. OpenVINO is not installed: no `C:\Program Files\*OpenVINO*`,
no `openvino*.dll` on the path.

## Install for the owner (wini)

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

## The module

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

Version 1 keeps attention on the CPU. One graph per layer range holds only the dense work that
does not depend on the KV cache: for each layer, `attn_norm -> QKV projections` and, after the
CPU's attention, `O projection -> residual -> ffn_norm -> gate/up -> SiLU*mul -> down ->
residual`. That needs two graphs per layer and a CPU hand-off between them, which costs a
round trip per layer per chunk.

Version 2 puts attention in the graph with the KV as explicit inputs: `K_past`, `V_past` of
static shape `[n_kv_heads][P][head_dim]` for a fixed past capacity P, a mask input for the
valid positions, and K and V of the chunk as outputs. The host writes the chunk's K and V into
the KV of the device that decodes those layers. A prefill chunk then runs a whole layer range in
one graph call. P must be fixed at compile time; one graph per power-of-two P (512 .. max_seq)
bounds the number of compiles.

The first deliverable is version 1 for one layer, then the whole model for prefill.

### Completion

`begin`'s contract asks for a pollable fd or -1 when the step already finished. OpenVINO
completes through `ov_infer_request_set_callback`, on an OpenVINO thread. On Linux the callback
writes an `eventfd` that `begin` returns as the fence. On Windows there is no pollable fd: the
device thread waits in `end` (`ov_infer_request_wait`), as the Vulkan module does on Windows
today. Neither needs a libxtc change. A libxtc `xtc_future` that a foreign thread can complete
would let the device fiber park instead of the device thread blocking; that is the gap to report
to libxtc if the blocking wait shows up in step gaps.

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

## Order of work and the go/no-go

1. Probe: `tools/ov_probe.c` lists the OpenVINO devices and compiles one Q4_0 matmul
   `[256, 2048] x [2048, 8192]` (SmolLM2-1.7B's FFN gate) for NPU from in-memory IR, then times
   it against davros's CPU Q4_0 matmul on 256 rows, 8 threads. **Stop if the NPU is not at
   least 2x the CPU at 256 rows:** it then cannot pay for the hand-off.
2. One layer of SmolLM2-135M (projections and MLP, version 1) against the CPU forward of the
   same layer: cosine similarity of the hidden states above 0.999 (Q4_0 weights on both sides).
3. The whole model's prefill on the NPU (version 1, all layers), last-token logits against the
   CPU: the same argmax at temperature 0 on the golden prompt, and prefill tok/s for a 256-token
   chunk against the CPU.
4. The module behind `--device openvino` for prefill only, then the placement path above.

## Risks

- The NPU compiler's op set and compression patterns change with the driver. Record the driver
  version (`NPU_DRIVER_VERSION` property) with each measurement, and key the blob cache by it.
- First compiles are slow. The server must compile in the background and serve from the CPU
  until the graph is ready, not hold `/health` for it.
- 230 MB of runtime makes the module a separate download, as CUDA is.
- K-quant models lose bit-identity on the NPU part (requantized to Q4_0).
