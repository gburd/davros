# Fit to the host: --fit-measure, and MoE sources in --fit (2026-11-26)

What this measures: davros's own per-tensor sensitivity measurement (`--fit-measure`), how it
ranks tensors against LookAtMyQuant's published measurements and against the proxy, and the KL
of `--fit` plans from it at llama.cpp's stock file sizes; then `--fit` on two mixture-of-experts
sources against llama.cpp's stock mixes; then block LDLQ for the fit's trellis tensors
(`--fit-calib`). The method, the scoring and the stock files are those of
[fit-2026-11-23.md](fit-2026-11-23.md) unless a section says otherwise.

## Setup

- Branch wip/w5-fit (FIT_QUANT_VERSION 7), clang -O3 -march=native.
- Measurements: the t4 (AWS g4dn.12xlarge, 24 of 48 vCPU), each run an 18-minute slice under the
  host's benchmark lock that resumes the last (`.partial` file). Fits and scoring: arnold
  (i7-8850H, 10 threads), each piece under its lock; arnold's load from other workers was 3 to 16
  during them. Load affects time, not KL.
- Importance matrices: `davros --imatrix-collect` on the first 400 kB of wikitext-2 train (32
  chunks of 512 tokens; 16 for Qwen3-MoE). The stock files use the same one
  (`llama-quantize --imatrix`, llama.cpp 7d7f028).
- `--fit-measure`: 4 chunks of 512 tokens from the last 200 kB of the same 400 kB (not the
  imatrix's text, not the test split), LookAtMyQuant's protocol: one tensor quantized, the rest at
  the source's precision, mean KL at every position. The KL floor (nothing quantized) was 0.
- Scoring: llama.cpp `llama-perplexity -c 512` on wikitext-2 test, KL to the BF16/F32 GGUF's
  logits. SmolLM2-360M and Qwen3-MoE: 20 chunks; TinyMixtral: 40 chunks.

## --fit-measure ranks tensors like LookAtMyQuant's measurements

SmolLM2-360M (base), every one of its 224 projections at every K-quant and 32-block type
(1,376 records; four 18-minute slices on the t4, the last one 911 s for its 57 tensors). Spearman's rho against LookAtMyQuant's
published KL (`results/batch/ccSensL*.json`, measured on its own codes) for the same matrices,
pairing each davros type with the LookAtMyQuant code of the same nominal bits:

| pairs | davros --fit-measure | the proxy |
|---|---|---|
| all widths together (1152) | 0.909 | 0.923 |
| Q2_K / tr2 (32, ffn_down) | **0.722** | 0.540 |
| Q3_K / tr3 (32) | 0.712 | 0.736 |
| Q4_K / lm4 (32) | **0.764** | 0.632 |
| Q5_K / lm5 (32) | **0.798** | 0.689 |
| Q6_K / lm6 (32) | 0.797 | 0.791 |
| Q4_0 / lm4 (192) | 0.803 | 0.825 |
| Q4_1 / lm4 (192) | **0.830** | 0.788 |
| Q5_0 / lm5 (192) | 0.796 | 0.814 |
| Q5_1 / lm5 (192) | **0.836** | 0.777 |
| Q8_0 / lm8 (224) | 0.644 | **0.835** |

The proxy's priors were fitted on these same LookAtMyQuant files, so its column is in-sample; the
measurement's is not. The measurement ranks the 2560-column ffn_down matrices (the 32-row lines)
better at every width but Q3_K, the place the earlier report found the proxy weakest. It ranks
Q8_0 worse: at Q8_0 the measured KLs are about 1e-6, near what 2,048 positions resolve. With one
chunk instead of four the all-widths rho is 0.899 and Q2_K's 0.547. The proxy and the measurement
agree at rho 0.909 on the same types.

## --fit with the measurement, against the proxy and the stock mixes

SmolLM2-360M, `--fit <stock file's bytes> --fit-target disk`, the measurement through
`--fit-sens` (224 of 225 tensors; the embedding keeps the proxy). Mean KL to BF16, PPL in brackets:

| size | stock mix | --fit (proxy) | --fit (measured) |
|---|---|---|---|
| Q4_K_M 270.6 MB | 0.02233 (14.761) | 0.02037 (14.772) | **0.01539** (14.706) |
| Q3_K_M 234.7 MB | 0.05580 (15.236) | 0.05290 (15.093) | **0.04716** (15.106) |
| Q2_K 218.7 MB | 0.15648 (16.695) | 0.13089 (16.591) | **0.11160** (16.039) |

The measured plan's KL is 24%, 11% and 15% below the proxy's and 31%, 15% and 29% below the
stock mix at the same bytes. (BF16: PPL 14.498 on these 20 chunks.)

## MoE sources

`--fit` now plans a layer's routed experts as one item per projection (the stacked tensor has one
type), its gate and up experts as one choice (davros refuses a layer whose two differ), keeps the
router F32 and a shared expert at least Q6_K, and weighs each expert's error by its share of the
routed rows in the per-expert imatrix.

**TinyMixtral-4x248M** (Isotonic/TinyMixtral-4x248M-MoE, Apache-2.0; 4 experts, top-2, 12 layers,
F32). It is a merge of four small models, with PPL 1164 on wikitext: KL is the measure here.
40 chunks:

| size | stock mix | --fit (proxy) | --fit (measured) |
|---|---|---|---|
| Q4_K_M 430.1 MB | 0.02369 | 0.01654 | **0.01331** |
| Q3_K_M 343.9 MB | 0.04792 | **0.03548** | 0.03792 |
| Q2_K 269.6 MB | 0.16248 | 0.12100 | **0.10442** |

Both fits beat the stock mix at every size (proxy by 30%, 26% and 26%). The measured plan wins at
Q4_K_M and Q2_K and loses to the proxy's at Q3_K_M: it spends bytes on F16 attention matrices in
layers 0-3, which an additive sum of single-tensor KLs rates highly, and takes Q2_K experts in
layers 8-11.

**Qwen3-MOE-4x0.6B** (DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder, Apache-2.0, 3.1 GB BF16; 28
layers, 4 experts, top-2, an untied 151,936-token head). 20 chunks, base PPL 22.10:

| size | stock mix | --fit (proxy) |
|---|---|---|
| Q4_K_M 964.7 MB | **0.06131** (22.68) | 0.06490 (22.83) |
| Q3_K_M 791.3 MB | **0.23507** (26.53) | 0.25418 (27.15) |
| Q2_K 634.7 MB | **0.77599** (41.31) | 0.97109 (47.74) |

Here the proxy's fit loses at every size, by 6%, 8% and 25%. At Q2_K most of the gap is the
token embedding: `--fit` keeps an untied embedding at least Q4_K (94 MB for this vocabulary),
llama.cpp's Q2_K mix puts it at Q2_K (51 MB), and the fit pays for the 43 MB with Q2_K in every
expert and in attn_q and attn_output. The floor follows llama.cpp's Q4_K_M rule, not its Q2_K
one. A `--fit-measure` of this model did not finish: 168 items at about 150 s each while the
t4 ran a full matrix, about 7 hours, and it was stopped (see the final report).

## Block LDLQ for the fit's trellis tensors (--fit-calib)

`--fit --fit-codes all` wrote trellis tensors with the per-row encoder. `--fit-calib <text>`
encodes them by block LDLQ on 32 chunks of 512 tokens of a text, as `--quantize --calib` does.
SmolLM2-360M at the stock Q2_K size, the same plan both ways (TR3 44, TR4 81), `davros
--perplexity` on 20 chunks: **15.078** with `--fit-calib` (wikitext-2 train) against 15.364 per
row; 805 s to write against 184 s. On SmolLM2-135M at 85 MB with only the built-in text (about
two chunks), LDLQ was worse, 25.55 against 25.25, so the flag is opt-in and needs a real text.

## Time

| | SmolLM2-135M (210 tensors) | SmolLM2-360M (224) | TinyMixtral (72 items) |
|---|---|---|---|
| --fit-measure, 1 chunk of 128 | 720 s (arnold, 6 threads, load 14-18) | | |
| --fit-measure, 1 chunk of 512 | | 736 s (t4, 24 threads) | |
| --fit-measure, 4 chunks of 512 | | 4 slices of 18 min (t4) | 1071 s for 64 items, then 74 s for 8 (t4) |

A measurement costs one rerun from the tensor's layer per option, so it grows with the layers,
the options and the chunks; one shared-host slice at a time is how these ran. The t4's load from
other workers' builds and tests varied between slices.

## Reproduce

Scripts in `/scratch/davros/w5-fit/` (werk, copied to arnold and the t4): `measure_t4.sh` and
`slices2.sh` (`--fit-measure` in resumable slices), `m360_fit.sh` (SmolLM2-360M fits and KL),
`moe_step.sh` (MoE imatrix, stock files, fits, scoring in pieces), `ldlq_fit2.sh`
(`--fit-calib`), `tools/rank.py` (the Spearman table).
