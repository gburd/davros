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
routed rows in the per-expert imatrix. The expert tensors take the prior of the projection they
hold (`ffn_down_exps` that of `ffn_down`), and an untied token embedding may go down to Q2_K,
as in llama.cpp's Q2_K and Q3_K_M mixes.

The tables below are scored after two fixes from the branch's review. Before them, the proxy
gave every expert tensor attn_k's prior (`fit_proxy_prior()` did not recognise the `_exps` and
`_shexp` names), which rated the experts' loss 1.9 to 3.3 times too low against attention, and
`--fit` kept an untied embedding at Q4_K or more (the generic loader did not read a Q2_K or Q3_K
embedding). The "before" columns are the numbers this branch first reported.

**TinyMixtral-4x248M** (Isotonic/TinyMixtral-4x248M-MoE, Apache-2.0; 4 experts, top-2, 12 layers,
F32). It is a merge of four small models, with PPL 1164 on wikitext: KL is the measure here.
40 chunks; bold marks the best of the current columns:

| size | stock mix | --fit (proxy), before | --fit (proxy) | --fit (measured) |
|---|---|---|---|---|
| Q4_K_M 430.1 MB | 0.02369 | 0.01654 | 0.01526 | **0.01331** |
| Q3_K_M 343.9 MB | 0.04792 | 0.03548 | **0.03558** | 0.03822 |
| Q2_K 269.6 MB | 0.16248 | 0.12100 | 0.13757 | **0.10450** |

Every fit beats the stock mix at every size. The prior fix lowers the proxy's KL at Q4_K_M (8%),
leaves Q3_K_M within noise, and raises it at Q2_K by 14% (still 15% below stock). At Q2_K the
fixed prior moves bytes from attention to the experts: the q, k and v tensors go from Q3_K 4,
Q4_K 14, Q5_K 18 to Q2_K 1, Q3_K 12, Q4_K 21, Q5_K 2, attn_output from Q4_K in 11 layers to
Q3_K in 11, and two more expert tensors get Q3_K (32 of 36 stay Q2_K, against 34). This model's
measurement suggests that is the wrong trade here: from Q2_K to Q3_K the measured KL gain of one
attn_output (5.0e-3, 1M weights) or attn_v (4.6e-3, 0.26M) is as large as that of a layer's
gate and up experts together (4.6e-3, 33.6M), at 1/32 and 1/128 of the bytes. The proxy's
priors come from a dense model and cannot see that. The embedding is Q5_K in both plans:
lowering its floor changed nothing for this model. The measured plans use the
measurement for every projection, so the prior hardly moves them (Q4_K_M is the same file).

The measured plan loses to the proxy's at Q3_K_M. This model's single-tensor KLs carry a floor
that a dense model's do not: quantizing one tensor flips some routing decisions downstream, and
the flips cost KL whatever the tensor's type. The measured Q8_0 KL of a tensor in layers 0-3 is
2e-4 to 2e-3 (SmolLM2-360M: about 1e-6), falling to 1e-7 by layer 11, and 26 of the 72 items are
not monotone in bits (SmolLM2-360M: 2 of 224). F16 scores 0 by definition, so the knapsack buys
F16 in the early layers: the measured Q3_K_M plan has 8 F16 attention tensors. A measurement
with routing fixed to the reference's picks (LookAtMyQuant's `--fix-routing`) would remove the
floor; not done.

**Qwen3-MOE-4x0.6B** (DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder, Apache-2.0, 3.1 GB BF16; 28
layers, 4 experts, top-2, an untied 151,936-token head). 20 chunks, base PPL 22.10:

| size | stock mix | --fit (proxy), before | --fit (proxy) |
|---|---|---|---|
| Q4_K_M 964.7 MB | 0.06131 (22.68) | 0.06490 (22.83) | **0.05414** (22.79) |
| Q3_K_M 791.3 MB | 0.23507 (26.53) | 0.25418 (27.15) | **0.23181** (25.85) |
| Q2_K 634.7 MB | 0.77599 (41.31) | 0.97109 (47.74) | **0.71754** (38.96) |

The fit now beats the stock mix at every size, by 12%, 1.4% and 7.5%. Before, it lost at every
size. At Q4_K_M and Q3_K_M the cause was the experts' prior: the embedding is Q4_K in llama.cpp's
Q4_K_M mix too. With the prior fixed, the Q4_K_M plan gives the 84 expert tensors Q4_K 75 and
Q5_K 9 (before: Q3_K 9, Q4_K 75) and the attention tensors Q4_K 33, Q5_K 65, Q6_K 14 (before:
Q4_K 8, Q5_K 75, Q6_K 29). At Q2_K the budget was held by the embedding floor: `--fit` kept the
untied embedding at Q4_K (87.5 MB for this vocabulary) where llama.cpp's Q2_K mix has Q2_K
(51.0 MB). With the floor gone the plan puts it at Q3_K, and the rest of the budget goes to the
experts and attention. A `--fit-measure` of this model did not finish: 168 items at about 150 s
each while the t4 ran a full matrix, about 7 hours, and it was stopped.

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
(`--fit-calib`), `tools/rank.py` (the Spearman table). The re-scored MoE tables after the review
fixes: `fix/rescore.sh` and `fix/drive*.sh` there, each fit from a binary frozen at its commit
(9dd09326 for the proxy columns, cdf52635 for the measured one; e1229ad0 and 279e00c2 to
separate the two fixes at TinyMixtral Q2_K), logs in `fix/q3/` and `fix/tm/` on arnold.
