#!/usr/bin/env python3
"""tools/mktiny_lfm2.py: write a small LFM2-layout GGUF for the GPU short-conv tests.

  mktiny_lfm2.py OUT [--gguf-py DIR] [--seed N]

The model is random but deterministic for a given seed: architecture lfm2,
width 256, 4 heads of 64 over 2 KV heads, an FFN of 512 and 6 layers, of
which layers 2 and 4 are attention (per-head Q and K norms, NEOX RoPE) and the
others gated short convolutions of 3 taps. The short convolutions' in_proj
alternates between Q8_0 and F16 by layer, so both types run in the kernels
that read it; the other projections and the tied embedding are Q8_0, as in
LiquidAI's Q8_0 files. The tokenizer is tools/mktiny_mla.py's.

test_cu_model and test_vk_model run their model checks on it when
DAVROS_TEST_LFM2_MODEL names it. It needs numpy and llama.cpp's gguf-py
(--gguf-py DIR, or GGUF_PY in the environment, or an installed gguf).
"""
import argparse
import os

from mktiny_mla import Tensors, import_gguf, write_tokenizer

D, H, KV, HD, FF, L, K = 256, 4, 2, 64, 512, 6, 3
ATTN = (2, 4)


def write_metadata(w, arch, vocab):
    """lfm2's hyperparameters; head_count_kv is per layer (0: a short convolution)."""
    u32 = [("block_count", L), ("context_length", 128000), ("embedding_length", D),
           ("feed_forward_length", FF), ("attention.head_count", H),
           ("shortconv.l_cache", K), ("vocab_size", vocab)]
    for k, v in u32:
        w.add_uint32(f"{arch}.{k}", v)
    w.add_array(f"{arch}.attention.head_count_kv", [KV if i in ATTN else 0 for i in range(L)])
    w.add_float32(f"{arch}.rope.freq_base", 1000000.0)
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)


def write_layer(t, p, layer):
    """Layer layer's mixer (attention or the short convolution), then its dense FFN."""
    t.norm(p + "attn_norm.weight", D)
    if layer in ATTN:
        t.mat(p + "attn_q.weight", H * HD, D)
        t.mat(p + "attn_k.weight", KV * HD, D)
        t.mat(p + "attn_v.weight", KV * HD, D)
        t.mat(p + "attn_output.weight", D, H * HD)
        t.norm(p + "attn_q_norm.weight", HD)
        t.norm(p + "attn_k_norm.weight", HD)
    else:
        # in_proj's rows are [b | c | x]; the taps [D][K] (GGUF dims [K, D]) weigh the
        # history about as much as the row's own value, so a lost history shows.
        t.mat(p + "shortconv.in_proj.weight", 3 * D, D, "q8_0" if layer % 2 == 0 else "f16")
        t.mat(p + "shortconv.out_proj.weight", D, D)
        t.put(p + "shortconv.conv.weight", t.rng.standard_normal((D, K)) / t.np.sqrt(K), "f32")
    t.norm(p + "ffn_norm.weight", D)
    t.mat(p + "ffn_gate.weight", FF, D)
    t.mat(p + "ffn_up.weight", FF, D)
    t.mat(p + "ffn_down.weight", D, FF)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--gguf-py", default=os.environ.get("GGUF_PY"),
                    help="llama.cpp's gguf-py directory (default: $GGUF_PY)")
    ap.add_argument("--seed", type=int, default=1224)
    a = ap.parse_args()
    gguf = import_gguf(a.gguf_py)
    arch = "lfm2"
    w = gguf.GGUFWriter(a.out, arch)
    vocab = write_tokenizer(w, gguf)
    write_metadata(w, arch, vocab)
    t = Tensors(w, gguf, a.seed)
    t.put("token_embd.weight", 0.5 * t.rng.standard_normal((vocab, D)), "q8_0")
    t.norm("token_embd_norm.weight", D)
    for layer in range(L):
        write_layer(t, f"blk.{layer}.", layer)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: lfm2, vocab {vocab}, seed {a.seed}")


if __name__ == "__main__":
    main()
