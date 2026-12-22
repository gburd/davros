#!/usr/bin/env python3
"""tools/mktiny_mla.py: write a small DeepSeek-V3-layout GGUF for the GPU MLA tests.

  mktiny_mla.py OUT [--gguf-py DIR] [--seed N]

The model is random but deterministic for a given seed: architecture
deepseek2 in the absorbed (split) MLA layout with a kv_lora_rank of 512, a
qk_rope_head_dim of 64 and a query LoRA; 4 heads of width 256; 3 layers, the
first dense, the others 64 experts top 4 in 8 groups of which 4 are kept,
sigmoid gating with a selection bias, and one shared expert; YaRN RoPE. Its
k_b and v_b head stacks alternate between Q8_0 and F16 by layer, so both
stack types run in every kernel that reads them; the other projections are
Q8_0. The tokenizer is a byte-level BPE trained on a built-in text until
every word of it is one token (682 tokens with <s> and </s>); unused tokens
pad the vocabulary to 8192, since the tests feed fixed ids up to about 5000.

test_cu_model and test_vk_model run their model checks on it when
DAVROS_TEST_MLA_MODEL names it. It needs numpy and llama.cpp's gguf-py
(--gguf-py DIR, or GGUF_PY in the environment, or an installed gguf).
"""
import argparse
import os
import re
import sys

TEXT = """
The capital of France is Paris, and the capital of Italy is Rome. Water boils at one hundred
degrees Celsius at sea level. She opened the window and listened to the rain on the roof. To
bake bread, mix flour, water, salt and yeast, then let it rise. The first computers filled
whole rooms and used vacuum tubes. In the morning the market fills with farmers selling fruit.
The river runs through the old town, past the church and the bridge, down to the sea. A
small dog sleeps by the fire while the children read their books. Mountains rise above the
valley where sheep and cows eat the green grass. Every spring the birds return from the south
and build new nests in the trees. The train leaves the station at seven and arrives in the city
before nine. He wrote a letter to his mother and sent it with the morning post. Light travels
faster than sound, which is why we see lightning before we hear thunder. The library keeps
thousands of books, maps, and letters from the history of the region. Numbers such as 17, 23,
100 and 2024 appear in many questions about time, money and distance. What is the capital of
Germany? Berlin is the capital of Germany, and Madrid is the capital of Spain.
"""

D, H, L, LORA, ROPE, NOPE, VD, QL = 256, 4, 3, 512, 64, 64, 64, 128
FF, NE, K, EH, NG, NGU = 512, 64, 4, 128, 8, 4
MERGES = 1024 - 256 - 2   # more than the text has: training stops when every word is one token
VOCAB = 8192
SPECIALS = ["<s>", "</s>"]


def import_gguf(path):
    """Import numpy and gguf-py, or exit with what to install or pass."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        sys.exit("mktiny_mla.py: needs numpy (pip install numpy, or apt install python3-numpy)")
    if path:
        sys.path.insert(0, path)
    try:
        import gguf
    except ImportError:
        sys.exit("mktiny_mla.py: needs llama.cpp's gguf-py: pass --gguf-py <llama.cpp>/gguf-py "
                 "or set GGUF_PY")
    return gguf


def byte_chars():
    """GPT-2's byte-to-character map, as byte-level BPE vocabularies spell bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def train_bpe(text, n_merges):
    """Byte-level BPE merges learned from text, most frequent pair first, ties by the pair.

    The words are split as GPT-2's pre-tokenizer splits ASCII text (a word takes the space
    before it), so the merges apply to what the "gpt-2" pre-tokenizer gives at run time.
    """
    bc = byte_chars()
    counts = {}
    for w in re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", text):
        key = tuple(bc[b] for b in w.encode("utf-8"))
        counts[key] = counts.get(key, 0) + 1
    merges = []
    while len(merges) < n_merges:
        pairs = {}
        for word, c in counts.items():
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        merged = {}
        for word, c in counts.items():
            out, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                    out.append(word[i] + word[i + 1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            merged[tuple(out)] = merged.get(tuple(out), 0) + c
        counts = merged
    return [bc[b] for b in range(256)], merges


def write_tokenizer(w, gguf):
    """The BPE vocabulary: the 256 byte tokens, each new merge's token, <s> and </s>, then
    unused tokens up to VOCAB."""
    base, merges = train_bpe(TEXT, MERGES)
    tokens = base[:]
    seen = set(tokens)
    for a, b in merges:   # two merges can spell one token: list it once
        if a + b not in seen:
            seen.add(a + b)
            tokens.append(a + b)
    types = [gguf.TokenType.NORMAL] * len(tokens) + [gguf.TokenType.CONTROL] * len(SPECIALS)
    bos = len(tokens)
    tokens += SPECIALS
    pad = VOCAB - len(tokens)
    tokens += [f"<unused{i}>" for i in range(pad)]
    types += [gguf.TokenType.UNUSED] * pad
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges([a + " " + b for a, b in merges])
    w.add_bos_token_id(bos)
    w.add_eos_token_id(bos + 1)
    w.add_add_bos_token(True)
    return len(tokens)


def write_metadata(w, arch, vocab):
    """deepseek2's hyperparameters in the absorbed layout (key_length_mla present)."""
    u32 = [("block_count", L), ("context_length", 163840), ("embedding_length", D),
           ("feed_forward_length", FF), ("attention.head_count", H),
           ("attention.head_count_kv", 1), ("rope.scaling.original_context_length", 4096),
           ("expert_count", NE), ("expert_used_count", K), ("expert_group_count", NG),
           ("expert_group_used_count", NGU), ("expert_gating_func", 2),
           ("attention.key_length", LORA + ROPE), ("attention.value_length", LORA),
           ("leading_dense_block_count", 1), ("vocab_size", vocab),
           ("attention.q_lora_rank", QL), ("attention.kv_lora_rank", LORA),
           ("attention.key_length_mla", NOPE + ROPE), ("attention.value_length_mla", VD),
           ("expert_feed_forward_length", EH), ("expert_shared_count", 1),
           ("rope.dimension_count", ROPE)]
    f32 = [("rope.scaling.factor", 40.0), ("rope.scaling.yarn_beta_fast", 32.0),
           ("rope.scaling.yarn_beta_slow", 1.0), ("rope.scaling.yarn_log_multiplier", 0.1),
           ("rope.freq_base", 10000.0), ("attention.layer_norm_rms_epsilon", 1e-6),
           ("expert_weights_scale", 2.5)]
    for k, v in u32:
        w.add_uint32(f"{arch}.{k}", v)
    for k, v in f32:
        w.add_float32(f"{arch}.{k}", v)
    w.add_string(f"{arch}.rope.scaling.type", "yarn")
    w.add_bool(f"{arch}.expert_weights_norm", True)


class Tensors:
    """Writes the model's tensors from one seeded generator, in a fixed order."""

    def __init__(self, w, gguf, seed):
        import numpy as np
        self.np, self.w, self.gguf = np, w, gguf
        self.rng = np.random.default_rng(seed)

    def put(self, name, a, kind):
        """a as kind: "q8_0" (rows of a multiple of 32), "f16" or "f32"."""
        q8 = self.gguf.GGMLQuantizationType.Q8_0
        a = a.astype(self.np.float32)
        if kind == "q8_0":
            self.w.add_tensor(name, self.gguf.quants.quantize(a, q8), raw_dtype=q8)
        elif kind == "f16":
            self.w.add_tensor(name, a.astype(self.np.float16))
        else:
            self.w.add_tensor(name, a)

    def mat(self, name, n_out, n_in, kind="q8_0"):
        """A [n_out][n_in] matrix (GGUF dims [n_in, n_out]), N(0, 1 / n_in)."""
        self.put(name, self.rng.standard_normal((n_out, n_in)) / self.np.sqrt(n_in), kind)

    def norm(self, name, n):
        self.put(name, 1.0 + 0.1 * self.rng.standard_normal(n), "f32")


def write_attention(t, p, layer):
    """Layer layer's MLA attention: the query LoRA, the KV compression and the head stacks."""
    np = t.np
    t.norm(p + "attn_kv_a_norm.weight", LORA)
    t.mat(p + "attn_q_a.weight", QL, D)
    t.norm(p + "attn_q_a_norm.weight", QL)
    t.mat(p + "attn_q_b.weight", H * (NOPE + ROPE), QL)
    t.mat(p + "attn_kv_a_mqa.weight", LORA + ROPE, D)
    # Per-head stacks, GGUF dims [inner, rows, heads]: k_b [nope, lora, H], v_b [lora, v, H].
    kb = t.rng.standard_normal((H, LORA, NOPE)) / np.sqrt(NOPE)
    vb = t.rng.standard_normal((H, VD, LORA)) / np.sqrt(LORA)
    t.put(p + "attn_k_b.weight", kb, "q8_0" if layer % 2 == 0 else "f16")
    t.put(p + "attn_v_b.weight", vb, "f16" if layer % 2 == 0 else "q8_0")
    t.mat(p + "attn_output.weight", D, H * VD)


def write_experts(t, p):
    """A MoE layer's router, selection bias, routed experts and shared expert.

    The router's logits spread far apart, and the experts lie 10% from a common base: near
    enough that a pick 8-bit rounding flips at a near tie moves the output little, far enough
    that a wrong pick (a dropped selection bias or group limit) moves it past the tests' bound.
    """
    np, rng = t.np, t.rng
    t.put(p + "ffn_gate_inp.weight", 3.0 * rng.standard_normal((NE, D)) / np.sqrt(D), "f32")
    t.put(p + "exp_probs_b.bias", 0.3 * rng.standard_normal(NE), "f32")
    bases = ((EH, D), (EH, D), (D, EH))
    for nm, (n_out, n_in) in zip(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"), bases):
        b0 = rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
        e = np.stack([b0 + 0.1 * rng.standard_normal(b0.shape) / np.sqrt(n_in)
                      for _ in range(NE)])
        t.put(p + nm + ".weight", e, "q8_0")
    t.mat(p + "ffn_gate_shexp.weight", EH, D)
    t.mat(p + "ffn_up_shexp.weight", EH, D)
    t.mat(p + "ffn_down_shexp.weight", D, EH)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--gguf-py", default=os.environ.get("GGUF_PY"),
                    help="llama.cpp's gguf-py directory (default: $GGUF_PY)")
    ap.add_argument("--seed", type=int, default=1222)
    a = ap.parse_args()
    gguf = import_gguf(a.gguf_py)
    arch = "deepseek2"
    w = gguf.GGUFWriter(a.out, arch)
    vocab = write_tokenizer(w, gguf)
    write_metadata(w, arch, vocab)
    t = Tensors(w, gguf, a.seed)
    t.put("token_embd.weight", 0.5 * t.rng.standard_normal((vocab, D)), "f32")
    t.norm("output_norm.weight", D)
    t.mat("output.weight", vocab, D)
    for layer in range(L):
        p = f"blk.{layer}."
        t.norm(p + "attn_norm.weight", D)
        t.norm(p + "ffn_norm.weight", D)
        write_attention(t, p, layer)
        if layer == 0:
            t.mat(p + "ffn_gate.weight", FF, D)
            t.mat(p + "ffn_up.weight", FF, D)
            t.mat(p + "ffn_down.weight", D, FF)
        else:
            write_experts(t, p)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: deepseek2 MLA, vocab {vocab}, seed {a.seed}")


if __name__ == "__main__":
    main()
