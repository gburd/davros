"""Fit the fit mode's proxy priors (src/quant/fit_priors.inc) from LookAtMyQuant's
published measurements (MIT, Copyright (c) 2026 Shin Megami Boson; see NOTICE).

The proxy (src/quant/fit_proxy.c) computes, per tensor and type, the importance-
weighted relative squared error "rel" of davros's own quantizer.  A prior turns
rel into a KL estimate.  LookAtMyQuant measured the KL each SmolLM2-360M matrix
adds at each of its codes (results/batch/ccSensL*.json); this script pairs each
davros type with the LookAtMyQuant code of the same nominal bits (Q2_K/tr2,
Q3_K/tr3, Q4_K Q4_0/lm4, Q5_K Q5_0/lm5, Q6_K/lm6) and fits

  role[r]   the median of KL / rel over the pairs of role r;
  depth[b]  the median of KL / (rel * role) over the pairs in eighth b of the stack.

rel comes from tools/fit_proxy_dump run on SmolLM2-360M with priors of 1 (the
dump prints rel and loss; only rel is used), committed as
tools/fit_priors_smollm2_360m.txt.  --holdout fits on even layers and prints
Spearman's rho on the odd ones.

The embedding's factor: the median, over the options both were measured at, of
the whole table's KL (the sum over its frequency buckets, ccSensEmbKv.json) over
the linears' median rel at the same nominal bits.

The trellis factor per k: the median, over the matrices, of LookAtMyQuant's KL
at tr<k> over davros's proxy loss at TR<k> with the role and depth priors
(tools/fit_priors_smollm2_360m_trellis.txt, fit_proxy_dump with --fit-codes all
and the trellis factors at 1).  These are the same codes, so the pairing is
direct; the factor only scales the unweighted trellis error to the weighted
K-quant one.

Usage: python3 tools/fit_priors.py <lookatmyquant>/results/batch tools/fit_priors_smollm2_360m.txt \
           [--holdout] [--trellis tools/fit_priors_smollm2_360m_trellis.txt] > src/quant/fit_priors.inc
"""
import glob
import json
import statistics
import sys

ROLES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
         "mlp.down_proj": "ffn_down"}
PAIRS = [("Q2_K", "tr2"), ("Q3_K", "tr3"), ("Q4_K", "lm4"), ("Q5_K", "lm5"), ("Q6_K", "lm6"),
         ("Q4_0", "lm4"), ("Q5_0", "lm5")]
BINS = 8


def spearman(a, b):
    def ranks(v):
        r = [0.0] * len(v)
        for k, i in enumerate(sorted(range(len(v)), key=lambda i: v[i])):
            r[i] = float(k)
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def load(batch, dump):
    rel = {}
    for line in open(dump):
        name, t, r, _, _ = line.split()
        rel[(name, t)] = float(r)
    kl = {}
    for f in sorted(glob.glob(batch + "/ccSensL*.json")):
        for r in json.load(open(f))["records"]:
            layer, role = r["item"].split(".", 1)
            kl[(f"blk.{layer}.{ROLES[role]}.weight", r["option"])] = (r["dkl"], int(layer), ROLES[role])
    rows = []
    for t, code in PAIRS:
        for (name, o), (d, layer, role) in kl.items():
            if o == code and rel.get((name, t), 0) > 0 and d > 0:
                rows.append({"t": t, "kl": d, "layer": layer, "role": role, "rel": rel[(name, t)]})
    return rows, rel


def fit(rows, n_layers):
    role = {r: statistics.median(x["kl"] / x["rel"] for x in rows if x["role"] == r)
            for r in ROLES.values()}
    depth = [statistics.median(x["kl"] / x["rel"] / role[x["role"]] for x in rows
                               if min(BINS - 1, x["layer"] * BINS // n_layers) == b) for b in range(BINS)]
    return role, depth


def predict(x, role, depth, n_layers):
    return x["rel"] * role[x["role"]] * depth[min(BINS - 1, x["layer"] * BINS // n_layers)]


def main():
    batch, dump = sys.argv[1], sys.argv[2]
    rows, rel = load(batch, dump)
    n_layers = 1 + max(x["layer"] for x in rows)
    if "--holdout" in sys.argv:
        tr = [x for x in rows if x["layer"] % 2 == 0]
        te = [x for x in rows if x["layer"] % 2 == 1]
        role, depth = fit(tr, n_layers)
        p = [predict(x, role, depth, n_layers) for x in te]
        print(f"held-out (odd layers, {len(te)} pairs): rho {spearman(p, [x['kl'] for x in te]):.3f}")
        for t, _ in PAIRS:
            s = [(a, x["kl"]) for a, x in zip(p, te) if x["t"] == t]
            print(f"  {t}: {len(s)} matrices, rho {spearman([a for a, _ in s], [b for _, b in s]):.3f}")
        return
    role, depth = fit(rows, n_layers)
    kl_tr = {}
    emb = {}
    for r in json.load(open(batch + "/ccSensEmbKv.json"))["records"]:
        if r["kind"] == "embed":
            emb[r["option"]] = emb.get(r["option"], 0.0) + r["dkl"]
    med = {c: statistics.median(x["rel"] for x in rows if x["t"] == t) for t, c in PAIRS}
    embed = statistics.median(emb[c] / med[c] for c in med if emb.get(c, 0) > 0)
    print("/* Generated by tools/fit_priors.py from LookAtMyQuant's SmolLM2-360M measurements and")
    print(f" * davros's proxy on the same model ({len(rows)} pairs, {n_layers} layers); do not edit.")
    print(" * KL per unit of the proxy's relative squared error. */")
    print("static const struct { const char *role; double k; } k_role_prior[] = {")
    for k in ROLES.values():
        print(f'    {{ "{k}", {role[k]:.6g} }},')
    print("};")
    print(f"static const double k_role_prior_other = {statistics.median(role.values()):.6g};")
    print(f"static const double k_depth_prior[{BINS}] = {{ " + ", ".join(f"{x:.6g}" for x in depth) + " };")
    print(f"static const double k_embed_prior = {embed:.6g};")
    tr = [1.0] * 5
    if "--trellis" in sys.argv:
        loss = {}
        for line in open(sys.argv[sys.argv.index("--trellis") + 1]):
            name, t, _, lo, _ = line.split()
            loss[(name, t)] = float(lo)
        for f in sorted(glob.glob(batch + "/ccSensL*.json")):
            for r in json.load(open(f))["records"]:
                layer, role = r["item"].split(".", 1)
                r["gguf"] = f"blk.{layer}.{ROLES[role]}.weight"
                kl_tr.setdefault(r["option"], []).append(r)
        for k in (2, 3, 4):
            v = [r["dkl"] / loss[(r["gguf"], f"TR{k}")] for r in kl_tr.get(f"tr{k}", [])
                 if r["dkl"] > 0 and loss.get((r["gguf"], f"TR{k}"), 0) > 0]
            tr[k] = statistics.median(v)
    print("static const double k_trellis_prior[5] = { " + ", ".join(f"{x:.6g}" for x in tr) + " };")


EXPERT_ROLES = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]


def moe_main(meas, dump, model):
    """--moe <davros --fit-measure file> <fit_proxy_dump of the same model, priors 1>:
    the routed experts' prior per role and depth eighth, KL / rel, the median over the
    measurement's K-quant options.  The gate item's KL holds the gate and up tensors
    together (they share a type); the dump gives each its own rel, so the pair's rel is
    the sum, and the gate and up roles both take the pair's factor.  The factors are put on
    the dense prior's scale: each is divided by the model's own measured KL over the dense
    prior's estimate (the dump's loss), the median over its measured non-expert tensors, so
    the experts move against this model's attention as the measurement says, not by how far
    this model's KL sits from SmolLM2-360M's.  Prints the k_moe_prior lines of
    fit_priors.inc."""
    rel, est = {}, {}
    for line in open(dump):
        name, t, r, loss, _ = line.split()
        rel[(name, t)] = float(r)
        est[(name, t)] = float(loss)
    recs = json.load(open(meas))["records"]
    dense = [r["dkl"] / est[(r["item"], r["option"])] for r in recs
             if r["dkl"] > 0 and r["option"] not in ("F16", "F32") and "_exps." not in r["item"]
             and est.get((r["item"], r["option"]), 0) > 0]
    if not dense:
        sys.exit("--moe: the measurement has no non-expert tensor to set the scale")
    scale = statistics.median(dense)
    n_layers = 1 + max(int(r["item"].split(".")[1]) for r in recs)
    by = {(b, w): [] for b in range(BINS) for w in ("gate", "down")}
    for r in recs:
        name, t, d = r["item"], r["option"], r["dkl"]
        if d <= 0 or t in ("F16", "F32") or "_exps." not in name:
            continue
        layer = int(name.split(".")[1])
        b = min(BINS - 1, layer * BINS // n_layers)
        if name.endswith(".ffn_gate_exps.weight"):
            up = name.replace("ffn_gate_exps", "ffn_up_exps")
            x = rel.get((name, t), 0) + rel.get((up, t), 0)
            w = "gate"
        elif name.endswith(".ffn_down_exps.weight"):
            x, w = rel.get((name, t), 0), "down"
        else:
            continue
        if x > 0:
            by[(b, w)].append(d / x)
    def med(b, w):
        v = by[(b, w)]
        return statistics.median(v) / scale if v else 0.0
    n = sum(len(v) for v in by.values())
    print("/* Routed experts (blk.N.ffn_{gate,up,down}_exps): fitted by tools/fit_priors.py --moe")
    print(" * from davros's routing-fixed --fit-measure of")
    print(f" * {model}")
    print(f" * and its proxy ({n} pairs, {n_layers} layers); the gate and up experts share one factor")
    print(" * (measured as a pair).  KL per unit of rel, per depth eighth, over the model's")
    print(f" * measured / dense-estimated KL on its other tensors ({scale:.4g}, {len(dense)} pairs).")
    print(" * 0 = no pair in that eighth (the dense prior). */")
    print(f"static const double k_moe_prior[3][{BINS}] = {{")
    for w in ("gate", "gate", "down"):
        print("    { " + ", ".join(f"{med(b, w):.6g}" for b in range(BINS)) + " },")
    print("};")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--moe":
        moe_main(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "the model")
    else:
        main()
