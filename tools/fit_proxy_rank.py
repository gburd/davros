"""How well davros's fit proxy ranks tensors against LookAtMyQuant's measured KL.

Reads a tools/fit_proxy_dump output for SmolLM2-360M and LookAtMyQuant's
measurement of the same model (results/batch/ccSensL*.json; MIT, Copyright (c)
2026 Shin Megami Boson; see NOTICE), and prints Spearman's rho between the
proxy and the measured KL over the 224 linear matrices, for each pair of a
davros type and the LookAtMyQuant code of the same nominal bits:
Q4_K, Q4_0, Q4_1/lm4, Q5_K, Q5_0, Q5_1/lm5, Q6_K/lm6, Q8_0/lm8, Q3_K/tr3, Q2_K/tr2
(SmolLM2-360M's 960-column matrices take only the 32-block types) (the codes differ,
so this measures how well the proxy orders tensors, not its absolute value);
both the raw relative error and the loss (with the priors).

Usage: python3 tools/fit_proxy_rank.py <proxy_dump.txt> <lookatmyquant>/results/batch
"""
import glob
import json
import sys

ROLES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
         "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
         "mlp.down_proj": "ffn_down"}
PAIRS = [("Q2_K", "tr2"), ("Q3_K", "tr3"), ("Q4_K", "lm4"), ("Q5_K", "lm5"), ("Q6_K", "lm6"),
         ("Q4_0", "lm4"), ("Q4_1", "lm4"), ("Q5_0", "lm5"), ("Q5_1", "lm5"), ("Q8_0", "lm8")]


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    for k, i in enumerate(order):
        r[i] = float(k)
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den


def main():
    proxy = {}
    for line in open(sys.argv[1]):
        name, t, rel, loss, _ = line.split()
        proxy[(name, t)] = (float(rel), float(loss))
    kl = {}
    for f in glob.glob(sys.argv[2] + "/ccSensL*.json"):
        for r in json.load(open(f))["records"]:
            layer, role = r["item"].split(".", 1)
            kl[(f"blk.{layer}.{ROLES[role]}.weight", r["option"])] = r["dkl"]
    print("| davros type | LookAtMyQuant code | matrices | rho (relative error) | rho (with priors) |")
    print("|---|---|---|---|---|")
    for t, code in PAIRS:
        names = sorted(n for (n, o) in kl if o == code and (n, t) in proxy)
        if not names:
            continue
        m = [kl[(n, code)] for n in names]
        rel = [proxy[(n, t)][0] for n in names]
        loss = [proxy[(n, t)][1] for n in names]
        print(f"| {t} | {code} | {len(names)} | {spearman(rel, m):.3f} | {spearman(loss, m):.3f} |")
    # Every (matrix, width) pair at once: does the proxy order the whole menu?
    pairs = [(n, t, code) for t, code in PAIRS for (n, o) in kl if o == code and (n, t) in proxy
             and t in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "Q8_0")]
    m = [kl[(n, c)] for n, t, c in pairs]
    loss = [proxy[(n, t)][1] for n, t, c in pairs]
    print(f"\nAll {len(pairs)} (matrix, width) pairs together, with priors: rho {spearman(loss, m):.3f}")


if __name__ == "__main__":
    main()
