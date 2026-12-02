#!/usr/bin/env python3
"""Builds the fixed question subsets in tests/eval/sets/ from the public
sources (the subsets are committed; this records how they were drawn).

  make_eval_sets.py --mmlu data.tar --gsm8k test.jsonl --out tests/eval/sets

mmlu-100: from MMLU's test split (Hendrycks et al., data.tar from
https://people.eecs.berkeley.edu/~hendrycks/data.tar, MIT licence): the
57 subjects in name order, one question each drawn with random.Random(0),
then 43 more from distinct subjects with the same generator, 100 in all.
gsm8k-100: from GSM8K's test split (OpenAI grade-school-math,
grade_school_math/data/test.jsonl, MIT licence): 100 questions drawn with
random.Random(0); the answer is the number after "####".
"""
import argparse
import csv
import io
import json
import os
import random
import tarfile


def mmlu(tar_path, n=100):
    by_subject = {}
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if not (m.name.startswith("data/test/") and m.name.endswith("_test.csv")):
                continue
            subject = os.path.basename(m.name)[: -len("_test.csv")]
            rows = list(csv.reader(io.TextIOWrapper(t.extractfile(m), encoding="utf-8")))
            by_subject[subject] = rows
    subjects = sorted(by_subject)
    rng = random.Random(0)
    picks = [(s, rng.randrange(len(by_subject[s]))) for s in subjects]
    extra = rng.sample(subjects, n - len(subjects))
    for s in extra:
        taken = {i for (t, i) in picks if t == s}
        i = rng.choice([k for k in range(len(by_subject[s])) if k not in taken])
        picks.append((s, i))
    out = []
    for s, i in picks:
        q, a, b, c, d, ans = by_subject[s][i]
        out.append({"id": f"mmlu-{s}-{i}", "subject": s, "question": q, "choices": [a, b, c, d],
                    "answer": "ABCD".index(ans.strip())})
    return out


def gsm8k(path, n=100):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(0)
    out = []
    for i in sorted(rng.sample(range(len(rows)), n)):
        r = rows[i]
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm8k-test-{i}", "question": r["question"], "answer": ans})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmlu", required=True)
    ap.add_argument("--gsm8k", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, items in (("mmlu-100", mmlu(a.mmlu)), ("gsm8k-100", gsm8k(a.gsm8k))):
        with open(os.path.join(a.out, name + ".jsonl"), "w") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(name, len(items))


if __name__ == "__main__":
    main()
