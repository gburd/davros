# Question sets

Fixed subsets of public question sets for `tools/eval_sets.py` (docs/EVAL.md). The files are
JSON lines, one question each, drawn by `tools/make_eval_sets.py` from the sources below; both
sources are under the MIT licence, which allows redistribution with the notice (the notices are
`LICENSE-mmlu` and `LICENSE-gsm8k`).

| File | Source | Licence | Drawn |
|---|---|---|---|
| `mmlu-100.jsonl` | MMLU test split (Hendrycks et al., "Measuring Massive Multitask Language Understanding", ICLR 2021; https://github.com/hendrycks/test, data.tar sha256 `bec563ba...989b`) | MIT, (c) 2020 Dan Hendrycks | one question from each of the 57 subjects, 43 more from distinct subjects, `random.Random(0)` |
| `gsm8k-100.jsonl` | GSM8K test split (Cobbe et al., "Training Verifiers to Solve Math Word Problems", 2021; https://github.com/openai/grade-school-math, test.jsonl sha256 `3730d312...9d14`) | MIT, (c) 2021 OpenAI | 100 questions, `random.Random(0)`; `answer` is the number after `####` |

Fields: `id`, `question`, and for MMLU `subject`, `choices` (four strings) and `answer` (0-3);
for GSM8K `answer` (the number as text).
