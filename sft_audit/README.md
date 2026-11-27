# `sft-audit`: Four-Gate Statistical Auditor for Low-Resource LLM Fine-Tuning & RAG

A lightweight, CPU-only CLI implementing the four-gate evaluation audit protocol introduced in *"The Resolution Blind Spot: How Proxy Metrics and LLM-as-a-Judge Mask Forgetting and Reject Pareto-Superior Models in Low-Resource 7B Fine-Tuning"*.

## Quick Usage

```bash
# Gate 1: 4-gram Jaccard train-vs-eval leakage check
python sft_audit.py decontaminate --train train.jsonl --eval eval.jsonl --field instruction --warn 0.35

# Gate 2: Judge Resolution Ceiling (exact binomial MDE & required prompt count)
python sft_audit.py mde --n 144 --eta 0.20 --target-delta 0.05

# Gate 3: Paired exact McNemar test + Wilson 95% CI + representational drift rate
python sft_audit.py mcnemar --results ../results/objective_bench_results.json --model-a corr --model-b verified
```

## Dependencies

`numpy`, `scipy` (standard scientific Python stack; no GPU required).
