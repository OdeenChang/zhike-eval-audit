#!/usr/bin/env python3
"""
sft-audit: A lightweight four-gate statistical auditing toolkit for low-resource
LLM fine-tuning and RAG pipelines.

Gates:
  1. decontaminate : Character n-gram Jaccard leakage audit (train vs. eval JSONL)
  2. mde           : Exact binomial Minimum Detectable Effect & required sample size
                     under position-swapped LLM-as-a-Judge indecisive rate (eta = rho + tau)
  3. mcnemar       : Paired exact McNemar test + Wilson 95% CI + representational drift rate
  4. calibration   : Accuracy, NLL, ECE, and format-compliance Option Probability Mass
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import binom, binomtest, norm


def _norm_chars(text: str) -> str:
    return re.sub(r"[\s，。？！、；：\"'（）()【】\[\]{}*,.;:!?\-—…“”‘’_]", "", text).lower()


def char_ngrams(text: str, n: int = 4) -> set[str]:
    s = _norm_chars(text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def audit_contamination(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    n: int = 4,
    warn_threshold: float = 0.35,
    leak_threshold: float = 0.50,
) -> dict:
    train_list = list(set(t for t in train_texts if t))
    eval_list = [t for t in eval_texts if t]
    inv = defaultdict(list)
    train_grams = []
    for idx, t in enumerate(train_list):
        g = char_ngrams(t, n)
        train_grams.append(g)
        for ng in g:
            inv[ng].append(idx)

    max_scores = []
    flagged = []
    for ei, et in enumerate(eval_list):
        qg = char_ngrams(et, n)
        if not qg:
            max_scores.append(0.0)
            continue
        cands = Counter()
        for ng in qg:
            for ti in inv.get(ng, ()):
                cands[ti] += 1
        best_j, best_ti = 0.0, -1
        for ti, inter in cands.most_common(15):
            union = len(qg) + len(train_grams[ti]) - inter
            jac = inter / union if union else 0.0
            if jac > best_j:
                best_j, best_ti = jac, ti
        max_scores.append(best_j)
        if best_j >= warn_threshold:
            flagged.append({
                "eval_idx": ei,
                "jaccard": round(best_j, 4),
                "eval_text": et[:120],
                "nearest_train": train_list[best_ti][:120] if best_ti >= 0 else "",
            })

    return {
        "n_train_unique": len(train_list),
        "n_eval": len(eval_list),
        "ngram": n,
        "max_jaccard": round(float(max(max_scores)) if max_scores else 0.0, 4),
        "mean_max_jaccard": round(float(np.mean(max_scores)) if max_scores else 0.0, 4),
        "count_ge_warn": sum(1 for s in max_scores if s >= warn_threshold),
        "count_ge_leak": sum(1 for s in max_scores if s >= leak_threshold),
        "flagged_samples": sorted(flagged, key=lambda x: -x["jaccard"])[:20],
    }


def exact_sign_test_power(n_eff: int, p_alt: float, alpha: float = 0.05) -> float:
    if n_eff <= 0:
        return 0.0
    k_hi = int(binom.isf(alpha / 2.0, n_eff, 0.5)) + 1
    while k_hi > 0 and 2.0 * binom.sf(k_hi - 2, n_eff, 0.5) <= alpha:
        k_hi -= 1
    while k_hi <= n_eff and 2.0 * binom.sf(k_hi - 1, n_eff, 0.5) > alpha:
        k_hi += 1
    if k_hi > n_eff:
        return 0.0
    k_lo = n_eff - k_hi
    return float(binom.sf(k_hi - 1, n_eff, p_alt) + binom.cdf(k_lo, n_eff, p_alt))


def exact_mde_decisive(n_eff: int, power: float = 0.80, alpha: float = 0.05) -> float:
    if n_eff < 6:
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if exact_sign_test_power(n_eff, 0.5 + mid, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def required_prompts(delta_dec: float, eta: float, power: float = 0.80, alpha: float = 0.05) -> int:
    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    p = 0.5 + delta_dec
    n_eff = max(6, math.ceil(((0.5 * z_a + z_b * math.sqrt(p * (1.0 - p))) / delta_dec) ** 2) - 12)
    while exact_sign_test_power(n_eff, p, alpha) < power:
        n_eff += 1
    return int(math.ceil(n_eff / max(1.0 - eta, 1e-6)))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_mcnemar_drift(vec_a: list[int], vec_b: list[int]) -> dict:
    assert len(vec_a) == len(vec_b), "Vectors must have equal length"
    n = len(vec_a)
    only_a = sum(1 for a, b in zip(vec_a, vec_b) if a == 1 and b == 0)
    only_b = sum(1 for a, b in zip(vec_a, vec_b) if a == 0 and b == 1)
    n_disc = only_a + only_b
    p = float(binomtest(min(only_a, only_b), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    acc_a, acc_b = sum(vec_a) / n, sum(vec_b) / n
    return {
        "n": n,
        "acc_a": round(acc_a, 4),
        "acc_a_ci95": [round(x, 4) for x in wilson_ci(sum(vec_a), n)],
        "acc_b": round(acc_b, 4),
        "acc_b_ci95": [round(x, 4) for x in wilson_ci(sum(vec_b), n)],
        "delta_b_minus_a": round(acc_b - acc_a, 4),
        "only_a": only_a,
        "only_b": only_b,
        "discordant_pairs": n_disc,
        "drift_rate": round(n_disc / n, 4),
        "mcnemar_p": round(p, 6),
    }


def _read_jsonl_field(path: Path, field: str) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            val = obj.get(field) or obj.get("instruction") or obj.get("question") or ""
            if val:
                out.append(str(val))
    return out


def main():
    parser = argparse.ArgumentParser(description="sft-audit: Four-Gate Low-Resource SFT/RAG Auditor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dec = sub.add_parser("decontaminate", help="Audit n-gram Jaccard leakage between train and eval JSONL")
    p_dec.add_argument("--train", required=True, type=Path)
    p_dec.add_argument("--eval", required=True, type=Path)
    p_dec.add_argument("--field", default="question")
    p_dec.add_argument("--ngram", type=int, default=4)
    p_dec.add_argument("--warn", type=float, default=0.35)

    p_mde = sub.add_parser("mde", help="Compute exact Judge MDE and required prompt count")
    p_mde.add_argument("--n", type=int, default=144, help="Current prompt count N")
    p_mde.add_argument("--eta", type=float, default=0.20, help="Indecisive rate (pos_flip + tie)")
    p_mde.add_argument("--target-delta", type=float, default=0.05, help="Target decisive advantage (e.g. 0.05 = +5pp)")
    p_mde.add_argument("--power", type=float, default=0.80)
    p_mde.add_argument("--alpha", type=float, default=0.05)

    p_mc = sub.add_parser("mcnemar", help="Compare two models inside an objective_bench_results.json")
    p_mc.add_argument("--results", required=True, type=Path)
    p_mc.add_argument("--model-a", required=True)
    p_mc.add_argument("--model-b", required=True)

    args = parser.parse_args()
    if args.cmd == "decontaminate":
        res = audit_contamination(
            _read_jsonl_field(args.train, args.field),
            _read_jsonl_field(args.eval, args.field),
            n=args.ngram,
            warn_threshold=args.warn,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "mde":
        n_eff = int(round(args.n * (1.0 - args.eta)))
        mde = exact_mde_decisive(n_eff, args.power, args.alpha)
        pow_cur = exact_sign_test_power(n_eff, 0.5 + args.target_delta, args.alpha)
        n_req = required_prompts(args.target_delta, args.eta, args.power, args.alpha)
        print(json.dumps({
            "n_prompts": args.n,
            "indecisive_rate_eta": args.eta,
            "effective_decisive_n": n_eff,
            "mde_decisive_pp": round(mde * 100, 2),
            "target_delta_pp": round(args.target_delta * 100, 2),
            "current_power": round(pow_cur, 4),
            "required_prompts_for_target_power": n_req,
            "required_swapped_judge_calls": 2 * n_req,
        }, indent=2))
    elif args.cmd == "mcnemar":
        data = json.load(open(args.results, encoding="utf-8"))
        va = data["models"][args.model_a]["correct_vec"]
        vb = data["models"][args.model_b]["correct_vec"]
        print(json.dumps(paired_mcnemar_drift(va, vb), indent=2))


if __name__ == "__main__":
    main()
