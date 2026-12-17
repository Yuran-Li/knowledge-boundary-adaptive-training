"""Summaries of the logprobs a backend actually returns.

Top-k logprobs are not the full vocabulary distribution. This module never
converts a chosen-token logprob, or a renormalized top-k, into a claim about
full-distribution entropy.
"""

from __future__ import annotations

import math


def _logprob_of(value) -> float:
    if isinstance(value, dict):
        return float(value["logprob"])
    return float(value.logprob)


def summarize_token_logprobs(token_ids: list[int], step_logprobs, requested_k: int | None) -> dict:
    if not step_logprobs:
        return {
            "status": "unavailable",
            "requested_top_k": requested_k,
            "n_positions": 0,
            "mean_chosen_logprob": None,
            "mean_top1_top2_margin": None,
            "mean_topk_entropy_renormalized": None,
            "full_distribution_entropy": None,
            "reason": "the inference backend did not return a distribution over tokens",
        }
    chosen = []
    margins = []
    topk_entropies = []
    for token_id, distribution in zip(token_ids, step_logprobs):
        if not distribution:
            continue
        parsed = [(int(key), _logprob_of(value)) for key, value in distribution.items()]
        parsed.sort(key=lambda item: item[1], reverse=True)
        by_id = {key: logprob for key, logprob in parsed}
        if int(token_id) in by_id:
            chosen.append(by_id[int(token_id)])
        if len(parsed) >= 2:
            margins.append(parsed[0][1] - parsed[1][1])
        logs = [logprob for _, logprob in parsed]
        peak = max(logs)
        weights = [math.exp(logprob - peak) for logprob in logs]
        total = sum(weights) or 1.0
        entropy = 0.0
        for weight in weights:
            probability = weight / total
            if probability > 0:
                entropy -= probability * math.log(probability)
        topk_entropies.append(entropy)

    def _mean(values: list[float]) -> float | None:
        if not values:
            return None
        return float(sum(values) / len(values))

    return {
        "status": "top_k_only",
        "requested_top_k": requested_k,
        "n_positions": len(list(step_logprobs)),
        "mean_chosen_logprob": _mean(chosen),
        "mean_top1_top2_margin": _mean(margins),
        "mean_topk_entropy_renormalized": _mean(topk_entropies),
        "full_distribution_entropy": None,
        "reason": "top-k logprobs do not determine the entropy of the full vocabulary",
    }
