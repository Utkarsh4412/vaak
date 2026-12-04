"""Explicit text normalization and edit-count aggregation for speech evaluation."""

from __future__ import annotations

import unicodedata
from math import sqrt
from statistics import NormalDist

import numpy as np


def binomial_interval(correct: int, total: int) -> dict:
    """Wilson interval for a finite clip-level detection count."""
    if not total:
        return {"correct": correct, "total": total, "accuracy": None, "wilson_95_interval": None}
    p = correct / total
    z = NormalDist().inv_cdf(0.975)
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return {
        "correct": correct,
        "total": total,
        "accuracy": p,
        "wilson_95_interval": [max(0, center - half), min(1, center + half)],
    }


def normalize(text: str) -> str:
    """NFKC, casefold, punctuation/symbol removal and whitespace collapse.

    Combining marks and digits are retained. No transliteration, number
    expansion, synonym matching or reference-specific correction is applied.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(
        "".join(
            " " if c.isspace() else c
            for c in text
            if c.isspace() or unicodedata.category(c)[0] not in {"P", "S", "C"}
        ).split()
    )


def edits(reference: list[str], hypothesis: list[str]) -> dict[str, int | float | None]:
    """Minimum Levenshtein distance with substitution/deletion/insertion counts."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(hypothesis, 1):
            cost, s, d, ins = previous[j - 1]
            diagonal = (cost + (expected != actual), s + (expected != actual), d, ins)
            cost, s, d, ins = previous[j]
            deletion = (cost + 1, s, d + 1, ins)
            cost, s, d, ins = current[j - 1]
            insertion = (cost + 1, s, d, ins + 1)
            current.append(min([diagonal, deletion, insertion], key=lambda row: row[0]))
        previous = current
    distance, substitutions, deletions, insertions = previous[-1]
    return {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "errors": distance,
        "reference_units": len(reference),
        "rate": distance / len(reference) if reference else None,
    }


def score(reference: str, hypothesis: str) -> dict:
    expected, actual = normalize(reference), normalize(hypothesis)
    return {
        "normalized_reference": expected,
        "normalized_hypothesis": actual,
        "wer": edits(expected.split(), actual.split()),
        "cer": edits(list(expected.replace(" ", "")), list(actual.replace(" ", ""))),
    }


def pooled(rows: list[dict], key: str, *, seed: int = 4412) -> dict:
    """Pool edit counts and bootstrap independent clips, preserving failures."""
    errors = np.array([row[key]["errors"] for row in rows])
    units = np.array([row[key]["reference_units"] for row in rows])
    if not len(rows) or not units.sum():
        return {
            "clips": len(rows),
            "errors": int(errors.sum()),
            "reference_units": int(units.sum()),
            "rate": None,
        }
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(rows), size=(2000, len(rows)))
    rates = errors[draws].sum(axis=1) / units[draws].sum(axis=1)
    return {
        "clips": len(rows),
        "errors": int(errors.sum()),
        "reference_units": int(units.sum()),
        "rate": float(errors.sum() / units.sum()),
        "clip_bootstrap_95_interval": [float(v) for v in np.percentile(rates, [2.5, 97.5])],
        "bootstrap_draws": len(draws),
        "bootstrap_seed": seed,
    }
