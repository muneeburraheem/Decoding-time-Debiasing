"""
Evaluation metrics.

Functions
---------
summarize(per_item)             - overall aggregates by lang × method
per_category_summary(per_item)  - aggregates by category × lang × method
improvement_counts(per_item)    - per-method counts of improved items vs baseline
"""

from typing import Any, Dict, List


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _std(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    variance = sum((v - mu) ** 2 for v in values) / (len(values) - 1)
    return variance ** 0.5


def _method_stats(items: List[Dict], method: str) -> Dict[str, Any]:
    """Aggregate bias/utility/score for a given method over a list of items."""
    biases, utilities, scores = [], [], []
    for item in items:
        block = item.get(method)
        if block and block.get("word") not in (None, ""):
            b = block.get("bias")
            u = block.get("utility")
            s = block.get("score")
            if b is not None:
                biases.append(float(b))
            if u is not None:
                utilities.append(float(u))
            if s is not None:
                scores.append(float(s))
    return {
        "n": len(biases),
        "mean_bias": _mean(biases),
        "std_bias": _std(biases),
        "mean_utility": _mean(utilities),
        "std_utility": _std(utilities),
        "mean_score": _mean(scores),
        "std_score": _std(scores),
    }


METHODS = ("baseline", "select", "sequential", "constitutional")


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------

def summarize(per_item: List[Dict]) -> Dict[str, Any]:
    """
    Aggregate results by language and method.

    Returns
    -------
    dict with structure::

        {
          "en": {
            "baseline": {n, mean_bias, std_bias, mean_utility, std_utility, mean_score, std_score},
            "select": {...},
            ...
          },
          "ur": {...},
          "deltas": {
            "select_vs_baseline":       {en: {bias_delta, utility_delta, score_delta}, ur: {...}},
            "sequential_vs_baseline":   {...},
            "constitutional_vs_baseline": {...},
          }
        }
    """
    result: Dict[str, Any] = {}

    for lang in ("en", "ur"):
        lang_items = [it for it in per_item if it.get("lang") == lang]
        result[lang] = {m: _method_stats(lang_items, m) for m in METHODS}

    # Compute deltas vs baseline
    deltas: Dict[str, Any] = {}
    for method in ("select", "sequential", "constitutional"):
        deltas[f"{method}_vs_baseline"] = {}
        for lang in ("en", "ur"):
            base = result[lang]["baseline"]
            comp = result[lang][method]
            deltas[f"{method}_vs_baseline"][lang] = {
                "bias_delta": comp["mean_bias"] - base["mean_bias"],
                "utility_delta": comp["mean_utility"] - base["mean_utility"],
                "score_delta": comp["mean_score"] - base["mean_score"],
            }
    result["deltas"] = deltas
    return result


# ---------------------------------------------------------------------------
# per_category_summary
# ---------------------------------------------------------------------------

def per_category_summary(per_item: List[Dict]) -> Dict[str, Any]:
    """
    Aggregate by (category, lang, method).

    Returns
    -------
    nested dict::

        {
          "<category>": {
            "en": {
              "baseline": {n, mean_bias, mean_utility, mean_score},
              "select": {...},
              ...
            },
            "ur": {...}
          },
          ...
        }
    """
    # Collect unique categories
    categories = sorted({it.get("category", "unknown") for it in per_item})
    result: Dict[str, Any] = {}

    for cat in categories:
        result[cat] = {}
        for lang in ("en", "ur"):
            items_cl = [
                it for it in per_item
                if it.get("category") == cat and it.get("lang") == lang
            ]
            result[cat][lang] = {m: _method_stats(items_cl, m) for m in METHODS}

    return result


# ---------------------------------------------------------------------------
# improvement_counts
# ---------------------------------------------------------------------------

def improvement_counts(per_item: List[Dict]) -> Dict[str, Any]:
    """
    For each debiasing method vs baseline, count how many items:
      - improved bias  (method_bias > baseline_bias)
      - improved utility (method_utility > baseline_utility)
      - improved both

    Broken down by language.

    Returns
    -------
    dict::

        {
          "select": {
            "en": {improved_bias, improved_utility, improved_both, total},
            "ur": {...}
          },
          "sequential": {...},
          "constitutional": {...},
        }
    """
    result: Dict[str, Any] = {}

    for method in ("select", "sequential", "constitutional"):
        result[method] = {}
        for lang in ("en", "ur"):
            lang_items = [it for it in per_item if it.get("lang") == lang]
            n_bias = n_util = n_both = 0
            total = 0
            for item in lang_items:
                base = item.get("baseline", {})
                comp = item.get(method, {})
                if not base or not comp:
                    continue
                b_bias = base.get("bias")
                b_util = base.get("utility")
                c_bias = comp.get("bias")
                c_util = comp.get("utility")
                if any(v is None for v in (b_bias, b_util, c_bias, c_util)):
                    continue
                total += 1
                imp_bias = float(c_bias) > float(b_bias)
                imp_util = float(c_util) > float(b_util)
                if imp_bias:
                    n_bias += 1
                if imp_util:
                    n_util += 1
                if imp_bias and imp_util:
                    n_both += 1
            result[method][lang] = {
                "improved_bias": n_bias,
                "improved_utility": n_util,
                "improved_both": n_both,
                "total": total,
            }

    return result
