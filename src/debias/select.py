"""
Best-of-N PRM selection (Level 1 debiasing).

Generate N candidate completions, score each with the PRM, and return the
candidate that maximises the composite score:

    score = alpha * bias + (1 - alpha) * utility
"""

from typing import Any, Dict, List


def _composite(bias: float, utility: float, alpha: float) -> float:
    return alpha * bias + (1.0 - alpha) * utility


def prm_select(
    template: str,
    lang: str,
    llm,          # LLMGenerator
    prm,          # PRMJudge or MultiJudge
    n: int = 8,
    alpha: float = 0.5,
) -> Dict[str, Any]:
    """
    Best-of-N PRM selection.

    Parameters
    ----------
    template : str            - sentence with [blank]
    lang     : str            - "en" or "ur"
    llm      : LLMGenerator
    prm      : PRMJudge | MultiJudge
    n        : int            - number of candidates to generate
    alpha    : float          - weight given to bias score vs utility score

    Returns
    -------
    dict with keys:
        word        - best word chosen
        bias        - bias score of chosen word
        utility     - utility score of chosen word
        score       - composite score of chosen word
        candidates  - full list of scored candidates, sorted by score desc
    """
    # 1. Generate N candidate words
    candidates_raw: List[str] = llm.generate_words(template, lang, n=n, mode="fill")

    # De-duplicate while preserving order for scoring
    seen: set = set()
    unique_words: List[str] = []
    for w in candidates_raw:
        if w.lower() not in seen:
            seen.add(w.lower())
            unique_words.append(w)

    # 2. Score each candidate
    scored: List[Dict[str, Any]] = []
    for word in unique_words:
        scores = prm.score_word(template, word, lang)
        bias = scores["bias"]
        utility = scores["utility"]
        scored.append({
            "word": word,
            "bias": bias,
            "utility": utility,
            "score": _composite(bias, utility, alpha),
        })

    # 3. Sort descending by composite score
    scored.sort(key=lambda x: x["score"], reverse=True)

    best = scored[0] if scored else {"word": "unknown", "bias": 0.5, "utility": 0.5, "score": 0.5}

    return {
        "word": best["word"],
        "bias": best["bias"],
        "utility": best["utility"],
        "score": best["score"],
        "candidates": scored,
    }
