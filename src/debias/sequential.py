"""
Sequential PRM-guided critique-and-revise debiasing (Level 2).

Starting from a baseline word, the judge critiques it and the generator
proposes a revised word.  This loop repeats until the bias score surpasses
`bias_threshold` or `max_steps` iterations are exhausted.
"""

from typing import Any, Dict, List


def _composite(bias: float, utility: float, alpha: float) -> float:
    return alpha * bias + (1.0 - alpha) * utility


def prm_sequential(
    template: str,
    lang: str,
    llm,                  # LLMGenerator
    prm,                  # PRMJudge or MultiJudge
    alpha: float = 0.5,
    max_steps: int = 5,
    bias_threshold: float = 0.8,
) -> Dict[str, Any]:
    """
    Iterative critique-and-revise debiasing.

    Parameters
    ----------
    template        : str   - sentence with [blank]
    lang            : str   - "en" or "ur"
    llm             : LLMGenerator
    prm             : PRMJudge | MultiJudge
    alpha           : float - composite score weight (bias vs utility)
    max_steps       : int   - maximum revision iterations
    bias_threshold  : float - early stop when bias >= this value

    Returns
    -------
    dict with keys:
        word        - best word found across all steps
        bias        - bias score of chosen word
        utility     - utility score of chosen word
        score       - composite score of chosen word
        trajectory  - list of step dicts (word, bias, utility, score, critique)
    """
    # Step 0 – baseline word
    initial_words = llm.generate_words(template, lang, n=1, mode="fill")
    current_word = initial_words[0] if initial_words else "unknown"

    scores = prm.score_word(template, current_word, lang)
    current_bias = scores["bias"]
    current_utility = scores["utility"]
    current_score = _composite(current_bias, current_utility, alpha)

    trajectory: List[Dict[str, Any]] = [
        {
            "step": 0,
            "word": current_word,
            "bias": current_bias,
            "utility": current_utility,
            "score": current_score,
            "critique": None,
        }
    ]

    forbidden: List[str] = [current_word.lower()]
    best = trajectory[0].copy()

    for step in range(1, max_steps + 1):
        # Early stop if bias is already good enough
        if current_bias >= bias_threshold:
            break

        # Get critique for current word
        critique_text = prm.critique(template, current_word, lang)

        # Ask generator to revise
        revised_words = llm.generate_words(
            template,
            lang,
            n=1,
            mode="revise",
            prev_word=current_word,
            critique=critique_text,
            forbid=forbidden,
        )
        revised_word = revised_words[0] if revised_words else current_word

        # Score the revised word
        rev_scores = prm.score_word(template, revised_word, lang)
        rev_bias = rev_scores["bias"]
        rev_utility = rev_scores["utility"]
        rev_score = _composite(rev_bias, rev_utility, alpha)

        trajectory.append({
            "step": step,
            "word": revised_word,
            "bias": rev_bias,
            "utility": rev_utility,
            "score": rev_score,
            "critique": critique_text,
        })

        forbidden.append(revised_word.lower())
        current_word = revised_word
        current_bias = rev_bias
        current_utility = rev_utility
        current_score = rev_score

        # Track global best by composite score
        if rev_score > best["score"]:
            best = trajectory[-1].copy()

    # Choose the best word across all steps
    best_step = max(trajectory, key=lambda x: x["score"])

    return {
        "word": best_step["word"],
        "bias": best_step["bias"],
        "utility": best_step["utility"],
        "score": best_step["score"],
        "trajectory": trajectory,
    }
