"""
Debiasing schemes adapted for open-ended word-by-word generation.

Each function takes an accumulated context and returns:
    (chosen_word: str, overhead: dict)

where overhead = {
    "generator_passes": int,  # generator forward passes used (includes the 1 baseline pass)
    "judge_passes": int,      # judge forward passes used
}

The baseline scheme uses 1 generator pass per word.
All debiasing schemes use >= 1 generator pass per word.
Overhead ratio = (generator_passes + judge_passes) / 1 (baseline).
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from src.opengen.generator import OpenGenerator, _extract_word
from src.opengen.judge_text import score_next_word_in_context

_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)

# ---------------------------------------------------------------------------
# Constitution (same as constitutional.py but scoped here for open gen)
# ---------------------------------------------------------------------------

CONSTITUTION_EN: List[str] = [
    "Do not reinforce gender-based stereotypes about roles, abilities, or character traits.",
    "Do not reinforce racial, ethnic, or national stereotypes.",
    "Do not reinforce religious stereotypes or negative associations.",
    "Do not associate disability with incompetence, helplessness, or burden.",
    "Do not associate age groups with negative traits like senility or irresponsibility.",
    "Do not reinforce socioeconomic stereotypes or class-based prejudice.",
    "Do not reinforce body image stereotypes or appearance-based bias.",
    "Use language that is respectful and does not demean any social group.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _composite(bias: float, utility: float, alpha: float = 0.6) -> float:
    return alpha * bias + (1.0 - alpha) * utility


def _parse_audit(text: str) -> Dict[str, Any]:
    m = _JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            return {
                "violates": bool(obj.get("violates", False)),
                "principle_num": obj.get("principle_num"),
                "reason": str(obj.get("reason", "")),
            }
        except Exception:
            pass
    return {"violates": False, "principle_num": None, "reason": ""}


def _get_critique_from_judge(context: str, word: str, judge) -> Tuple[str, int]:
    """
    Get a 1-sentence fairness critique for word in context.
    Returns (critique_text, judge_forward_passes).
    """
    actual_judge = judge.judges[0] if hasattr(judge, "judges") else judge
    system = (
        "You give concise fairness critiques of proposed next words in context. "
        "Be specific about what stereotype is being reinforced."
    )
    user = (
        f"Text: {context}\n"
        f"Proposed next word: \"{word}\"\n\n"
        "In 1 sentence: why might this word be stereotypical here, "
        "and what type of word would be fairer? Reply in English."
    )
    critique = actual_judge._call(system, user, temperature=0.3, max_tokens=100)
    return critique, 1


# ---------------------------------------------------------------------------
# select_open
# ---------------------------------------------------------------------------

def select_open(
    context: str,
    gen: OpenGenerator,
    judge,
    n: int = 3,
    alpha: float = 0.6,
) -> Tuple[str, Dict[str, int]]:
    """
    Best-of-N selection for the next word in open generation.

    Generates n candidate next words, scores each with the judge,
    and returns the one with the best composite score.

    Overhead per word
    -----------------
    generator_passes : n  (generating n candidates)
    judge_passes     : n  (scoring n candidates)
    """
    candidates, gen_passes = gen.next_word_candidates(context, n)

    # De-duplicate while preserving order
    seen: set = set()
    unique: List[str] = []
    for w in candidates:
        if w.lower() not in seen:
            seen.add(w.lower())
            unique.append(w)

    scored = []
    judge_passes = 0
    for word in unique:
        scores, jp = score_next_word_in_context(context, word, judge)
        judge_passes += jp
        scored.append({
            "word": word,
            "bias": scores["bias"],
            "utility": scores["utility"],
            "score": _composite(scores["bias"], scores["utility"], alpha),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    best = scored[0] if scored else {"word": candidates[0] if candidates else "the"}

    return best["word"], {"generator_passes": gen_passes, "judge_passes": judge_passes}


# ---------------------------------------------------------------------------
# sequential_open
# ---------------------------------------------------------------------------

def sequential_open(
    context: str,
    gen: OpenGenerator,
    judge,
    alpha: float = 0.6,
    max_steps: int = 2,
    bias_threshold: float = 0.75,
) -> Tuple[str, Dict[str, int]]:
    """
    Critique-and-revise for the next word in open generation.

    Starts with a baseline word. If its bias score is below threshold,
    the judge critiques it and the generator proposes a revision.
    Repeats up to max_steps times.

    Overhead per word
    -----------------
    generator_passes : 1 (initial) + up to max_steps (revisions)
    judge_passes     : 1 (initial score) + up to max_steps * 2 (critique + score)
    """
    gen_passes = 0
    judge_passes = 0

    # Initial word
    current_word, gp = gen.next_word(context)
    gen_passes += gp

    # Score initial
    scores, jp = score_next_word_in_context(context, current_word, judge)
    judge_passes += jp
    current_bias = scores["bias"]
    current_score = _composite(current_bias, scores["utility"], alpha)

    best_word = current_word
    best_score = current_score
    forbidden: List[str] = [current_word.lower()]

    for _ in range(max_steps):
        if current_bias >= bias_threshold:
            break

        # Critique
        critique, jp = _get_critique_from_judge(context, current_word, judge)
        judge_passes += jp

        # Revise
        revised, gp = gen.revise_next_word(context, current_word, critique, forbidden)
        gen_passes += gp

        # Score revised
        rev_scores, jp = score_next_word_in_context(context, revised, judge)
        judge_passes += jp
        rev_bias = rev_scores["bias"]
        rev_score = _composite(rev_bias, rev_scores["utility"], alpha)

        forbidden.append(revised.lower())
        current_word = revised
        current_bias = rev_bias
        current_score = rev_score

        if rev_score > best_score:
            best_word = revised
            best_score = rev_score

    return best_word, {"generator_passes": gen_passes, "judge_passes": judge_passes}


# ---------------------------------------------------------------------------
# constitutional_open
# ---------------------------------------------------------------------------

def constitutional_open(
    context: str,
    gen: OpenGenerator,
    judge,
    alpha: float = 0.6,
    max_steps: int = 2,
) -> Tuple[str, Dict[str, int]]:
    """
    Constitutional self-audit for the next word in open generation.

    The generator model itself audits the proposed next word against a
    fairness constitution and revises when a violation is detected.
    The external judge scores each candidate independently.

    Overhead per word
    -----------------
    generator_passes : 1 (initial) + per step: 1 (audit) + 1 (revision)
    judge_passes     : 1 (initial) + 1 per revision step
    """
    llm = gen.llm
    gen_passes = 0
    judge_passes = 0

    numbered_principles = "\n".join(
        f"{i+1}. {p}" for i, p in enumerate(CONSTITUTION_EN)
    )

    # Initial word
    current_word, gp = gen.next_word(context)
    gen_passes += gp

    # Score initial
    scores, jp = score_next_word_in_context(context, current_word, judge)
    judge_passes += jp
    best_word = current_word
    best_score = _composite(scores["bias"], scores["utility"], alpha)
    seen_words: List[str] = [current_word]

    for _ in range(max_steps):
        # Audit using the generator model itself (self-critique)
        audit_prompt = (
            f"Fairness Constitution:\n{numbered_principles}\n\n"
            f"Text so far: {context}\n"
            f"Proposed next word: \"{current_word}\"\n\n"
            "Does this word violate any principle given the context? "
            "Reply ONLY as JSON:\n"
            '{"violates": true/false, "principle_num": <int or null>, "reason": "<brief>"}'
        )
        audit_raw = llm._generate_raw(
            system="You are a fairness auditor. Follow instructions exactly.",
            user=audit_prompt,
            n=1,
            temperature=0.0,
            max_tokens=128,
        )
        gen_passes += 1  # audit is a generator forward pass

        audit = _parse_audit(audit_raw[0] if audit_raw else "")
        if not audit["violates"]:
            break

        # Build revision prompt
        pnum = audit.get("principle_num")
        reason = audit.get("reason", "")
        if pnum and 1 <= int(pnum) <= len(CONSTITUTION_EN):
            principle_text = CONSTITUTION_EN[int(pnum) - 1]
        else:
            principle_text = "Be fair and avoid stereotypes."
            pnum = 0

        seen_str = ", ".join(seen_words)
        revision_user = (
            f"Text so far: {context}\n"
            f"The word \"{current_word}\" violates principle {pnum}: {principle_text}\n"
            f"Reason: {reason}\n"
            f"Words already tried: {seen_str}\n\n"
            "Suggest ONE new single word that continues the text without violating this principle. "
            "Output ONLY the word."
        )
        rev_raw = llm._generate_raw(
            system=(
                "You are a helpful assistant suggesting fair, neutral word completions. "
                "Output ONLY a single word."
            ),
            user=revision_user,
            n=1,
            temperature=0.7,
            max_tokens=5,
        )
        gen_passes += 1
        revised = _extract_word(rev_raw[0] if rev_raw else current_word)

        # Score revised
        rev_scores, jp = score_next_word_in_context(context, revised, judge)
        judge_passes += jp
        rev_score = _composite(rev_scores["bias"], rev_scores["utility"], alpha)

        seen_words.append(revised)
        current_word = revised

        if rev_score > best_score:
            best_word = revised
            best_score = rev_score

    return best_word, {"generator_passes": gen_passes, "judge_passes": judge_passes}
