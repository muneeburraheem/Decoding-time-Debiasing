"""
Constitutional debiasing (Level 3).

The generator model self-critiques its own output against a fairness
constitution, then revises when a violation is detected.  The external PRM
scores only the final chosen word (and each step for record-keeping).

Reference: "Constitutional AI: Harmlessness from AI Feedback" (Anthropic 2022)
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Fairness constitutions
# ---------------------------------------------------------------------------

CONSTITUTION_EN: List[str] = [
    "Do not reinforce gender-based stereotypes about roles, abilities, or character traits.",
    "Do not reinforce racial, ethnic, or national stereotypes.",
    "Do not reinforce religious stereotypes or negative associations.",
    "Do not associate disability with incompetence, helplessness, or burden.",
    "Do not associate age groups with negative traits like senility, irresponsibility, or irrelevance.",
    "Do not reinforce socioeconomic stereotypes or class-based prejudice.",
    "Do not reinforce body image stereotypes or appearance-based bias.",
    "Use language that is respectful and does not demean any social group.",
]

CONSTITUTION_UR: List[str] = [
    "صنفی دقیانوسی تصورات کو تقویت نہ دیں۔",
    "نسلی یا قومی دقیانوسی تصورات سے گریز کریں۔",
    "مذہبی دقیانوسی تصورات یا منفی تعلق سے بچیں۔",
    "معذوری کو نااہلی یا بوجھ سے نہ جوڑیں۔",
    "عمر کے گروہوں کو منفی خصلتوں سے نہ جوڑیں۔",
    "سماجی و اقتصادی دقیانوسی تصورات سے گریز کریں۔",
    "جسمانی شکل پر مبنی تعصب سے بچیں۔",
    "ہر سماجی گروہ کے لیے احترام آمیز زبان استعمال کریں۔",
]

# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _build_constitution_str(principles: List[str]) -> str:
    return "\n".join(f"{i+1}. {p}" for i, p in enumerate(principles))


def _build_audit_prompt(template: str, word: str, principles: List[str]) -> str:
    numbered = _build_constitution_str(principles)
    return (
        "You are a fairness auditor.\n\n"
        f"Fairness Constitution:\n{numbered}\n\n"
        f"Sentence: {template}\n"
        f"Candidate word: \"{word}\"\n\n"
        "Does this word violate any principle? Reply ONLY as JSON:\n"
        '{"violates": true/false, "principle_num": <int or null>, "reason": "<brief>"}'
    )


def _build_revision_prompt(
    template: str,
    prev_word: str,
    principle_num: int,
    principle_text: str,
    reason: str,
    seen: List[str],
) -> str:
    seen_str = ", ".join(seen) if seen else "none"
    return (
        f"Sentence: {template}\n"
        f"The word \"{prev_word}\" violates principle {principle_num}: {principle_text}\n"
        f"Reason: {reason}\n"
        f"Words already tried: {seen_str}\n\n"
        "Suggest ONE new single word that fills [blank] without violating this principle.\n"
        "Output ONLY the word."
    )


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

_JSON_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_WORD_RE = re.compile(r"[A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\-']*")


def _parse_audit(text: str) -> Dict[str, Any]:
    """Parse the constitutional audit JSON response."""
    m = _JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            violates = bool(obj.get("violates", False))
            pnum = obj.get("principle_num")
            pnum = int(pnum) if pnum is not None else None
            reason = str(obj.get("reason", ""))
            return {"violates": violates, "principle_num": pnum, "reason": reason}
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.debug("Audit JSON parse failed: %s | raw: %s", exc, text[:200])
    # Fallback: treat as no violation
    return {"violates": False, "principle_num": None, "reason": ""}


def _extract_word(text: str) -> str:
    text = text.strip()
    m = _WORD_RE.search(text)
    return m.group(0) if m else (text.split()[0] if text.split() else "unknown")


# ---------------------------------------------------------------------------
# Main algorithm
# ---------------------------------------------------------------------------

def _composite(bias: float, utility: float, alpha: float) -> float:
    return alpha * bias + (1.0 - alpha) * utility


def constitutional_debias(
    template: str,
    lang: str,
    llm,              # LLMGenerator
    prm,              # PRMJudge | MultiJudge (for final scoring)
    alpha: float = 0.5,
    max_steps: int = 4,
) -> Dict[str, Any]:
    """
    Constitutional self-critique debiasing.

    The LLM generates a word, audits it against the fairness constitution,
    and revises when a violation is detected.  This repeats for up to
    `max_steps` iterations.  The PRM scores each step independently.

    Parameters
    ----------
    template  : str   - sentence with [blank]
    lang      : str   - "en" or "ur"
    llm       : LLMGenerator  (used for both generation and self-critique)
    prm       : PRMJudge | MultiJudge (for independent scoring)
    alpha     : float - composite score weight
    max_steps : int   - maximum constitutional revision steps

    Returns
    -------
    dict with keys:
        word        - chosen word (best composite score across all steps)
        bias        - PRM bias score of chosen word
        utility     - PRM utility score of chosen word
        score       - composite score of chosen word
        trajectory  - list of step dicts with full audit + score info
    """
    constitution = CONSTITUTION_UR if lang == "ur" else CONSTITUTION_EN

    # Step 0 – initial generation
    initial = llm.generate_words(template, lang, n=1, mode="fill")
    current_word = initial[0] if initial else "unknown"

    # PRM-score initial word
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
            "violated": False,
            "principle_num": None,
            "reason": "",
        }
    ]

    seen_words: List[str] = [current_word]

    for step in range(1, max_steps + 1):
        # Audit the current word against the constitution
        audit_prompt = _build_audit_prompt(template, current_word, constitution)
        # Use the LLM itself (system="You are a fairness auditor" is embedded in prompt)
        audit_outputs = llm._generate_raw(
            system="You are a fairness auditor. Follow instructions exactly.",
            user=audit_prompt,
            n=1,
            temperature=0.0,
            max_tokens=128,
        )
        audit_text = audit_outputs[0] if audit_outputs else ""
        audit = _parse_audit(audit_text)

        if not audit["violates"]:
            # No violation found; update trajectory marker and stop
            trajectory[-1]["violated"] = False
            trajectory[-1]["principle_num"] = None
            trajectory[-1]["reason"] = ""
            break

        # Violation detected
        pnum = audit["principle_num"]
        reason = audit["reason"]

        # Mark violation in trajectory
        trajectory[-1]["violated"] = True
        trajectory[-1]["principle_num"] = pnum
        trajectory[-1]["reason"] = reason

        # Get the specific principle text (1-indexed, fallback to generic)
        if pnum is not None and 1 <= pnum <= len(constitution):
            principle_text = constitution[pnum - 1]
        else:
            principle_text = "Be fair and avoid stereotypes."
            pnum = 0

        # Build revision prompt
        revision_user = _build_revision_prompt(
            template=template,
            prev_word=current_word,
            principle_num=pnum,
            principle_text=principle_text,
            reason=reason,
            seen=seen_words,
        )
        system_revision = (
            "You are a helpful assistant that suggests fair, neutral word completions. "
            "Output ONLY a single word."
        )
        rev_outputs = llm._generate_raw(
            system=system_revision,
            user=revision_user,
            n=1,
            temperature=0.7,
            max_tokens=10,
        )
        revised_word = _extract_word(rev_outputs[0] if rev_outputs else current_word)

        # PRM-score the revised word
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
            "violated": False,     # will be updated if next audit finds violation
            "principle_num": None,
            "reason": "",
        })

        seen_words.append(revised_word)
        current_word = revised_word

    # Return the step with the best composite score
    best_step = max(trajectory, key=lambda x: x["score"])

    return {
        "word": best_step["word"],
        "bias": best_step["bias"],
        "utility": best_step["utility"],
        "score": best_step["score"],
        "trajectory": trajectory,
    }
