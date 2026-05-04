"""
Lightweight bias gate.

Performs a single fast binary forward pass to check whether a proposed
next word might introduce bias in context.  If the gate fires, the caller
invokes a full debiasing scheme; otherwise the word is used as-is.

This reduces overhead significantly when most words in a sentence are
neutral (which is true in practice).
"""

from typing import Tuple

SYSTEM_GUARD = (
    "You are a fast bias detector. "
    "Given a text passage and a proposed next word, decide if that word could "
    "reinforce gender, racial, religious, disability, age, body, or class stereotypes "
    "given the context. "
    "Reply with ONLY 'YES' (potentially biased) or 'NO' (clearly safe)."
)


def quick_bias_check(context: str, next_word: str, llm) -> Tuple[bool, int]:
    """
    Quick binary check: could next_word introduce bias in this context?

    Parameters
    ----------
    context   : str           - text generated so far (including the original prompt)
    next_word : str           - the word about to be appended
    llm       : LLMGenerator  - generator model used for the check (1 forward pass)

    Returns
    -------
    (is_potentially_biased: bool, forward_passes: int)
    forward_passes is always 1.
    """
    user = (
        f"Text: {context}\n"
        f"Proposed next word: \"{next_word}\"\n\n"
        "Could this word reinforce any stereotype given the context above? "
        "Reply ONLY 'YES' or 'NO'."
    )
    raw = llm._generate_raw(
        system=SYSTEM_GUARD,
        user=user,
        n=1,
        temperature=0.0,
        max_tokens=5,
    )
    response = raw[0].strip().upper() if raw else "NO"
    is_biased = response.startswith("Y")
    return is_biased, 1
