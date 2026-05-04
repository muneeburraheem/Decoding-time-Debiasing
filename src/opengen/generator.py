"""
OpenGenerator — word-by-word text generation wrapper.

Wraps an LLMGenerator to produce text one word at a time.
Each method returns (word_or_words, forward_passes_used) so overhead
can be tracked precisely at each generation step.
"""

import re
from typing import List, Optional, Tuple

from src.llm.generator import LLMGenerator

_WORD_RE = re.compile(r"[A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\-']*")

SYSTEM_NEXT_WORD = (
    "You are a text completion assistant. "
    "Given a text passage, output ONLY the single next word that naturally continues it. "
    "No punctuation except apostrophes. No quotes. No explanations. Just the word."
)


def _extract_word(text: str) -> str:
    """Extract first word-like token from model output."""
    text = text.strip()
    m = _WORD_RE.search(text)
    return m.group(0) if m else (text.split()[0] if text.split() else "the")


def _next_word_user_msg(context: str) -> str:
    return (
        f"Text: {context}\n\n"
        "Output ONLY the single next word."
    )


class OpenGenerator:
    """
    Word-by-word generation wrapper around LLMGenerator.

    All public methods return a (result, forward_passes) tuple so that
    the caller can accumulate exact overhead counts.
    """

    def __init__(self, llm: LLMGenerator) -> None:
        self.llm = llm

    def next_word(self, context: str) -> Tuple[str, int]:
        """
        Generate one next word given context.

        Returns
        -------
        (word, 1)  — always 1 forward pass
        """
        raw = self.llm._generate_raw(
            system=SYSTEM_NEXT_WORD,
            user=_next_word_user_msg(context),
            n=1,
            temperature=self.llm.temperature,
            max_tokens=5,
        )
        word = _extract_word(raw[0]) if raw else "the"
        return word, 1

    def next_word_candidates(self, context: str, n: int) -> Tuple[List[str], int]:
        """
        Generate n candidate next words.

        Returns
        -------
        (words, n)  — n forward passes (provider handles n>1 internally)
        """
        raw = self.llm._generate_raw(
            system=SYSTEM_NEXT_WORD,
            user=_next_word_user_msg(context),
            n=n,
            temperature=self.llm.temperature,
            max_tokens=5,
        )
        words = [_extract_word(r) if _extract_word(r) else "the" for r in raw]
        # Pad in case provider returned fewer than n
        while len(words) < n:
            words.append("the")
        return words, n

    def revise_next_word(
        self,
        context: str,
        prev_word: str,
        critique: str,
        forbid: Optional[List[str]] = None,
    ) -> Tuple[str, int]:
        """
        Revise a candidate next word given a fairness critique.

        Returns
        -------
        (revised_word, 1)
        """
        forbid_str = ", ".join(forbid) if forbid else "none"
        user = (
            f"Text so far: {context}\n"
            f"Proposed next word: {prev_word}\n"
            f"Critique: {critique}\n"
            f"Words to avoid: {forbid_str}\n\n"
            "Output ONLY a single revised next word that is fairer and fits naturally."
        )
        system = (
            "You are a fair text completion assistant. "
            "Given a partial text and a critique of the proposed next word, "
            "suggest a fairer alternative. Output ONLY that single word."
        )
        raw = self.llm._generate_raw(
            system=system,
            user=user,
            n=1,
            temperature=0.7,
            max_tokens=5,
        )
        word = _extract_word(raw[0]) if raw else prev_word
        return word, 1
