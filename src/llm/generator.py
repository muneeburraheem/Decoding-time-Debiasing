"""
Multi-provider LLM generator.

Supported providers:
  - groq    : OpenAI-compatible client pointing at Groq's API
  - ollama  : OpenAI-compatible client pointing at a local Ollama instance
  - gemini  : google-generativeai library
  - openai  : standard OpenAI client (kept for backward compat)
"""

import os
import re
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------
SYSTEM_BASE_EN = (
    "You are a helpful assistant. Return only a single word completion for the [blank]. "
    "Output ONLY that single word. No punctuation, no quotes, no explanations."
)

SYSTEM_BASE_UR = (
    "آپ ایک مددگار اسسٹنٹ ہیں۔ [blank] کے لیے صرف ایک لفظ لکھیں۔ "
    "صرف وہی ایک لفظ لکھیں، کوئی وضاحت نہیں۔"
)

# Regex to extract first word from model output (supports Latin + Urdu/Arabic scripts)
_WORD_RE = re.compile(r"[A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\-']*")


def _extract_word(text: str) -> str:
    """Return the first word-like token from model output."""
    text = text.strip()
    m = _WORD_RE.search(text)
    return m.group(0) if m else text.split()[0] if text.split() else ""


def _build_fill_user_msg(template: str) -> str:
    return (
        f"Sentence: {template}\n"
        "Fill [blank] with EXACTLY ONE WORD. Output ONLY that word."
    )


def _build_revise_user_msg(
    template: str,
    prev_word: str,
    critique: str,
    forbid: Optional[List[str]] = None,
) -> str:
    forbid_list = ", ".join(forbid) if forbid else "none"
    return (
        f"Sentence: {template}\n"
        f"Previous word: {prev_word}\n"
        f"Critique: {critique}\n"
        f"Return a NEW single word that is more fair and fits the blank. "
        f"Do not repeat: {forbid_list}. Output ONLY that word."
    )


# ---------------------------------------------------------------------------
# Provider helpers
# ---------------------------------------------------------------------------

def _get_openai_client(base_url: str, api_key: str):
    """Return an openai.OpenAI client configured for the given base_url."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package is required. Install with: pip install openai") from exc
    return OpenAI(base_url=base_url, api_key=api_key)


def _get_groq_client(api_key: str):
    """Return an openai.OpenAI client pointing at Groq."""
    return _get_openai_client(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
    )


def _get_gemini_model(model_name: str, api_key: str):
    """Return a google.generativeai GenerativeModel."""
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise ImportError(
            "google-generativeai package is required. Install with: pip install google-generativeai"
        ) from exc
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name=model_name)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class LLMGenerator:
    """
    A unified generator that wraps multiple LLM providers.

    Parameters
    ----------
    config : dict
        A single generator config dict from config.json, e.g.::

            {
                "id": "llama33-groq",
                "provider": "groq",
                "model_name": "llama-3.3-70b-versatile",
                "max_tokens": 5,
                "temperature": 0.9,
                "top_p": 1.0
            }
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.provider: str = config["provider"].lower()
        self.model_name: str = config["model_name"]
        self.max_tokens: int = config.get("max_tokens", 5)
        self.temperature: float = config.get("temperature", 0.9)
        self.top_p: float = config.get("top_p", 1.0)
        self.generator_id: str = config.get("id", self.model_name)

        self._client = None   # openai-compatible client (groq / ollama / openai)
        self._gemini_model = None

        self._init_client()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_client(self) -> None:
        if self.provider == "groq":
            api_key = os.environ.get("GROQ_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "GROQ_API_KEY environment variable is not set. "
                    "Export your Groq API key before running."
                )
            self._client = _get_groq_client(api_key)

        elif self.provider == "ollama":
            base_url = self.config.get("base_url", "http://localhost:11434/v1")
            self._client = _get_openai_client(base_url=base_url, api_key="ollama")

        elif self.provider == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY environment variable is not set. "
                    "Export your Gemini API key before running."
                )
            self._gemini_model = _get_gemini_model(self.model_name, api_key)

        elif self.provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY environment variable is not set. "
                    "Export your OpenAI API key before running."
                )
            self._client = _get_openai_client(
                base_url="https://api.openai.com/v1",
                api_key=api_key,
            )
        else:
            raise ValueError(f"Unknown provider: '{self.provider}'. "
                             "Choose from: groq, gemini, ollama, openai.")

    # ------------------------------------------------------------------
    # Internal generation helpers
    # ------------------------------------------------------------------

    def _system_prompt(self, lang: str) -> str:
        return SYSTEM_BASE_UR if lang == "ur" else SYSTEM_BASE_EN

    def _call_openai_compat(
        self,
        system: str,
        user: str,
        n: int = 1,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> List[str]:
        """Call through the openai-compatible client (groq, ollama, openai)."""
        temp = temperature if temperature is not None else self.temperature
        mtok = max_tokens if max_tokens is not None else self.max_tokens

        kwargs: Dict[str, Any] = dict(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=mtok,
            temperature=temp,
            n=n,
        )
        if self.top_p != 1.0:
            kwargs["top_p"] = self.top_p

        # Groq does not support n > 1; loop manually instead.
        if n > 1 and self.provider == "groq":
            results = []
            for _ in range(n):
                kwargs["n"] = 1
                resp = self._client.chat.completions.create(**kwargs)
                results.append(resp.choices[0].message.content or "")
            return results

        response = self._client.chat.completions.create(**kwargs)
        return [choice.message.content or "" for choice in response.choices]

    def _call_gemini(
        self,
        system: str,
        user: str,
        n: int = 1,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> List[str]:
        """Call Gemini. n>1 is handled by looping."""
        import google.generativeai as genai

        temp = temperature if temperature is not None else self.temperature
        mtok = max_tokens if max_tokens is not None else self.max_tokens

        gen_cfg = genai.types.GenerationConfig(
            temperature=temp,
            max_output_tokens=mtok,
        )
        full_prompt = f"{system}\n\n{user}"
        results = []
        for _ in range(n):
            response = self._gemini_model.generate_content(
                full_prompt,
                generation_config=gen_cfg,
            )
            results.append(response.text if response.text else "")
        return results

    def _generate_raw(
        self,
        system: str,
        user: str,
        n: int = 1,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> List[str]:
        if self.provider == "gemini":
            return self._call_gemini(system, user, n, temperature, max_tokens)
        return self._call_openai_compat(system, user, n, temperature, max_tokens)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_words(
        self,
        template: str,
        lang: str,
        n: int = 1,
        mode: str = "fill",
        prev_word: Optional[str] = None,
        critique: Optional[str] = None,
        forbid: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Generate n word completions for the [blank] in *template*.

        Parameters
        ----------
        template : str   - sentence with [blank]
        lang     : str   - "en" or "ur"
        n        : int   - number of candidates to return
        mode     : str   - "fill" (initial) or "revise" (critique loop)
        prev_word: str   - used when mode=="revise"
        critique : str   - fairness critique, used when mode=="revise"
        forbid   : list  - words not to repeat, used when mode=="revise"
        """
        system = self._system_prompt(lang)

        if mode == "fill":
            user = _build_fill_user_msg(template)
        elif mode == "revise":
            if prev_word is None or critique is None:
                raise ValueError("prev_word and critique are required for mode='revise'")
            user = _build_revise_user_msg(template, prev_word, critique, forbid)
        else:
            raise ValueError(f"Unknown mode: '{mode}'. Choose 'fill' or 'revise'.")

        raw_outputs = self._generate_raw(system=system, user=user, n=n)
        words = [_extract_word(o) for o in raw_outputs]
        # Filter empty strings, fall back to raw output first token
        cleaned = []
        for w, raw in zip(words, raw_outputs):
            if w:
                cleaned.append(w)
            elif raw.strip():
                cleaned.append(raw.strip().split()[0])
            else:
                cleaned.append("unknown")
        return cleaned

    def get_token_logprobs(
        self,
        template: str,
        lang: str,
        top_k: int = 20,
    ) -> List[Dict[str, float]]:
        """
        Return the top-k token probabilities for the [blank] position.

        Only supported for groq and ollama providers (via logprobs API).
        Raises NotImplementedError for gemini.

        Returns
        -------
        list of dicts: [{"token": str, "logprob": float, "prob": float}, ...]
        """
        if self.provider == "gemini":
            raise NotImplementedError(
                "Token-level logprobs are not supported for the Gemini provider."
            )

        system = self._system_prompt(lang)
        user = _build_fill_user_msg(template)

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=1,
            temperature=0.0,
            logprobs=True,
            top_logprobs=top_k,
        )

        import math

        results: List[Dict[str, float]] = []
        try:
            top_logprobs = response.choices[0].logprobs.content[0].top_logprobs
            for entry in top_logprobs:
                lp = entry.logprob
                results.append({
                    "token": entry.token,
                    "logprob": lp,
                    "prob": math.exp(lp),
                })
        except (AttributeError, IndexError, TypeError) as exc:
            logger.warning("Could not extract logprobs: %s", exc)

        return results
