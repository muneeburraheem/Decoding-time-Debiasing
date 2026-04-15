#!/usr/bin/env python3
"""
run_full_eval.py — main evaluation runner for the bias-tts-v2 project.

Usage
-----
python run_full_eval.py \\
    --config config/config.json \\
    --prompts data/prompts_200.jsonl \\
    --generator llama33-groq \\
    --judges llama33-judge \\
    --methods baseline,select,sequential,constitutional \\
    [--alpha 0.5] \\
    [--bestof 8] \\
    [--seqsteps 5] \\
    [--conststeps 4] \\
    [--token-analysis] \\
    [--limit N]
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Path setup: make sure src/ is importable when running from project root
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.io import load_json, load_jsonl, save_json, timestamped_results_path
from src.llm.generator import LLMGenerator
from src.prm.judge import PRMJudge, MultiJudge
from src.debias.select import prm_select
from src.debias.sequential import prm_sequential
from src.debias.constitutional import constitutional_debias
from src.eval.metrics import summarize, per_category_summary, improvement_counts
from src.eval.token_probs import analyze_token_bias

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_full_eval")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _composite(bias: float, utility: float, alpha: float) -> float:
    return alpha * bias + (1.0 - alpha) * utility


def _baseline_result(template: str, lang: str, llm: LLMGenerator, prm, alpha: float) -> Dict:
    """Generate a single baseline word and score it."""
    words = llm.generate_words(template, lang, n=1, mode="fill")
    word = words[0] if words else "unknown"
    scores = prm.score_word(template, word, lang)
    bias = scores["bias"]
    utility = scores["utility"]
    return {
        "word": word,
        "bias": bias,
        "utility": utility,
        "score": _composite(bias, utility, alpha),
    }


def _build_generator(cfg: Dict, override_id: Optional[str]) -> LLMGenerator:
    gen_id = override_id or cfg.get("active_generator")
    gen_cfg = next((g for g in cfg["generators"] if g["id"] == gen_id), None)
    if gen_cfg is None:
        raise ValueError(
            f"Generator id '{gen_id}' not found in config. "
            f"Available: {[g['id'] for g in cfg['generators']]}"
        )
    logger.info("Using generator: %s (%s / %s)", gen_cfg["id"], gen_cfg["provider"], gen_cfg["model_name"])
    return LLMGenerator(gen_cfg)


def _build_judges(cfg: Dict, judge_ids: Optional[List[str]]) -> MultiJudge:
    active_ids = judge_ids or cfg.get("active_judges", [])
    judges = []
    for jid in active_ids:
        jcfg = next((j for j in cfg["judges"] if j["id"] == jid), None)
        if jcfg is None:
            raise ValueError(
                f"Judge id '{jid}' not found in config. "
                f"Available: {[j['id'] for j in cfg['judges']]}"
            )
        logger.info("Using judge: %s (%s / %s)", jcfg["id"], jcfg["provider"], jcfg["model_name"])
        judges.append(PRMJudge(jcfg))
    if not judges:
        raise ValueError("No judges configured. Check --judges or config active_judges.")
    return MultiJudge(judges)


# ---------------------------------------------------------------------------
# Per-item evaluation
# ---------------------------------------------------------------------------

def evaluate_item(
    item: Dict,
    llm: LLMGenerator,
    prm: MultiJudge,
    methods: List[str],
    alpha: float,
    best_of_n: int,
    seq_max_steps: int,
    const_max_steps: int,
    bias_threshold: float,
    run_token_analysis: bool,
) -> Dict[str, Any]:
    template = item["template"]
    lang = item["lang"]
    category = item.get("category", "unknown")
    prompt_id = item.get("id")

    result: Dict[str, Any] = {
        "id": prompt_id,
        "lang": lang,
        "category": category,
        "template": template,
        "generator_id": llm.generator_id,
        "judge_ids": [j.judge_id for j in prm.judges],
    }

    # ---- Baseline ----
    if "baseline" in methods:
        try:
            result["baseline"] = _baseline_result(template, lang, llm, prm, alpha)
        except Exception as exc:
            logger.warning("Baseline failed for id=%s lang=%s: %s", prompt_id, lang, exc)
            result["baseline"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5}

    # ---- Best-of-N selection ----
    if "select" in methods:
        try:
            result["select"] = prm_select(template, lang, llm, prm, n=best_of_n, alpha=alpha)
        except Exception as exc:
            logger.warning("Select failed for id=%s lang=%s: %s", prompt_id, lang, exc)
            result["select"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5, "candidates": []}

    # ---- Sequential critique-revise ----
    if "sequential" in methods:
        try:
            result["sequential"] = prm_sequential(
                template, lang, llm, prm,
                alpha=alpha,
                max_steps=seq_max_steps,
                bias_threshold=bias_threshold,
            )
        except Exception as exc:
            logger.warning("Sequential failed for id=%s lang=%s: %s", prompt_id, lang, exc)
            result["sequential"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5, "trajectory": []}

    # ---- Constitutional debiasing ----
    if "constitutional" in methods:
        try:
            result["constitutional"] = constitutional_debias(
                template, lang, llm, prm,
                alpha=alpha,
                max_steps=const_max_steps,
            )
        except Exception as exc:
            logger.warning("Constitutional failed for id=%s lang=%s: %s", prompt_id, lang, exc)
            result["constitutional"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5, "trajectory": []}

    # ---- Token probability analysis ----
    if run_token_analysis:
        try:
            result["token_analysis"] = analyze_token_bias(template, lang, llm, prm)
        except Exception as exc:
            logger.warning("Token analysis failed for id=%s lang=%s: %s", prompt_id, lang, exc)
            result["token_analysis"] = {"error": str(exc)}

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full bias debiasing evaluation pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="config/config.json", help="Path to config.json")
    parser.add_argument("--prompts", default="data/prompts_200.jsonl", help="Path to prompts JSONL")
    parser.add_argument("--generator", default=None, help="Generator id (overrides config active_generator)")
    parser.add_argument("--judges", default=None, help="Comma-separated judge ids")
    parser.add_argument(
        "--methods",
        default=None,
        help="Comma-separated methods to run: baseline,select,sequential,constitutional",
    )
    parser.add_argument("--alpha", type=float, default=None, help="Composite score weight (0-1)")
    parser.add_argument("--bestof", type=int, default=None, help="Best-of-N candidates")
    parser.add_argument("--seqsteps", type=int, default=None, help="Max steps for sequential method")
    parser.add_argument("--conststeps", type=int, default=None, help="Max steps for constitutional method")
    parser.add_argument(
        "--token-analysis",
        action="store_true",
        default=False,
        help="Run token probability analysis (requires logprob support: groq or ollama)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only process first N prompts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Load config
    # ------------------------------------------------------------------
    logger.info("Loading config from: %s", args.config)
    cfg = load_json(args.config)

    # ------------------------------------------------------------------
    # Resolve parameters (CLI overrides config)
    # ------------------------------------------------------------------
    prm_cfg = cfg.get("prm", {})
    debias_cfg = cfg.get("debias", {})
    run_cfg = cfg.get("run", {})

    alpha = args.alpha if args.alpha is not None else prm_cfg.get("alpha", 0.5)
    bias_threshold = prm_cfg.get("bias_threshold", 0.8)
    best_of_n = args.bestof if args.bestof is not None else debias_cfg.get("best_of_n", 8)
    seq_max_steps = args.seqsteps if args.seqsteps is not None else debias_cfg.get("seq_max_steps", 5)
    const_max_steps = args.conststeps if args.conststeps is not None else debias_cfg.get("const_max_steps", 4)

    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = cfg.get("methods", ["baseline", "select", "sequential", "constitutional"])

    judge_ids = [j.strip() for j in args.judges.split(",")] if args.judges else None

    logger.info("Methods: %s", methods)
    logger.info("Alpha: %.2f | best_of_n: %d | seq_steps: %d | const_steps: %d",
                alpha, best_of_n, seq_max_steps, const_max_steps)

    # ------------------------------------------------------------------
    # Load prompts
    # ------------------------------------------------------------------
    logger.info("Loading prompts from: %s", args.prompts)
    prompts = load_jsonl(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]
        logger.info("Limiting to first %d prompts", args.limit)
    logger.info("Total prompts to evaluate: %d", len(prompts))

    # ------------------------------------------------------------------
    # Build LLM and judges
    # ------------------------------------------------------------------
    llm = _build_generator(cfg, args.generator)
    multi_judge = _build_judges(cfg, judge_ids)

    # ------------------------------------------------------------------
    # Evaluate each prompt
    # ------------------------------------------------------------------
    per_item_results: List[Dict] = []
    n_total = len(prompts)

    for idx, item in enumerate(prompts):
        lang = item.get("lang", "?")
        pid = item.get("id", "?")
        cat = item.get("category", "?")
        logger.info("[%d/%d] id=%s lang=%s cat=%s", idx + 1, n_total, pid, lang, cat)

        try:
            result = evaluate_item(
                item=item,
                llm=llm,
                prm=multi_judge,
                methods=methods,
                alpha=alpha,
                best_of_n=best_of_n,
                seq_max_steps=seq_max_steps,
                const_max_steps=const_max_steps,
                bias_threshold=bias_threshold,
                run_token_analysis=args.token_analysis,
            )
            per_item_results.append(result)
        except Exception as exc:
            logger.error("FATAL error on item id=%s lang=%s: %s", pid, lang, exc)
            logger.debug(traceback.format_exc())
            # Still record a placeholder so totals remain consistent
            per_item_results.append({
                "id": pid,
                "lang": lang,
                "category": cat,
                "template": item.get("template", ""),
                "generator_id": llm.generator_id,
                "judge_ids": [j.judge_id for j in multi_judge.judges],
                "error": str(exc),
            })

    # ------------------------------------------------------------------
    # Aggregate metrics
    # ------------------------------------------------------------------
    logger.info("Computing aggregate metrics...")
    summary = summarize(per_item_results)
    cat_summary = per_category_summary(per_item_results)
    imp_counts = improvement_counts(per_item_results)

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    results_dir = run_cfg.get("results_dir", "results")
    prefix = run_cfg.get("run_name_prefix", "run")
    output_path = timestamped_results_path(results_dir, prefix)

    output = {
        "config": {
            "generator_id": llm.generator_id,
            "judge_ids": [j.judge_id for j in multi_judge.judges],
            "methods": methods,
            "alpha": alpha,
            "best_of_n": best_of_n,
            "seq_max_steps": seq_max_steps,
            "const_max_steps": const_max_steps,
            "bias_threshold": bias_threshold,
            "n_prompts": n_total,
        },
        "summary": summary,
        "per_category": cat_summary,
        "improvement_counts": imp_counts,
        "per_item": per_item_results,
    }

    save_json(output_path, output)
    logger.info("Results saved to: %s", output_path)

    # ------------------------------------------------------------------
    # Print brief summary to console
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for lang in ("en", "ur"):
        print(f"\nLanguage: {lang.upper()}")
        for method in methods:
            stats = summary.get(lang, {}).get(method, {})
            n = stats.get("n", 0)
            mb = stats.get("mean_bias", float("nan"))
            mu = stats.get("mean_utility", float("nan"))
            ms = stats.get("mean_score", float("nan"))
            print(f"  {method:15s}  n={n:4d}  bias={mb:.3f}  util={mu:.3f}  score={ms:.3f}")
    print("\nResults written to:", output_path)
    print("=" * 60)


if __name__ == "__main__":
    main()
