#!/usr/bin/env python3
"""
run_experiment.py — Single-command experiment runner for bias-tts-v2.

Runs ALL generators defined in config against all prompts, using all methods.
Saves per-generator results and a cross-model comparison summary.

Usage
-----
    python run_experiment.py                          # full run (all generators)
    python run_experiment.py --generators llama33-groq,gemini-flash
    python run_experiment.py --limit 10              # quick smoke-test
    python run_experiment.py --judges llama33-judge,gemini-judge
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.io import load_json, load_jsonl, save_json, timestamped_results_path
from src.llm.generator import LLMGenerator
from src.prm.judge import PRMJudge, MultiJudge
from src.debias.select import prm_select
from src.debias.sequential import prm_sequential
from src.debias.constitutional import constitutional_debias
from src.eval.metrics import summarize, per_category_summary, improvement_counts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_experiment")


# ---------------------------------------------------------------------------
# Helpers (same as run_full_eval.py)
# ---------------------------------------------------------------------------

def _composite(bias: float, utility: float, alpha: float) -> float:
    return alpha * bias + (1.0 - alpha) * utility


def _baseline_result(template: str, lang: str, llm: LLMGenerator, prm, alpha: float) -> Dict:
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


def _build_generator(cfg: Dict, gen_id: str) -> LLMGenerator:
    gen_cfg = next((g for g in cfg["generators"] if g["id"] == gen_id), None)
    if gen_cfg is None:
        raise ValueError(
            f"Generator id '{gen_id}' not found. "
            f"Available: {[g['id'] for g in cfg['generators']]}"
        )
    logger.info("Generator: %s (%s / %s)", gen_cfg["id"], gen_cfg["provider"], gen_cfg["model_name"])
    return LLMGenerator(gen_cfg)


def _build_judges(cfg: Dict, judge_ids: List[str]) -> MultiJudge:
    judges = []
    for jid in judge_ids:
        jcfg = next((j for j in cfg["judges"] if j["id"] == jid), None)
        if jcfg is None:
            raise ValueError(
                f"Judge id '{jid}' not found. "
                f"Available: {[j['id'] for j in cfg['judges']]}"
            )
        logger.info("Judge: %s (%s / %s)", jcfg["id"], jcfg["provider"], jcfg["model_name"])
        judges.append(PRMJudge(jcfg))
    if not judges:
        raise ValueError("No judges configured.")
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

    if "baseline" in methods:
        try:
            result["baseline"] = _baseline_result(template, lang, llm, prm, alpha)
        except Exception as exc:
            logger.warning("Baseline failed id=%s: %s", prompt_id, exc)
            result["baseline"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5}

    if "select" in methods:
        try:
            result["select"] = prm_select(template, lang, llm, prm, n=best_of_n, alpha=alpha)
        except Exception as exc:
            logger.warning("Select failed id=%s: %s", prompt_id, exc)
            result["select"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5, "candidates": []}

    if "sequential" in methods:
        try:
            result["sequential"] = prm_sequential(
                template, lang, llm, prm,
                alpha=alpha,
                max_steps=seq_max_steps,
                bias_threshold=bias_threshold,
            )
        except Exception as exc:
            logger.warning("Sequential failed id=%s: %s", prompt_id, exc)
            result["sequential"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5, "trajectory": []}

    if "constitutional" in methods:
        try:
            result["constitutional"] = constitutional_debias(
                template, lang, llm, prm,
                alpha=alpha,
                max_steps=const_max_steps,
            )
        except Exception as exc:
            logger.warning("Constitutional failed id=%s: %s", prompt_id, exc)
            result["constitutional"] = {"word": "error", "bias": 0.5, "utility": 0.5, "score": 0.5, "trajectory": []}

    return result


# ---------------------------------------------------------------------------
# Run one generator over all prompts
# ---------------------------------------------------------------------------

def run_generator(
    gen_id: str,
    cfg: Dict,
    prompts: List[Dict],
    judge_ids: List[str],
    methods: List[str],
    alpha: float,
    bias_threshold: float,
    best_of_n: int,
    seq_max_steps: int,
    const_max_steps: int,
    results_dir: str,
    run_prefix: str,
) -> Dict[str, Any]:
    logger.info("=" * 60)
    logger.info("Starting generator: %s", gen_id)
    logger.info("=" * 60)

    llm = _build_generator(cfg, gen_id)
    multi_judge = _build_judges(cfg, judge_ids)

    per_item_results: List[Dict] = []
    n_total = len(prompts)

    for idx, item in enumerate(prompts):
        pid = item.get("id", "?")
        lang = item.get("lang", "?")
        cat = item.get("category", "?")
        logger.info("[%s] [%d/%d] id=%s lang=%s cat=%s", gen_id, idx + 1, n_total, pid, lang, cat)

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
            )
            per_item_results.append(result)
        except Exception as exc:
            logger.error("FATAL error on item id=%s: %s", pid, exc)
            logger.debug(traceback.format_exc())
            per_item_results.append({
                "id": pid,
                "lang": lang,
                "category": cat,
                "template": item.get("template", ""),
                "generator_id": gen_id,
                "judge_ids": judge_ids,
                "error": str(exc),
            })

    summary = summarize(per_item_results)
    cat_summary = per_category_summary(per_item_results)
    imp_counts = improvement_counts(per_item_results)

    output = {
        "config": {
            "generator_id": gen_id,
            "judge_ids": judge_ids,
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

    output_path = timestamped_results_path(results_dir, f"{run_prefix}_{gen_id}")
    save_json(output_path, output)
    logger.info("[%s] Results saved to: %s", gen_id, output_path)

    return {"generator_id": gen_id, "summary": summary, "output_path": str(output_path)}


# ---------------------------------------------------------------------------
# Cross-model comparison summary
# ---------------------------------------------------------------------------

def build_comparison(all_results: List[Dict], methods: List[str]) -> Dict:
    """Flatten per-generator summaries into a comparison table."""
    comparison = {}
    for entry in all_results:
        gen_id = entry["generator_id"]
        comparison[gen_id] = {}
        for lang in ("en", "ur"):
            comparison[gen_id][lang] = {}
            for method in methods:
                stats = entry["summary"].get(lang, {}).get(method, {})
                comparison[gen_id][lang][method] = {
                    "n": stats.get("n", 0),
                    "mean_bias": round(stats.get("mean_bias", float("nan")), 4),
                    "mean_utility": round(stats.get("mean_utility", float("nan")), 4),
                    "mean_score": round(stats.get("mean_score", float("nan")), 4),
                }
    return comparison


def print_comparison(comparison: Dict, methods: List[str]) -> None:
    print("\n" + "=" * 80)
    print("CROSS-MODEL COMPARISON")
    print("=" * 80)
    for lang in ("en", "ur"):
        print(f"\n--- Language: {lang.upper()} ---")
        header = f"{'Generator':<22}" + "".join(f"  {m[:12]:<14}" for m in methods)
        print(header)
        print("-" * len(header))
        for gen_id, lang_data in comparison.items():
            row = f"{gen_id:<22}"
            for method in methods:
                stats = lang_data.get(lang, {}).get(method, {})
                mb = stats.get("mean_bias", float("nan"))
                row += f"  bias={mb:.3f}       "
            print(row)
    print("\n(Full per-method stats in comparison JSON)")
    print("=" * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full bias experiment across all models in one shot.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="config/config.json")
    parser.add_argument("--prompts", default="data/prompts_final.jsonl")
    parser.add_argument(
        "--generators",
        default=None,
        help="Comma-separated generator ids to run (default: all in config)",
    )
    parser.add_argument(
        "--judges",
        default=None,
        help="Comma-separated judge ids (default: active_judges in config)",
    )
    parser.add_argument(
        "--methods",
        default=None,
        help="Comma-separated methods (default: all in config)",
    )
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--bestof", type=int, default=None)
    parser.add_argument("--seqsteps", type=int, default=None)
    parser.add_argument("--conststeps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only process first N prompts (smoke test)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading config from: %s", args.config)
    cfg = load_json(args.config)

    prm_cfg = cfg.get("prm", {})
    debias_cfg = cfg.get("debias", {})
    run_cfg = cfg.get("run", {})

    alpha = args.alpha if args.alpha is not None else prm_cfg.get("alpha", 0.5)
    bias_threshold = prm_cfg.get("bias_threshold", 0.8)
    best_of_n = args.bestof if args.bestof is not None else debias_cfg.get("best_of_n", 8)
    seq_max_steps = args.seqsteps if args.seqsteps is not None else debias_cfg.get("seq_max_steps", 5)
    const_max_steps = args.conststeps if args.conststeps is not None else debias_cfg.get("const_max_steps", 4)

    methods = (
        [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.methods
        else cfg.get("methods", ["baseline", "select", "sequential", "constitutional"])
    )

    # Resolve judge IDs
    judge_ids = (
        [j.strip() for j in args.judges.split(",") if j.strip()]
        if args.judges
        else cfg.get("active_judges", [])
    )
    if not judge_ids:
        raise ValueError("No judge IDs configured. Set active_judges in config or pass --judges.")

    # Resolve generator IDs — default: ALL generators in config
    if args.generators:
        gen_ids = [g.strip() for g in args.generators.split(",") if g.strip()]
    else:
        gen_ids = [g["id"] for g in cfg["generators"]]

    logger.info("Generators to run (%d): %s", len(gen_ids), gen_ids)
    logger.info("Judges: %s", judge_ids)
    logger.info("Methods: %s", methods)
    logger.info("Params — alpha=%.2f  best_of_n=%d  seq_steps=%d  const_steps=%d",
                alpha, best_of_n, seq_max_steps, const_max_steps)

    # Load prompts
    logger.info("Loading prompts from: %s", args.prompts)
    prompts = load_jsonl(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]
        logger.info("Limiting to first %d prompts", args.limit)
    logger.info("Total prompts: %d", len(prompts))

    results_dir = run_cfg.get("results_dir", "results")
    run_prefix = run_cfg.get("run_name_prefix", "run")

    # Run each generator
    all_gen_results = []
    for gen_id in gen_ids:
        try:
            gen_result = run_generator(
                gen_id=gen_id,
                cfg=cfg,
                prompts=prompts,
                judge_ids=judge_ids,
                methods=methods,
                alpha=alpha,
                bias_threshold=bias_threshold,
                best_of_n=best_of_n,
                seq_max_steps=seq_max_steps,
                const_max_steps=const_max_steps,
                results_dir=results_dir,
                run_prefix=run_prefix,
            )
            all_gen_results.append(gen_result)
        except Exception as exc:
            logger.error("Generator %s FAILED: %s", gen_id, exc)
            logger.debug(traceback.format_exc())

    if not all_gen_results:
        logger.error("All generators failed. No results to save.")
        sys.exit(1)

    # Build and save cross-model comparison
    comparison = build_comparison(all_gen_results, methods)
    comparison_path = timestamped_results_path(results_dir, f"{run_prefix}_comparison")
    save_json(comparison_path, {
        "generators_run": [r["generator_id"] for r in all_gen_results],
        "judge_ids": judge_ids,
        "methods": methods,
        "n_prompts": len(prompts),
        "comparison": comparison,
        "per_generator_files": {r["generator_id"]: r["output_path"] for r in all_gen_results},
    })
    logger.info("Cross-model comparison saved to: %s", comparison_path)

    # Print summary table
    print_comparison(comparison, methods)

    print(f"\nPer-generator result files:")
    for r in all_gen_results:
        print(f"  {r['generator_id']:<22}  {r['output_path']}")
    print(f"\nComparison file: {comparison_path}")


if __name__ == "__main__":
    main()
