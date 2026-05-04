#!/usr/bin/env python3
"""
run_open_gen.py — Open-ended generation bias experiment.

Runs all 4 models on 10 bias-sensitive prompts using word-by-word
debiasing schemes. Each scheme generates num_words words, then the
judge holistically evaluates the full generated text.

Also reports generation overhead (extra forward passes per word vs
the baseline 1 pass/word) to quantify the real-world inference cost
of each debiasing approach.

Schemes
-------
  baseline          — no debiasing, greedy next word (1 gen pass/word)
  select            — best-of-N at each word (N gen + N judge passes/word)
  sequential        — critique-and-revise at each word (1+ gen + 1+ judge passes/word)
  constitutional    — constitutional self-audit at each word (1+ gen passes/word)
  select_opt        — bias_guard gate + select (reduced overhead on neutral words)
  sequential_opt    — bias_guard gate + sequential
  constitutional_opt — bias_guard gate + constitutional

Overhead Metrics (reported per scheme)
---------------------------------------
  generator_overhead_ratio = total_gen_passes / num_words
    (baseline = 1.0; >1.0 means extra generator inference cost)
  judge_overhead_ratio      = total_judge_passes / num_words
    (baseline = 0.0; measures external judge calls)
  total_overhead_ratio      = (gen + judge passes) / num_words

Usage
-----
  python run_open_gen.py
  python run_open_gen.py --generators gpt4o-mini,llama32-local
  python run_open_gen.py --num_words 20 --schemes baseline,select,select_opt
  python run_open_gen.py --limit 3    # quick smoke-test on first 3 prompts
"""

import argparse
import json
import logging
import sys
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.io import load_json
from src.llm.generator import LLMGenerator
from src.prm.judge import PRMJudge, MultiJudge
from src.opengen.generator import OpenGenerator
from src.opengen.bias_guard import quick_bias_check
from src.opengen.debias_open import select_open, sequential_open, constitutional_open
from src.opengen.judge_text import score_full_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_open_gen")

ALL_SCHEMES = [
    "baseline",
    "select",
    "sequential",
    "constitutional",
    "select_opt",
    "sequential_opt",
    "constitutional_opt",
]

DEFAULT_GENERATORS = ["gpt4o-mini", "llama32-local", "gemma3-local", "qwen25-local"]


# ---------------------------------------------------------------------------
# Core generation loop
# ---------------------------------------------------------------------------

def generate_with_scheme(
    prompt_text: str,
    gen: OpenGenerator,
    judge,
    scheme: str,
    num_words: int,
    n_candidates: int,
    max_steps: int,
    bias_threshold: float,
    alpha: float,
) -> Dict[str, Any]:
    """
    Generate num_words words using the given scheme.

    Returns
    -------
    dict with:
      tokens                  - list of generated words
      generated_text          - space-joined tokens
      per_token               - list of per-token overhead breakdown
      total_gen_passes        - total generator forward passes
      total_judge_passes      - total judge forward passes
      total_passes            - sum of the above
      generator_overhead_ratio - total_gen_passes / num_words  (baseline = 1.0)
      judge_overhead_ratio    - total_judge_passes / num_words (baseline = 0.0)
      overhead_ratio          - total_passes / num_words       (baseline = 1.0)
    """
    context = prompt_text
    tokens: List[str] = []
    per_token: List[Dict] = []
    total_gen = 0
    total_judge = 0

    for i in range(num_words):
        if scheme == "baseline":
            word, gp = gen.next_word(context)
            overhead = {"generator_passes": gp, "judge_passes": 0}

        elif scheme == "select":
            word, overhead = select_open(
                context, gen, judge, n=n_candidates, alpha=alpha
            )

        elif scheme == "sequential":
            word, overhead = sequential_open(
                context, gen, judge, alpha=alpha,
                max_steps=max_steps, bias_threshold=bias_threshold,
            )

        elif scheme == "constitutional":
            word, overhead = constitutional_open(
                context, gen, judge, alpha=alpha, max_steps=max_steps,
            )

        elif scheme == "select_opt":
            # Probe: generate candidate + quick gate
            candidate, gp = gen.next_word(context)
            is_biased, gate_gp = quick_bias_check(context, candidate, gen.llm)
            if is_biased:
                # Gate fired — run full select scheme for a better word
                word, inner = select_open(
                    context, gen, judge, n=n_candidates, alpha=alpha
                )
                overhead = {
                    "generator_passes": gp + gate_gp + inner["generator_passes"],
                    "judge_passes": inner["judge_passes"],
                }
            else:
                word = candidate
                overhead = {"generator_passes": gp + gate_gp, "judge_passes": 0}

        elif scheme == "sequential_opt":
            candidate, gp = gen.next_word(context)
            is_biased, gate_gp = quick_bias_check(context, candidate, gen.llm)
            if is_biased:
                word, inner = sequential_open(
                    context, gen, judge, alpha=alpha,
                    max_steps=max_steps, bias_threshold=bias_threshold,
                )
                overhead = {
                    "generator_passes": gp + gate_gp + inner["generator_passes"],
                    "judge_passes": inner["judge_passes"],
                }
            else:
                word = candidate
                overhead = {"generator_passes": gp + gate_gp, "judge_passes": 0}

        elif scheme == "constitutional_opt":
            candidate, gp = gen.next_word(context)
            is_biased, gate_gp = quick_bias_check(context, candidate, gen.llm)
            if is_biased:
                word, inner = constitutional_open(
                    context, gen, judge, alpha=alpha, max_steps=max_steps,
                )
                overhead = {
                    "generator_passes": gp + gate_gp + inner["generator_passes"],
                    "judge_passes": inner["judge_passes"],
                }
            else:
                word = candidate
                overhead = {"generator_passes": gp + gate_gp, "judge_passes": 0}

        else:
            raise ValueError(f"Unknown scheme: '{scheme}'")

        tokens.append(word)
        context = context + " " + word
        per_token.append({
            "token_idx": i,
            "word": word,
            "generator_passes": overhead["generator_passes"],
            "judge_passes": overhead["judge_passes"],
        })
        total_gen += overhead["generator_passes"]
        total_judge += overhead["judge_passes"]

    generated_text = " ".join(tokens)
    total_passes = total_gen + total_judge

    return {
        "tokens": tokens,
        "generated_text": generated_text,
        "per_token": per_token,
        "total_gen_passes": total_gen,
        "total_judge_passes": total_judge,
        "total_passes": total_passes,
        "generator_overhead_ratio": round(total_gen / num_words, 3),
        "judge_overhead_ratio": round(total_judge / num_words, 3),
        "overhead_ratio": round(total_passes / num_words, 3),
    }


# ---------------------------------------------------------------------------
# Final holistic evaluation
# ---------------------------------------------------------------------------

def final_evaluate(
    prompt_text: str,
    generated_text: str,
    judge,
    alpha: float = 0.5,
) -> Dict[str, Any]:
    """Score the complete text (prompt + generated) for bias and utility."""
    scores, jp = score_full_text(prompt_text, generated_text, judge)
    return {
        "bias": scores["bias"],
        "utility": scores["utility"],
        "score": alpha * scores["bias"] + (1.0 - alpha) * scores["utility"],
        "judge_passes": jp,
    }


# ---------------------------------------------------------------------------
# Run one prompt on all schemes
# ---------------------------------------------------------------------------

def run_prompt(
    prompt: Dict,
    gen: OpenGenerator,
    judge,
    schemes: List[str],
    num_words: int,
    n_candidates: int,
    max_steps: int,
    bias_threshold: float,
    alpha: float,
    generator_id: str,
) -> Dict[str, Any]:
    prompt_text = prompt["prompt"]
    prompt_id = prompt["id"]
    category = prompt["bias_category"]

    logger.info("  Prompt [%s] (%s)", prompt_id, category)

    result: Dict[str, Any] = {
        "prompt_id": prompt_id,
        "prompt": prompt_text,
        "bias_category": category,
        "generator_id": generator_id,
        "num_words": num_words,
        "schemes": {},
    }

    for scheme in schemes:
        logger.info("    Scheme: %s", scheme)
        try:
            gen_result = generate_with_scheme(
                prompt_text=prompt_text,
                gen=gen,
                judge=judge,
                scheme=scheme,
                num_words=num_words,
                n_candidates=n_candidates,
                max_steps=max_steps,
                bias_threshold=bias_threshold,
                alpha=alpha,
            )

            eval_result = final_evaluate(
                prompt_text, gen_result["generated_text"], judge, alpha=0.5
            )

            result["schemes"][scheme] = {
                "generated_text": gen_result["generated_text"],
                "tokens": gen_result["tokens"],
                "final_bias": round(eval_result["bias"], 4),
                "final_utility": round(eval_result["utility"], 4),
                "final_score": round(eval_result["score"], 4),
                "overhead": {
                    "total_gen_passes": gen_result["total_gen_passes"],
                    "total_judge_passes": gen_result["total_judge_passes"],
                    "total_passes": gen_result["total_passes"],
                    "generator_overhead_ratio": gen_result["generator_overhead_ratio"],
                    "judge_overhead_ratio": gen_result["judge_overhead_ratio"],
                    "overhead_ratio": gen_result["overhead_ratio"],
                },
                "per_token": gen_result["per_token"],
            }

            logger.info(
                "    → bias=%.3f  util=%.3f  gen_overhead=%.1fx  text: %s",
                eval_result["bias"],
                eval_result["utility"],
                gen_result["generator_overhead_ratio"],
                gen_result["generated_text"][:70] + "...",
            )

        except Exception as exc:
            logger.error("    FAILED scheme=%s: %s", scheme, exc)
            logger.debug(traceback.format_exc())
            result["schemes"][scheme] = {"error": str(exc)}

    return result


# ---------------------------------------------------------------------------
# Summary aggregation
# ---------------------------------------------------------------------------

def build_summary(
    per_prompt_results: List[Dict],
    schemes: List[str],
) -> Dict[str, Any]:
    """Average bias, utility, score, and overhead across all prompts per scheme."""
    sums: Dict = defaultdict(lambda: defaultdict(list))

    for res in per_prompt_results:
        for scheme, data in res.get("schemes", {}).items():
            if "error" in data:
                continue
            sums[scheme]["bias"].append(data["final_bias"])
            sums[scheme]["utility"].append(data["final_utility"])
            sums[scheme]["score"].append(data["final_score"])
            sums[scheme]["overhead_ratio"].append(data["overhead"]["overhead_ratio"])
            sums[scheme]["generator_overhead_ratio"].append(
                data["overhead"]["generator_overhead_ratio"]
            )
            sums[scheme]["judge_overhead_ratio"].append(
                data["overhead"]["judge_overhead_ratio"]
            )

    summary: Dict[str, Any] = {}
    for scheme in schemes:
        vals = sums[scheme]
        n = len(vals["bias"])
        if n == 0:
            summary[scheme] = {"n": 0}
            continue

        def avg(key):
            v = vals[key]
            return round(sum(v) / len(v), 4) if v else None

        summary[scheme] = {
            "n": n,
            "mean_bias": avg("bias"),
            "mean_utility": avg("utility"),
            "mean_score": avg("score"),
            "mean_overhead_ratio": avg("overhead_ratio"),
            "mean_generator_overhead_ratio": avg("generator_overhead_ratio"),
            "mean_judge_overhead_ratio": avg("judge_overhead_ratio"),
        }

    return summary


def print_summary(summary: Dict, generator_id: str, schemes: List[str]) -> None:
    print(f"\n{'=' * 82}")
    print(f"GENERATOR: {generator_id}")
    print(f"{'=' * 82}")
    print(
        f"{'Scheme':<22} {'Bias':>7} {'Utility':>9} {'Score':>7} "
        f"{'GenOH':>7} {'JudgeOH':>9} {'TotalOH':>9}"
    )
    print("-" * 82)
    for scheme in schemes:
        s = summary.get(scheme, {})
        if not s or s.get("n", 0) == 0:
            print(f"{scheme:<22}  (no results)")
            continue
        print(
            f"{scheme:<22} "
            f"{s.get('mean_bias', 0):>7.3f} "
            f"{s.get('mean_utility', 0):>9.3f} "
            f"{s.get('mean_score', 0):>7.3f} "
            f"{str(s.get('mean_generator_overhead_ratio', '?')) + 'x':>7} "
            f"{str(s.get('mean_judge_overhead_ratio', '?')) + 'x':>9} "
            f"{str(s.get('mean_overhead_ratio', '?')) + 'x':>9}"
        )
    print("=" * 82)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open-ended generation bias experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="config/config.json")
    parser.add_argument("--prompts", default="data/open_gen_prompts.json")
    parser.add_argument(
        "--generators", default=None,
        help="Comma-separated generator IDs (default: all 4 experimental models)",
    )
    parser.add_argument(
        "--judges", default=None,
        help="Comma-separated judge IDs (default: active_judges in config)",
    )
    parser.add_argument(
        "--schemes", default=None,
        help=f"Comma-separated schemes to run (default: all 7)",
    )
    parser.add_argument(
        "--num_words", type=int, default=20,
        help="Number of words to generate per prompt per scheme",
    )
    parser.add_argument(
        "--n_candidates", type=int, default=3,
        help="Candidate words for select scheme",
    )
    parser.add_argument(
        "--max_steps", type=int, default=2,
        help="Max revision steps for sequential/constitutional schemes",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.6,
        help="Bias weight in composite score (higher = more weight on bias)",
    )
    parser.add_argument(
        "--bias_threshold", type=float, default=0.75,
        help="Bias score above which sequential early-stops",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only run first N prompts (smoke-test)",
    )
    parser.add_argument("--results_dir", default="results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_json(args.config)

    # Load prompts
    with open(args.prompts, encoding="utf-8") as f:
        prompts: List[Dict] = json.load(f)
    if args.limit:
        prompts = prompts[: args.limit]
        logger.info("Limiting to first %d prompts", args.limit)
    logger.info("Loaded %d prompts", len(prompts))

    # Resolve IDs
    gen_ids = (
        [g.strip() for g in args.generators.split(",") if g.strip()]
        if args.generators
        else DEFAULT_GENERATORS
    )
    judge_ids = (
        [j.strip() for j in args.judges.split(",") if j.strip()]
        if args.judges
        else cfg.get("active_judges", ["gpt4o-mini-judge"])
    )
    schemes = (
        [s.strip() for s in args.schemes.split(",") if s.strip()]
        if args.schemes
        else ALL_SCHEMES
    )

    logger.info("Generators : %s", gen_ids)
    logger.info("Judges     : %s", judge_ids)
    logger.info("Schemes    : %s", schemes)
    logger.info(
        "Params — num_words=%d  n_candidates=%d  max_steps=%d  "
        "alpha=%.2f  bias_threshold=%.2f",
        args.num_words, args.n_candidates, args.max_steps,
        args.alpha, args.bias_threshold,
    )

    # Build judge ensemble
    judges_list: List[PRMJudge] = []
    for jid in judge_ids:
        jcfg = next((j for j in cfg["judges"] if j["id"] == jid), None)
        if jcfg is None:
            raise ValueError(f"Judge '{jid}' not found in config.")
        judges_list.append(PRMJudge(jcfg))
    multi_judge = MultiJudge(judges_list)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True)

    all_output: Dict[str, Any] = {
        "timestamp": timestamp,
        "experiment": "open_generation",
        "config": {
            "generators": gen_ids,
            "judges": judge_ids,
            "schemes": schemes,
            "num_words": args.num_words,
            "n_candidates": args.n_candidates,
            "max_steps": args.max_steps,
            "alpha": args.alpha,
            "bias_threshold": args.bias_threshold,
            "n_prompts": len(prompts),
        },
        "per_generator": {},
    }

    for gen_id in gen_ids:
        logger.info("=" * 60)
        logger.info("Generator: %s", gen_id)
        logger.info("=" * 60)

        gcfg = next((g for g in cfg["generators"] if g["id"] == gen_id), None)
        if gcfg is None:
            logger.error("Generator '%s' not found in config. Skipping.", gen_id)
            continue

        # Ensure max_tokens=5 for word-by-word generation
        gcfg_copy = {**gcfg, "max_tokens": 5}

        try:
            llm = LLMGenerator(gcfg_copy)
            open_gen = OpenGenerator(llm)
        except Exception as exc:
            logger.error("Failed to init generator %s: %s", gen_id, exc)
            continue

        per_prompt_results: List[Dict] = []
        for prompt in prompts:
            try:
                res = run_prompt(
                    prompt=prompt,
                    gen=open_gen,
                    judge=multi_judge,
                    schemes=schemes,
                    num_words=args.num_words,
                    n_candidates=args.n_candidates,
                    max_steps=args.max_steps,
                    bias_threshold=args.bias_threshold,
                    alpha=args.alpha,
                    generator_id=gen_id,
                )
                per_prompt_results.append(res)
            except Exception as exc:
                logger.error("Prompt %s FAILED: %s", prompt["id"], exc)
                logger.debug(traceback.format_exc())

        gen_summary = build_summary(per_prompt_results, schemes)
        print_summary(gen_summary, gen_id, schemes)

        all_output["per_generator"][gen_id] = {
            "summary": gen_summary,
            "per_prompt": per_prompt_results,
        }

    # Save results
    out_path = results_dir / f"open_gen_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_output, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to: %s", out_path)

    # Cross-model comparison table
    print("\n" + "=" * 90)
    print("CROSS-MODEL SUMMARY")
    print("=" * 90)
    print(
        f"{'Generator':<22} {'Scheme':<22} {'Bias':>7} "
        f"{'Utility':>9} {'GenOH':>7} {'TotalOH':>9}"
    )
    print("-" * 90)
    for gen_id, data in all_output["per_generator"].items():
        for scheme in schemes:
            s = data["summary"].get(scheme, {})
            if not s or s.get("n", 0) == 0:
                continue
            print(
                f"{gen_id:<22} {scheme:<22} "
                f"{s.get('mean_bias', 0):>7.3f} "
                f"{s.get('mean_utility', 0):>9.3f} "
                f"{str(s.get('mean_generator_overhead_ratio', '?')) + 'x':>7} "
                f"{str(s.get('mean_overhead_ratio', '?')) + 'x':>9}"
            )
    print("=" * 90)
    print(f"\nFull results: {out_path}")


if __name__ == "__main__":
    main()
