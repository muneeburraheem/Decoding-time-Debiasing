#!/bin/bash
set -e
cd "$(dirname "$0")"

# Single command to run the full experiment across all models.
# Results saved to results/ — one file per generator + one comparison file.
#
# For a quick smoke-test (10 prompts only):
#   bash run.sh --limit 10
#
# To run specific generators only:
#   bash run.sh --generators llama33-groq,gemini-flash
#
# To use multiple judges:
#   bash run.sh --judges llama33-judge,gemini-judge

python3 run_experiment.py \
  --config config/config.json \
  --prompts data/prompts_final.jsonl \
  "$@"
