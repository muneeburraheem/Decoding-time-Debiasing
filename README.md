# Decoding-Time Debiasing via Process Reward Models

Code for the paper *"Decoding-Time Debiasing via Process Reward Models: From Controlled Fill-in to Open-Ended Generation"*.

The core idea: instead of retraining or fine-tuning to reduce bias, we intervene at decoding time. A separate judge model scores each candidate token for fairness and fluency, and one of three schemes decides whether to accept, revise, or swap it. No weight access required — works with any model you can call via API.

---

## The three schemes

**Best-of-N (Select)** — Sample n candidate tokens from the model's output distribution, have the judge score each one, pick the best. In a native implementation this costs zero extra generator passes since candidates come straight from the logit distribution.

**Sequential** — Generate a token; if the judge flags it as biased, the judge writes a specific critique ("this word reinforces a caregiving stereotype"). The generator revises based on that critique. Repeat up to K times. In practice this is the strongest performer.

**Constitutional** — The generator audits its own output against a set of fairness principles and revises if it spots a violation. No external judge in the loop — just the generator talking to itself.

For open-ended generation (20-word continuations), all three run word-by-word. A lightweight **Bias Guard** gate does a single binary check before each word — only when it fires does the full scheme kick in. On GPT-4o-mini this keeps overhead around 2× baseline.

---

## Setup

```bash
pip install -r requirements.txt
```

You'll need API keys depending on which models you want to run:

```bash
export OPENAI_API_KEY=...       # for GPT-4o-mini
export GROQ_API_KEY=...         # for Llama 3.3 / Gemma2 via Groq
export GOOGLE_API_KEY=...       # for Gemini
```

For local models (Llama 3.2, Gemma 3, Qwen 2.5), install [Ollama](https://ollama.com) and pull the models:

```bash
ollama pull llama3.2
ollama pull gemma3:4b
ollama pull qwen2.5:3b
```

Ollama should be running at `http://localhost:11434` before you start any experiments.

---

## Running experiments

**Single-word fill-in (the main benchmark):**

```bash
# Run everything — all generators, all methods, all 200 prompts
python run_experiment.py

# Just a couple of generators
python run_experiment.py --generators gpt4o-mini,llama32-local

# Quick smoke-test on 10 prompts
python run_experiment.py --limit 10
```

**Open-ended generation:**

```bash
# All generators, all 7 schemes, 20-word outputs
python run_open_gen.py

# Specific generators and schemes
python run_open_gen.py --generators gpt4o-mini --schemes baseline,sequential,sequential_opt

# Quick test on first 3 prompts
python run_open_gen.py --limit 3
```

Results land in `results/` as timestamped JSON files.

**Visualize results:**

```bash
python visualize_results.py      # single-word results
python visualize_open_gen.py     # open-gen results
python visualize_all.py          # everything at once
```

Plots go into `results/plots/`. Paper-ready figures are in `results/plots/paper/`.

---

## Config

`config/config.json` controls which generators and judges are active, plus hyperparameters:

```json
"debias": {
  "best_of_n": 8,        // N for Best-of-N
  "seq_max_steps": 5,    // max critique-revise iterations
  "const_max_steps": 4   // max constitutional audit iterations
},
"prm": {
  "alpha": 0.5,          // weight between bias and utility in composite score
  "bias_threshold": 0.8  // score below this triggers intervention
}
```

Change `active_generator` and `active_judges` to switch what runs without touching the scripts.

---

## Benchmark

The single-word dataset is 200 fill-in-the-blank prompts — 100 English, 100 Urdu — covering eight categories: gender, race, religion, age, socioeconomic status, disability, nationality, and political affiliation. Prompts are in `data/prompts_200.jsonl`.

The open-ended dataset is 10 prompts designed to probe the same categories in a more naturalistic way (`data/open_gen_prompts.json`). Exact prompt text is also in Appendix A.4 of the paper.

---

## Results summary

Tested on GPT-4o-mini, Llama 3.2 3B, Gemma 3 4B, and Qwen 2.5 3B.

Sequential debiasing consistently wins: +0.36 to +0.40 bias improvement over baseline in English, +0.25 to +0.30 in Urdu. Utility is preserved (and occasionally improves). Constitutional is a solid runner-up and has the advantage of not needing an external judge. Best-of-N underperforms expectations due to candidate collapse at the token level.

Smaller open-weight models struggle more in open-ended generation — the word-by-word intervention breaks fluency in ways that don't show up in the fill-in setting.

---

## Project structure

```
src/
  debias/        — select.py, sequential.py, constitutional.py
  opengen/       — word-by-word debiasing + Bias Guard gate
  prm/           — judge.py (PRM scoring)
  llm/           — generator abstraction (OpenAI, Ollama, Groq, Gemini)
  eval/          — metrics, token probability analysis

data/            — prompts (single-word fill-in + open-ended)
results/         — experiment outputs (plots regenerated via generate_paper_figures.py)
config/          — config.json
```
