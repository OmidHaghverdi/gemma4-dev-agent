# Research sweep (2026-11-04): techniques for small, budget-limited coding agents

Web search + reading of the most relevant pages. Numbers are as reported by their sources (preprints,
blogs, repos); treat them as leads, not settled results.

## In this competition (most relevant)
- **Scaffolding helps E4B, not the larger Gemmas** (Zenodo 23834104; 104 public tasks, 5 seeds, official
  verifier, llama.cpp q4_0): E4B 10.0% -> 15.4% resolved with a "maximal" scaffold (nine-rule
  instruction + code-graph tools + an analyzer sub-agent) vs a minimal one (two-sentence instruction,
  six workspace tools), CI +2.3..+8.8 points. 12B and 26B-A4B: no effect beyond +-5 points.
- **Other teams' LoRA also failed** (github.com/Peoplerepabulic/kaggle-gemma4-developer-agent,
  docs/experiments.md): holdout A/B on 29 tasks, base 2/58 samples, gold LoRA 0/58, gold+silver 1/58:
  "Neither adapter improved on base." Their next bet: best-of-n patches inside one session
  (a root agent calls a patch-writer sub-agent up to 3 times, picks by test results; harness allows
  only one session per task). Result pending in their log.
- github.com/lmassaron/gemma-4-developer-agent: 31B "contract-first" single agent; local benchmark
  23.3% (14/60) at 360 s/task, timeouts the main failure (38/60).

## Literature
- Reproduction tests before patching (ReProAgent, arXiv 2607.09123): SWE-agent + Qwen3-Coder
  317 -> 327 of 500 on SWE-bench Verified (+2 points); for filtering patches, generated tests doubled
  precision (SWT-Bench, arXiv 2406.12952). Small gain for generation, larger for selection.
- Context: simply masking old observations halves cost and matches LLM summarisation's solve rate
  (arXiv 2508.21433). Public data from this competition: 75 of 692 runs overflowed, all with an empty patch.
- Agentless (arXiv 2407.01489): fixed localise -> repair -> validate pipeline, no free-form agent;
  strong for its cost.
- Localisation: SHERLOC (EMNLP 2026), BLAgent, LocAgent reach 78-94% file-level accuracy, but with
  strong models (GPT-OSS-120B, Claude); our loc.py (BM25, 82% top-5) is a cheap member of this family.
- Strong small open models exist (Devstral Small 2 24B 68% SWE-bench Verified, SWE-agent-LM-32B 40%),
  but through large-scale SFT/RL and long budgets, not reachable for Gemma-only, 8-minute tasks.
- Bash-only minimal agents (mini-swe-agent) match tool-rich ones with strong models: consistent with
  our run_command-only design.

## Implications for us
1. Small-model track: E4B finishes in ~2 of its minutes and wastes the rest. Best-of-2 inside one
   session (two independent patch attempts, keep the one whose check/tests pass) plus a richer
   scaffold is the evidence-backed bet (the only measured Gemma-specific gain is for E4B).
2. Main track: protect context (cap tool outputs, which v24 partly does), keep edit-by-call-12;
   reproduction-first is +2 points at best and costs time: low priority for 31B.
3. Paper: cite the scaffold study and the other teams' LoRA null result next to ours.

Sources: zenodo.org/records/23834104; github.com/Peoplerepabulic/kaggle-gemma4-developer-agent;
github.com/lmassaron/gemma-4-developer-agent; arxiv.org/abs/2407.01489; arxiv.org/pdf/2607.09123;
arxiv.org/html/2406.12952v3; arxiv.org/abs/2508.21433v2; arxiv.org/pdf/2606.24820;
swebench.com/bash-only.html; modal.com/resources/best-small-open-source-code-llms-ai-agents.
