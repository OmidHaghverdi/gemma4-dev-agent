# Strategy to the end (written 2026-10-30, 33 days left)

## CURRENT PLAN (single source of truth; updated 2026-11-05 20:00 UTC)
**Nov 5 update.** E4B is capability-limited: 4-5/24 on panel24 with every recipe (ours, v24, two attempts,
adapter, scaffold study's max setup), 0.05 on the LB twice. E4B GPU work stopped. Main board: v24 0.20,
v24-loc 0.18, v24-loc-nw scoring. Priority: paper (submit Nov 11), then 31B changes measured on a panel of
flip-prone tasks (3 repeats each) instead of single 24-task runs.

### (Oct 31 plan, kept for the record)
Built on the Oct 31 field check below. Re-checked against new public work every 3 days (scheduled).

**Leaderboard queue** (1 slot/day, one scoring at a time; each needs the user's yes unless marked approved)
| # | zip in dist/ | what it tests | status |
|---|---|---|---|
| 1 | submission_idris_v24.zip | best verified public 31B config (0.24), unchanged | APPROVED, auto-submits when anchor 57816215 scores |
| 2 | submission_v24-e4b.zip | small-model entry: v24 recipe on E4B | 57920858: 0.05 |
| 3 | submission_e4b-s.zip | our E4B agent + v24 sampling (top_k 64, thinking 4096, output 8192) | built, validated |
| 4 | v24 + one of our tools (loc.py, or parser-safe edit) | does our tooling add to the best config | build after #1 scores |
| 5 | E4B + adapter | the distillation bet | STOPPED Nov 3: v1 0/24, v2 1/24, o+MLP v2 0/24 vs base 4/24 on vLLM |
Decision rules: a single run is a draw (same zip: 0.13 vs 0.17). Act on gaps of >= 3 tasks (0.05);
smaller gaps need a repeat. Final week: resubmit the top 2-3 per track; choose finals by repeats, not peaks.

**GPU** (policy below): running now: e4b-lora + base e4b (fair pair, ~2 h real). Next only if the
adapter gains: LoRA v2 data with v24-style 31B settings. Nothing else.

**Mac**: overnight training only when there is new data (LoRA v2); otherwise free.

**Paper** (submit Nov 11): s6 drafted (laptop LoRA, the novel part, pitch "Best New Resource"); next
s3 tool-call corruption + design, s4 localisation, then intro/abstract; noise = one cited paragraph.
Publish only the MLX trainer + tests; credit Idris v24, Gluzdov's runs and the noise notebooks.


## Field check (Oct 31; public notebooks read as text, nothing run)
- **Best verified public config = Idris v24 (LB 0.24, 3rd on Oct 26), Apache-2.0**, published byte-for-byte
  (dataset muhammedidris28/gemma4-agent-runs; replica dheerajkr1a1a/gemma-4-idris-v24-e07-replica-byte-verified):
  31B, 6 tools (run_command, read_file, edit_file, write_file, get_status, submit_patch; no graph tools),
  28 calls / 8 min / 240 s / 80 turns, temperature 1.0, top_p 0.95, **top_k 64**, max_output 8192,
  **thinking 4096**, 3.2 KB "operational discipline" prompt (one grep, reads <= 120 lines, edit by call 12,
  one check, always submit). His ledger: v19 0.18 -> v24 0.24 from the sampling change alone
  (temperature 0.2 -> 1.0 + top_k 64). Ours: no top_k, thinking 1024, output 4096, 4.5 min.
- **Budgets matter more than we assumed**: public notes report a 0.22 agent dropping to 0.13 when its
  limits were lowered. Our 4.5 min cap is the prime suspect for our 0.13.
- **Noise is real but smaller than a coin flip**: the same zip scored 0.13 and 0.17 (victorzhong0110,
  "Same Bytes, Two Scores"); the "LB 0.24" notebook we used as anchor scored 0.18 on its author's own row.
  sd ~1.5-3 tasks per run (harshitsama noise check). Expect our anchor at ~0.18-0.22, not 0.24.
- Small model: Budget-Aware V10 on E4B is published but unscored; E2B/E4B LoRA notebooks exist
  (boristown, banwait13), none reports a solve-rate gain. An E4B failure taxonomy (387 episodes) exists.
- Paper novelty: LB-noise analyses are already public (several) -> cite, do not claim. No public
  MLX/laptop LoRA training work found -> our section 6 stays the core ("Best New Resource").
  Public data to cite: Gluzdov's 692 local runs (28% end with no patch; context overflow 75, all empty).

- Licence verified on the source dataset itself: apache-2.0. The same author is a strong paper-track
  competitor: "Git History as a Gym: Verified Practice Tasks for a 4-bit Gemma 4 Coding Agent"
  (practice tasks mined from git history, 18 practice runs, LoRA training logs published).

**Plan changes from this check**
1. Main track: next 31B submission = Idris v24 byte-identical (best verified public config, licensed).
   Then improve on it one change at a time (our loc.py, our parser-safe edit tool, a 5.5-6.5 min cap
   if 8 min proves risky for our tools), instead of tuning our own 0.13 agent.
2. Our agents get Gemma's recommended sampling (top_k 64) and thinking 4096 / output 8192 in the next
   variants; the E4B variant too (E4B is fast, so the bigger budgets cost little time).
3. Paper: shrink the noise section to a cited paragraph; spend the words on sections 3 and 6.

## GPU quota policy (Oct 31)
Weekly quota 30 h; a 4xL4 run counts about double (~15 real hours/week). Rule: **settings are tested on
the leaderboard** (the scorer's compute is free; one slot a day), the GPU only for what the leaderboard
cannot tell us:
1. adapter feasibility and adapter-vs-base on identical settings (panel24, ~1 h real each);
2. training data generation for LoRA v2, only once an adapter has shown a gain, and then with the best
   31B settings (v24-style), not our old ones; kaggle/data79 (~5.3 h) is deferred until then;
3. trace debugging when a leaderboard result needs explaining.
No GPU sweeps of sampling/budget settings. Every GPU run is listed in STATUS with its purpose and
real hours. Oct 31: e4b-lora + base e4b (old settings, kept as a fair pair), ~2 h real.

## The rules that decide it (read from the competition pages, Oct 30)
| prize | amount | how it is won | deadline |
|---|---|---|---|
| Main track | $37k / $18k / $10k | top 3 on the **private** leaderboard, best of our 2 final picks | Dec 2 |
| Small model bonus | $10k, one winner | highest-ranking final pick whose base is **E2B or E4B**; it must be one of our 2 final picks; LoRA allowed | Dec 2 |
| Paper track | $35k: Best Paper $15k, Best New Resource $10k, Best New Application $10k (entered; 430 teams) | separate competition, Kaggle Writeup, max 3,000 words, judged 0-5 on Novelty, Quality (generality), Relevance, Verifiability, Clarity (equal weight) | **Nov 12** |
Ties (main, small model and paper): **the earlier submission wins**. Code notebook for the paper is
optional; a private one is made public after the paper deadline.

## Where everyone stands (Oct 30)
- Main: 4,221 teams. Top 0.29 (one team), 0.24 (6), 0.22 (57), 0.20 (246), 0.18 (618). Medal lines
  (if the usual Kaggle rules apply): gold ~top 18 (0.22-0.24), silver top 5% (0.20), bronze top 10% (0.18).
  We are rank 2,641 at 0.13. Anchor 57816215 (public 0.24 notebook) is scoring.
- Small model: 354 teams. Top 0.10 (4 teams = ~6/58 tasks), 0.08 (29), 0.06 (79). The gap
  between 0.06 and the lead is 2-3 tasks: inside the noise.
- Public LB = 58 tasks, 1 task = 1.7 points; ~15% of tasks flip between identical runs.

## Honest odds and where to put the effort
1. **Paper track: best expected value.** Judged on content, not leaderboard luck, few entrants
   compared with 4,221 teams, and it rewards exactly what we have measured. The abstract's theme is
   "an agent equally capable offline, on consumer hardware": our laptop training result fits it.
2. **Small model $10k: a real chance.** The lead is ~6/58. An E4B agent that reliably solves 8-10/58
   (0.14-0.17) would very likely win. This needs a real gain, not luck: E4B scored 2-5/24 on easy
   public repos.
3. **Main track: aim for a medal, not a prize.** Getting to the 0.20-0.24 pack is cheap (public
   configs + our tools). A top-3 finish needs ~+4 tasks over a pack of hundreds; nobody has shown
   how, so we do not plan around it, but our best 31B config still goes in final slot 1.

## Paper (due Nov 12; submit by Nov 11, earlier wins ties)
Working title: "A developer agent trained and tuned on a laptop: what actually limits small Gemma 4
agents." Sections, each with numbers we already have or will have by Nov 8:
- Tool-call parser corruption: edit_file 60/234 (26%) and write_file 20/255 (8%) calls rejected in
  public traces vs 0/1135 for single-argument run_command; the install-then-heredoc tool design.
- Deterministic localisation (loc.py, BM25 + stemming + path words): Hit@5 70.5 -> 82.2% on 129 tasks.
- Memory-bounded LoRA training of Gemma 4 E4B on a 24 GB laptop: three costs found and removed
  (full-vocabulary logits; fused attention gradient; one autograd graph over KV-shared layers),
  44.8 GB -> 12.3 GB at 16k tokens, same gradients (tests), ~340 tok/s.
- 31B -> E4B distillation result on Kaggle (panel24 with/without the adapter; fallback without
  q/k/v on KV-shared layers if vLLM rejects it).
- Evaluation noise: how many repeats a claimed gain needs (flip rate, identical files 0.12-0.22).
Verifiability: tables, exact configs, the test scripts. Code: publish only the MLX trainer and its
tests (loc.py is part of the agent). Attach no private notebook or dataset to the paper: they turn
public after Nov 12, 20 days before the main deadline. No competition task text in the paper.
A saved Writeup is not judged: it must be submitted on the site.
Plan: outline Nov 2, numbers frozen Nov 8, full draft Nov 9, user review Nov 10, submit Nov 11.

## Small model (the $10k)
E4B's strengths are speed (~2 min/task) and the trainable adapter. Levers, in order:
1. **Use the spare time.** E4B leaves most of the cap unused. Add a test-and-retry loop: after a
   patch, run the tests the toolkit finds; on failure, revert and try once more with the failure
   output. Same budget rules, no parallel calls needed.
2. **The adapter** (trained; Kaggle check waits for the GPU reset). 5, 2, 3 /24 came from three
   different E4B versions, not repeats: the current base is 3/24 (v3). Run the adapter and a base
   rerun together, and keep it only at +3 tasks or more (smaller is noise).
3. **More distillation data**: `kaggle/data79` (31B on the 79 sound tasks outside panel24, ~5.3 h GPU),
   then LoRA v2 on the Mac (overnight, free).
4. Submit E4B to the leaderboard early and often (ties go to the earlier submission).

## Main track
1. Anchor score (57816215) decides the base: theirs (if ~0.2+) or ours.
2. One change per daily submission: tool-call budget (28 calls / 8 min vs ours 50 / 4.5),
   their prompt vs ours, plus loc.py on their agent. Check on b28 (28 calls, 5.5 min): on our panels
   calls rarely bind (median 15.5-21; 1-6 of 24 runs over 28; up to 3 solved runs used more), so it
   is mostly a time-cap test, and its ~10.9 h worst case breaks the 10.5 h rule (12 h = no score).
3. Last week: resubmit the best 2-3 to average the noise, then pick.

## Calendar
| when | main (31B) | small model (E4B) | paper |
|---|---|---|---|
| Oct 31-Nov 2 | anchor lands; first variant | fallback adapter done | outline |
| GPU reset | - | panel24 adapter run (~1 h) | - |
| Nov 3-8 | 1 LB submission/day, alternating with E4B | test-and-retry loop, first E4B LB submission | experiments, numbers frozen Nov 8 |
| Nov 9-11 | continue | continue | draft, review, **submit Nov 11** |
| Nov 12-25 | variants | data run + LoRA v2, E4B variants | - |
| Nov 25 | entry/merge deadline (we are registered) | | |
| Nov 26-Dec 2 | repeats; pick final 1 (best 31B) | pick final 2 (best E4B) | - |

Budget: ~1 LB submission/day (one scoring at a time, 14-33 h queue), GPU ~15 real 4xL4 h/week
(practice runs only; the scorer's compute is free), the Mac for all training.

## Decisions for the user
- Paper: go (Oct 30; joined the paper track). Still open: how much of the agent to describe before Dec 2.
- Use most daily slots from now on: yes (Oct 30), each one still needs the user's OK.
