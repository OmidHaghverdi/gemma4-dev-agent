"""Turn resolved agent traces into chat-format SFT examples (for the E4B distillation track).

usage: python3 tools/extract_sft.py OUT.jsonl runs/<a> [runs/<b> ...]

Keeps resolved task runs only, drops runs with a tool call written as text or a call made
3+ times (a loop), and keeps the shortest run (fewest tool calls) per task. Each line:
  {"id", "repo", "task_id", "source", "n_calls", "messages": [system, user, assistant/tool ...]}
Assistant turns carry "reasoning" (the thought summary the trace keeps; raw reasoning is not
logged; "reasoning" is the field the Gemma 4 chat template renders) and OpenAI-style "tool_calls"
with dict arguments (the template rejects JSON strings); tool turns carry the observation text.
No "tools" key: tools/sft_to_mlx.py fills the tool schemas in (--tools).
Output goes under data/ (gitignored): it holds task text from the competition data.
"""
import csv
import json
import os
import sys
from collections import Counter


def convert(trace):
    msgs, bad = [], False
    calls = []
    for s in trace["steps"]:
        src = s["source"]
        if src == "system":
            msgs.append({"role": "system", "content": s.get("message") or ""})
        elif src == "user":
            msgs.append({"role": "user", "content": s.get("message") or ""})
        elif src == "agent":
            text = s.get("message") or ""
            if "<|tool_call>" in text:
                bad = True
            tcs = s.get("tool_calls") or []
            msgs.append({"role": "assistant", "reasoning": text, "content": "",
                         "tool_calls": [{"id": c["tool_call_id"], "type": "function",
                                         "function": {"name": c["function_name"],
                                                      "arguments": c["arguments"]}}
                                        for c in tcs]})
            obs = s.get("observation") or {}
            content = obs.get("content", "") if isinstance(obs, dict) else str(obs)
            for c in tcs:
                calls.append(c["function_name"] + json.dumps(c["arguments"], sort_keys=True))
                msgs.append({"role": "tool", "tool_call_id": c["tool_call_id"],
                             "name": c["function_name"], "content": str(content)})
    if any(v >= 3 for v in Counter(calls).values()):  # a real loop, not one re-check
        bad = True
    return msgs, len(calls), bad


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    best, stats = {}, Counter()
    for run in runs:
        rep = list(csv.DictReader(open(os.path.join(run, "report.csv"))))
        for r in rep:
            stats["task_runs"] += 1
            if r["resolved"] != "True":
                continue
            stats["resolved"] += 1
            path = os.path.join(run, "results", "agent", "traces", f"trace_{r['id']}.json")
            if not os.path.exists(path):
                continue
            msgs, n, bad = convert(json.load(open(path)))
            if bad:
                stats["dropped_bad"] += 1
                continue
            ex = {"id": r["id"], "repo": r["repo"], "task_id": r["id"], "source": "own_" + os.path.basename(run.rstrip("/")),
                  "n_calls": n, "messages": msgs}
            if r["id"] not in best or n < best[r["id"]]["n_calls"]:
                best[r["id"]] = ex
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        for ex in sorted(best.values(), key=lambda e: e["id"]):
            f.write(json.dumps(ex) + "\n")
    by_repo = Counter(e["repo"] for e in best.values())
    print(dict(stats), "kept tasks:", len(best), dict(by_repo), "->", out)


if __name__ == "__main__":
    main()
