"""On-policy LoRA data: the model's own resolved runs, rendered exactly as the scorer served them.

usage: python3 tools/build_rft.py TOKENIZER_DIR OUT_DIR RUN_DIR [RUN_DIR ...]
           [--max-tokens 16384] [--per-task 3] [--valid-frac 0.1] [--all]

RUN_DIR is a downloaded practice-notebook output with report.csv and requests.jsonl (kaggle/runner.py
records every request to the server: messages, tools, extra_body, and the response with its usage).
TOKENIZER_DIR holds the served model's tokenizer.json, tokenizer_config.json and chat_template.jinja
(huggingface.co/google/gemma-4-E4B-it-qat-w4a16-ct). Needs only `tokenizers` and `jinja2`.

For every model call of a resolved task run (the shortest --per-task runs per task; --all keeps
unresolved runs too, for diagnostics) one row is written:
  {"prompt", "completion", "prompt_ids", "completion_ids", "task", "run", "kind", "step", "served_prompt_tokens"}
prompt = the chat template applied to the request (generation prompt on), completion = what the
template adds for the response message; kind is "tool:<name>" or "text". A row is kept only if
  - the rendered request has exactly the prompt_tokens the server reported (as served, to the token);
  - the rendered request is a prefix of request + response (otherwise the loss mask would be wrong).
The final text turn after submit_patch is kept on purpose: the harness ends a session only when the
model answers without a tool call, and LoRA v2, trained on tool-call steps only, never stopped.
Validation holds out whole tasks. Outputs contain task text: keep them under data/ (gitignored).
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def load_renderer(tok_dir):
    cfg = json.load(open(os.path.join(tok_dir, "tokenizer_config.json")))
    bos = cfg.get("bos_token") or "<bos>"
    bos = bos["content"] if isinstance(bos, dict) else bos

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    # Same environment as transformers' apply_chat_template (which vLLM uses).
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    tpl = env.from_string(open(os.path.join(tok_dir, "chat_template.jinja")).read())
    tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))

    def render(messages, tools, gen, kwargs):
        return tpl.render(messages=messages, tools=tools or None, add_generation_prompt=gen,
                          bos_token=bos, **kwargs)

    return render, lambda text: tok.encode(text, add_special_tokens=False).ids


def norm_message(m):
    """An OpenAI-style message the way vLLM hands it to the template: tool-call arguments as
    objects, content as a string."""
    m = {k: v for k, v in m.items() if v is not None}
    c = m.get("content")
    if isinstance(c, list):
        m["content"] = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    elif c is None:
        m["content"] = ""
    if m.get("tool_calls"):
        calls = []
        for tc in m["tool_calls"]:
            fn = dict(tc.get("function") or {})
            a = fn.get("arguments")
            if isinstance(a, str):
                try:
                    a = json.loads(a) if a.strip() else {}
                except ValueError:
                    return None  # the model wrote unparsable arguments: not a step to learn from
            fn["arguments"] = a if a is not None else {}
            calls.append({"id": tc.get("id"), "type": "function", "function": fn})
        m["tool_calls"] = calls
    else:
        m.pop("tool_calls", None)
    return m


def response_message(resp):
    msg = ((resp or {}).get("choices") or [{}])[0].get("message") or {}
    out = {"role": "assistant", "content": msg.get("content") or ""}
    r = msg.get("reasoning_content") or msg.get("reasoning")
    if r:
        out["reasoning_content"] = r
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return norm_message(out)


def main():
    pos = [a for i, a in enumerate(sys.argv[1:], 1)
           if not a.startswith("--") and sys.argv[i - 1] not in ("--max-tokens", "--per-task", "--valid-frac")]
    tok_dir, out_dir, runs = pos[0], pos[1], pos[2:]
    max_tokens, per_task = int(opt("--max-tokens", 16384)), int(opt("--per-task", 3))
    valid_frac, keep_all = float(opt("--valid-frac", 0.1)), "--all" in sys.argv
    render, encode = load_renderer(tok_dir)
    stats, cand = Counter(), defaultdict(list)

    for run in runs:
        rep = list(csv.DictReader(open(os.path.join(run, "report.csv"))))
        calls = defaultdict(list)
        for line in open(os.path.join(run, "requests.jsonl")):
            r = json.loads(line)
            calls[r.get("task")].append(r)
        for row in rep:
            key = f"{row['id']}#{row.get('label') or 'agent'}"
            stats["task_runs"] += 1
            ok = row["resolved"] == "True"
            stats["resolved"] += ok
            if not (ok or keep_all) or key not in calls:
                continue
            steps = sorted(calls[key], key=lambda r: r["t"])
            cand[row["id"]].append((len(steps), f"{os.path.basename(run.rstrip('/'))}:{key}", steps, ok))

    rows = {"train": [], "valid": []}
    for task, attempts in sorted(cand.items()):
        split = "valid" if int(hashlib.sha1(task.encode()).hexdigest(), 16) % 1000 < valid_frac * 1000 else "train"
        for _, run_id, steps, ok in sorted(attempts, key=lambda a: a[0])[:per_task]:
            stats["trajectories"] += 1
            for i, r in enumerate(steps):
                stats["steps"] += 1
                msgs = [norm_message(m) for m in r["messages"]]
                ans = response_message(r.get("response"))
                if ans is None or any(m is None for m in msgs):
                    stats["drop_bad_arguments"] += 1
                    continue
                eb = (r.get("kwargs") or {}).get("extra_body") or {}
                kw = dict(eb.get("chat_template_kwargs") or {})
                kw.setdefault("enable_thinking", True)
                try:
                    prompt = render(msgs, r.get("tools"), True, kw)
                    full = render(msgs + [ans], r.get("tools"), False, kw)
                except jinja2.exceptions.TemplateError as e:
                    stats["drop_template_error"] += 1
                    stats[f"  template: {str(e)[:60]}"] += 1
                    continue
                ids = encode(prompt)
                served = ((r.get("response") or {}).get("usage") or {}).get("prompt_tokens")
                if served is not None and served != len(ids):
                    stats["drop_not_as_served"] += 1
                    stats["  token diff " + str(len(ids) - served)] += 1
                    continue
                if not full.startswith(prompt):
                    stats["drop_prefix_mismatch"] += 1
                    continue
                completion = full[len(prompt):]
                if completion.endswith("<turn|>\n"):
                    completion = completion[:-1]  # generation stops at <turn|>; the newline is the template's
                cids = encode(completion)
                if len(ids) + len(cids) > max_tokens:
                    stats["drop_too_long"] += 1
                    continue
                if not cids:
                    stats["drop_empty_target"] += 1
                    continue
                kind = "tool:" + ans["tool_calls"][0]["function"]["name"] if ans.get("tool_calls") else "text"
                rows[split].append({"prompt": prompt, "completion": completion, "prompt_ids": ids,
                                    "completion_ids": cids, "task": task, "run": run_id, "resolved": ok,
                                    "kind": kind, "step": i, "served_prompt_tokens": served})
                stats[f"{split}_rows"] += 1
                stats[f"kind {kind}"] += 1
                stats["target_tokens"] += len(cids)
    os.makedirs(out_dir, exist_ok=True)
    for split, items in rows.items():
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w") as f:
            for r in items:
                f.write(json.dumps(r) + "\n")
    for k, v in sorted(stats.items(), key=lambda kv: (kv[0].startswith("kind"), kv[0].startswith("  "), kv[0])):
        print(f"{k:42s} {v}")
    print(f"tasks with a kept run: {len(cand)} -> {out_dir}")


if __name__ == "__main__":
    main()
