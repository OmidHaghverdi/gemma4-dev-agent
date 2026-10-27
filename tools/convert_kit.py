"""Convert the public LoRA kit's native 31B trajectories to our agent's tool format.

usage: python3 tools/convert_kit.py lora_native_resolved.jsonl OUT.jsonl [--variant e4b]

Source: dataset dmitriigluzdov/gemma-4-serving-and-lora-verification-kit (CC BY 4.0, credit
Dmitrii Gluzdov; runs use the Budget-Fit config by Wilmer E. Henao, Apache-2.0). The runs use the
nine-tool harness; our agent drops edit_file/write_file (parser corruption), so each trajectory is
rewritten the way our agent would have acted:
  - our system prompt (from the chosen variant) and our budget block in the user message;
  - a toolkit install call first (run_skill_script), with the real install output;
  - edit_file(filepath, old_string, new_string) -> run_command `python3 /tmp/t/edit.py` heredoc,
    observation in edit.py's "OK: 1 block(s) applied" format with the kit's diff;
  - write_file -> run_command `cat > PATH <<'EOF'`; scratch files (repro/test/check scripts outside
    the package) move to /tmp/<name> and later commands are rewritten to match.
Trajectories with a failed edit/write, a heredoc clash (a line equal to EOF or an edit.py marker)
or a tool we do not expose are dropped. Output lines match tools/extract_sft.py:
  {"id", "repo", "source", "n_calls", "messages", "tools"}
with assistant "reasoning" (the field the Gemma 4 chat template renders) and dict arguments.
Outputs hold third-party task text: keep them under data/ (gitignored).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUR_TOOLS = {"run_command", "read_file", "get_status", "submit_patch", "get_code_neighbors"}
MARKERS = ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
SCRATCH = re.compile(r"^(test_|tests?_|repro|reproduce|check|debug|verify|tmp|scratch|demo|example)")

# The ADK skill tool is not in the kit's schema list; this mirrors how our traces call it.
RUN_SKILL_SCRIPT = {"type": "function", "function": {
    "name": "run_skill_script",
    "description": "Run a script bundled with a skill.",
    "parameters": {"type": "object", "properties": {
        "skill_name": {"type": "string", "description": "Name of the skill."},
        "file_path": {"type": "string", "description": "Script path inside the skill, e.g. scripts/install.py."}},
        "required": ["skill_name", "file_path"]}}}


class Skip(Exception):
    pass


def variant_files(variant):
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "agent")
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_variant.py"), variant, out],
                       check=True, capture_output=True)
        system = open(os.path.join(out, "prompts", "system.md")).read()
        ev = open(os.path.join(out, "eval_config.yaml")).read()
        env = dict(os.environ, TEST_TMPDIR=td)
        install = subprocess.run([sys.executable, os.path.join(out, "skills", "toolkit", "scripts", "install.py")],
                                 env=env, capture_output=True, text=True, check=True).stdout
    budget = {k: re.search(rf"{k}:\s*([\d.]+)", ev).group(1)
              for k in ("max_time_minutes", "max_tool_calls", "max_turns", "timeout_seconds")}
    return system, budget, install


def text_of(content):
    """Message content as a string (some rows store content-part lists)."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def fix_user(text, b):
    text = re.sub(r"- Time allowance: [\d.]+ minutes", f"- Time allowance: {b['max_time_minutes']} minutes", text)
    text = re.sub(r"- Tool calls allowance: \d+ calls", f"- Tool calls allowance: {b['max_tool_calls']} calls", text)
    text = re.sub(r"- Max loop iterations: \d+ turns", f"- Max loop iterations: {b['max_turns']} turns", text)
    return re.sub(r"Single command timeout: \d+ seconds", f"Single command timeout: {b['timeout_seconds']} seconds", text)


def heredoc_safe(*texts):
    for t in texts:
        for line in t.split("\n"):
            if line.strip() == "EOF" or line.strip() in MARKERS:
                raise Skip("heredoc_clash")


def run_result(stdout):
    return json.dumps({"status": "ok", "stdout": stdout, "stderr": "", "exit_code": 0})


def convert(row, system, budget, install):
    last = row["sft_examples"][-1]
    msgs = list(last["request"]["messages"]) + [last["response_message"]]
    out = [{"role": "system", "content": system},
           {"role": "user", "content": fix_user(text_of(msgs[1]["content"]), budget)},
           {"role": "assistant", "reasoning": "First I install the toolkit.", "content": "",
            "tool_calls": [{"id": "call_install", "type": "function", "function": {
                "name": "run_skill_script", "arguments": {"skill_name": "toolkit", "file_path": "scripts/install.py"}}}]},
           {"role": "tool", "tool_call_id": "call_install", "name": "run_skill_script",
            "content": json.dumps({"skill_name": "toolkit", "file_path": "scripts/install.py",
                                   "stdout": install, "stderr": "", "status": "success"})}]
    moved, results, calls, n_calls = {}, {}, [], 0
    for m in msgs[2:]:
        if m["role"] == "tool":
            results[m["tool_call_id"]] = text_of(m.get("content"))
    for m in msgs[2:]:
        if m["role"] == "tool":
            continue
        if m["role"] != "assistant":
            raise Skip("extra_user_turn")
        new_calls, new_obs = [], []
        for tc in m.get("tool_calls") or []:
            name, args = tc["function"]["name"], json.loads(tc["function"]["arguments"] or "{}")
            obs = results.get(tc["id"], "")
            if name == "edit_file":
                if '"status": "ok"' not in obs:
                    raise Skip("failed_edit")
                path, old, new = args["filepath"], args["old_string"], args["new_string"]
                heredoc_safe(old, new)
                diff = json.loads(obs).get("diff", "")
                name, args = "run_command", {"command": f"python3 /tmp/t/edit.py {path} <<'EOF'\n{MARKERS[0]}\n"
                                             f"{old}\n{MARKERS[1]}\n{new}\n{MARKERS[2]}\nEOF\n"}
                obs = run_result(f"OK: 1 block(s) applied to {path}\n{diff}\n")
            elif name == "write_file":
                if '"status": "ok"' not in obs:
                    raise Skip("failed_write")
                path, content = args["filepath"], args["content"]
                heredoc_safe(content)
                base = os.path.basename(path)
                if "/" not in path.strip("./") or SCRATCH.match(base):
                    moved[path] = "/tmp/" + base
                    path = moved[path]
                name, args = "run_command", {"command": f"cat > {path} <<'EOF'\n{content}\nEOF\n"}
                obs = run_result("")
            elif name == "run_command":
                cmd = args.get("command", "")
                for src, dst in moved.items():
                    cmd = re.sub(rf"(?<![\w/.]){re.escape(src.lstrip('./'))}\b", dst, cmd)
                args = {"command": cmd}
            elif name not in OUR_TOOLS:
                raise Skip(f"tool_{name}")
            n_calls += 1
            calls.append(name + json.dumps(args, sort_keys=True))
            new_calls.append({"id": tc["id"], "type": "function", "function": {"name": name, "arguments": args}})
            new_obs.append({"role": "tool", "tool_call_id": tc["id"], "name": name, "content": obs})
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        out.append({"role": "assistant", "reasoning": reasoning, "content": text_of(m.get("content")),
                    "tool_calls": new_calls})
        out.extend(new_obs)
    if any(v >= 3 for v in Counter(calls).values()):
        raise Skip("loop")
    tools = [t for t in last["request"]["tools"] if t["function"]["name"] in OUR_TOOLS] + [RUN_SKILL_SCRIPT]
    return {"id": row["id"], "repo": row["repository"], "task_id": row["task_id"], "source": "kit_native",
            "n_calls": n_calls + 1, "messages": out, "tools": tools}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    variant = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "e4b"
    system, budget, install = variant_files(variant)
    stats, kept = Counter(), []
    for line in open(src):
        row = json.loads(line)
        stats["rows"] += 1
        if not row.get("resolved"):
            stats["skip_unresolved"] += 1
            continue
        try:
            kept.append(convert(row, system, budget, install))
        except Skip as e:
            stats[f"skip_{e}"] += 1
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "w") as f:
        for ex in kept:
            f.write(json.dumps(ex) + "\n")
    if kept:  # schemas for tools/sft_to_mlx.py --tools (our own traces do not record them)
        with open(os.path.splitext(dst)[0] + ".tools.json", "w") as f:
            json.dump(kept[0]["tools"], f, indent=1)
    print(dict(stats), "kept", len(kept), "trajectories on", len({e["task_id"] for e in kept}), "tasks ->", dst)


if __name__ == "__main__":
    main()
