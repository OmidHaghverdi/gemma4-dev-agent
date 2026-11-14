"""Practice runs on Kaggle with the official swegemma Evaluator.

MODE = "gold":  verify every task's reference patch and an empty patch (CPU).
MODE = "agent": run our submission on TASK_IDS with the vLLM server (4xL4).
Results land in /kaggle/working/results/<MODE>/ (summary.json, task_results.jsonl,
traces/, logs/, patches/) plus a compact report.csv.

Setup mirrors the official Getting Started notebook.
"""
MODE = "agent"
TASK_IDS = ['fastapi_11355', 'fastapi_12942', 'fastapi_13207', 'fastapi_13537', 'fastapi_13713', 'fastapi_13786', 'fastapi_14099', 'fastapi_14246', 'fastapi_14262', 'fastapi_14266', 'fastapi_14297', 'fastapi_14303', 'fastapi_14306', 'fastapi_14349', 'fastapi_14360', 'fastapi_14361', 'fastapi_14371', 'fastapi_14372', 'fastapi_14419', 'fastapi_14430', 'fastapi_14448', 'fastapi_14455', 'fastapi_14459', 'fastapi_14463', 'fastapi_14482', 'fastapi_14485', 'fastapi_14487', 'fastapi_14512', 'fastapi_14583', 'fastapi_14605', 'fastapi_14609', 'fastapi_14786', 'fastapi_14791', 'fastapi_14953', 'fastapi_14962', 'fastapi_14964', 'fastapi_14978', 'fastapi_14986', 'fastapi_15023', 'fastapi_15030', 'fastapi_15280', 'fastapi_15588', 'fastapi_15589', 'fastapi_15661', 'fastapi_15800', 'fastapi_5077', 'fastapi_5624', 'fastapi_9753', 'rich_2725', 'rich_3006', 'rich_3043', 'rich_3052', 'rich_3061', 'rich_3063', 'rich_3105', 'rich_3180', 'rich_3454', 'rich_3468', 'rich_3470', 'rich_3472', 'rich_3506', 'rich_3518', 'rich_3535', 'rich_3675', 'rich_3676', 'rich_3718', 'rich_3772', 'rich_3777', 'rich_3782', 'rich_3882', 'rich_3930', 'rich_3934', 'rich_3938', 'rich_3942', 'rich_3953', 'rich_4006', 'rich_4070', 'rich_4075', 'rich_4079']  # None = all tasks
CONCURRENCY = 4
AGENT_NAME = "agent_e4b"  # dir inside the g4-agent-kit dataset: agent (31B) or agent_e4b
ROUNDS = 2  # agent mode: run the task list this many times (on-policy data collection)

import asyncio
import contextvars
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for k, v in {
    "TRANSFORMERS_NO_TF": "1", "TRANSFORMERS_NO_FLAX": "1", "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1200", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
    "NCCL_DEBUG": "WARN", "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_TELEMETRY": "False",
    "LITELLM_LOG": "WARNING", "OPENAI_API_KEY": "EMPTY", "LOCAL_API_KEY": "EMPTY",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OTEL_SDK_DISABLED": "true",
}.items():
    os.environ.setdefault(k, v)


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return Path(hits[0])


WHEELHOUSE = find_one("/kaggle/input/**/gemma-4-developer-agent-wheelhouse")
DATA_DIR = find_one("/kaggle/input/**/tasks.jsonl").parent
AGENT_SRC = find_one(f"/kaggle/input/**/g4-agent-kit/**/{AGENT_NAME}/agent.yaml").parent
WORK = Path("/kaggle/working")
RESULTS = WORK / "results" / MODE
print("wheelhouse:", WHEELHOUSE, "\ndata:", DATA_DIR, "\nagent:", AGENT_SRC, flush=True)

# Install the harness wheels (restoring '+cu128' local versions as in the starter notebook).
for pth in glob.glob("/usr/local/lib/python*/*-packages/*cutlass*.pth"):
    try:
        os.unlink(pth)
    except OSError:
        pass
tmp_whl = Path("/tmp/wheelhouse")
tmp_whl.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower():
        continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    if not (tmp_whl / name).exists():
        os.symlink(w, tmp_whl / name)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall",
                *sorted(map(str, tmp_whl.glob("*.whl")))], check=True)
# Test-only packages missing from the Kaggle image (inline_snapshot in 61 fastapi test files,
# dirty_equals in 33). Optional dataset omidhaghverdi/g4-test-deps; --no-deps so pytest and
# rich (a task repo) stay as they are.
TEST_DEPS = sorted(glob.glob("/kaggle/input/**/g4-test-deps/**/*.whl", recursive=True))
if TEST_DEPS:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *TEST_DEPS], check=True)
    r = subprocess.run([sys.executable, "-c", "import inline_snapshot, dirty_equals"],
                       capture_output=True, text=True)
    print("test deps:", "ok" if r.returncode == 0 else r.stderr.strip()[-300:], flush=True)
for name in ("LiteLLM", "litellm", "httpx", "httpcore", "openai", "urllib3", "opentelemetry"):
    logging.getLogger(name).setLevel(logging.WARNING)

import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from adk_eval_core.tracing import SessionTrace
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.results import append_task_result

AGENT_DIR = WORK / "agent"
shutil.rmtree(AGENT_DIR, ignore_errors=True)
shutil.copytree(AGENT_SRC, AGENT_DIR)

tasks = load_tasks(DATA_DIR / "tasks.jsonl")
if TASK_IDS:
    keep = set(TASK_IDS)
    tasks = [t for t in tasks if t.instance_id in keep]
print(f"{len(tasks)} tasks, mode={MODE}, concurrency={CONCURRENCY}", flush=True)

ev = yaml.safe_load((AGENT_DIR / "eval_config.yaml").read_text()).get("evaluation", {})
limits, gen_constraints = build_submission_limits()
models, adapters, server = None, None, None
CUR_TASK = contextvars.ContextVar("cur_task", default=None)  # "<task id>#<label>" of the running task

if MODE == "agent":
    import litellm
    import torch
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    litellm.drop_params = True
    (model_name,) = discover_declared_models(AGENT_DIR)
    model_path = find_one(f"/kaggle/input/**/{model_name}/2")
    adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    amap = getattr(adapters, "adapters", None) or {}
    ranks = [r for i in amap.values() if (r := getattr(i, "rank", None))]
    extra = ("--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}') \
        if model_name == "gemma-4-12b-it-qat-w4a16-ct" else ()
    # Scorer settings from HARNESS_README section 3.1.
    server = VllmServer(VllmConfig(
        model=str(model_path), port=8000, host="127.0.0.1",
        tool_call_parser="gemma4", reasoning_parser="gemma4", max_model_len=32768,
        dtype="bfloat16", gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
        enable_lora=bool(amap), max_loras=max(1, len(amap)),
        max_lora_rank=max(ranks) if ranks else 128, scheduler_reserve_full_isl=False,
        tensor_parallel_size=4 if torch.cuda.device_count() >= 4 else 1,
        startup_timeout=1200, extra_args=extra,
    ), adapter_manifest=adapters)
    t0 = time.time()
    server.start()
    print(f"vLLM ready in {time.time() - t0:.0f}s", flush=True)
    models = server.create_model_registry(aliases=[model_name], model_prefix="openai/", api_key="EMPTY")

    # Record every model request and response exactly as sent to the server (requests.jsonl):
    # the source for on-policy LoRA data (tools/build_rft.py). Never allowed to break a run.
    from google.adk.models import lite_llm as _ll
    _REC = open(WORK / "requests.jsonl", "a")
    _orig_acompletion = _ll.LiteLLMClient.acompletion

    def _plain(o):
        return json.loads(json.dumps(o, default=lambda x: x.model_dump() if hasattr(x, "model_dump") else str(x)))

    async def _recorded_acompletion(self, model, messages, tools, **kwargs):
        resp = await _orig_acompletion(self, model, messages, tools, **kwargs)
        try:
            _REC.write(json.dumps({
                "task": CUR_TASK.get(), "t": time.time(), "model": model,
                "messages": _plain(messages), "tools": _plain(tools),
                "kwargs": _plain({k: v for k, v in kwargs.items() if k not in ("api_key", "headers")}),
                "response": _plain(resp) if hasattr(resp, "model_dump") else None}) + "\n")
            _REC.flush()
        except Exception as exc:
            print("recorder error:", repr(exc)[:200], flush=True)
        return resp

    _ll.LiteLLMClient.acompletion = _recorded_acompletion

cfg = EvalConfig(
    tasks_path=DATA_DIR / "tasks.jsonl", snapshots_dir=DATA_DIR / "snapshots",
    results_dir=RESULTS, submission_dir=AGENT_DIR, models=models, sandbox="subprocess",
    timeout_seconds=int(ev.get("timeout_seconds", 300)), verification_timeout_seconds=300,
    max_time_minutes=float(ev.get("max_time_minutes", 60)), max_tool_calls=int(ev.get("max_tool_calls", 100)),
    max_turns=ev.get("max_turns"), limits=limits, generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                                                    token_threshold=14336, event_retention_size=5),
    graph_dir=str(DATA_DIR / "graphs"), embeddings_dir=str(DATA_DIR / "embeddings"),
    wheels_dir=DATA_DIR / "wheels", verbose=False,
)


def make_evaluator(patch_source):
    e = Evaluator(cfg)
    if patch_source is not None:
        async def fixed_patch(task, *a, **kw):
            return patch_source(task), None, SessionTrace()
        e._run_agent_sandbox = fixed_patch
    return e


async def run_all(evaluator, label):
    sem = asyncio.Semaphore(CONCURRENCY)
    rows = []

    async def one(i, task):
        async with sem:
            t0 = time.time()
            CUR_TASK.set(f"{task.instance_id}#{label}")
            try:
                r = await evaluator.evaluate_task(task=task, task_index=i, total_tasks=len(tasks))
                # Writes patches/, test_outputs/ and task_results.jsonl under results/<label>/.
                append_task_result(r, WORK / "results" / label)
                tail = (r.test_output or "").strip().split("\n")[-1:]
                row = dict(id=task.instance_id, repo=task.repo, resolved=bool(r.resolved),
                           patch_chars=len(r.agent_patch or ""), tool_calls=getattr(r, "tool_calls", None),
                           seconds=round(time.time() - t0, 1), error=(r.error or "")[:300],
                           test_exit=getattr(r, "test_exit_code", None), test_tail=tail[0][:200] if tail else "")
            except Exception as exc:  # keep the run going; record the failure
                row = dict(id=task.instance_id, repo=task.repo, resolved=False, patch_chars=0,
                           tool_calls=None, seconds=round(time.time() - t0, 1), error=repr(exc)[:300])
            rows.append(row)
            print(f"[{label} {len(rows)}/{len(tasks)}] {row['id']:<22} resolved={row['resolved']} "
                  f"{row['seconds']}s {row['error'][:120]}", flush=True)

    await asyncio.gather(*(one(i, t) for i, t in enumerate(tasks, 1)))
    return rows


import pandas as pd

t_start = time.time()
if MODE == "gold":
    gold = asyncio.run(run_all(make_evaluator(lambda t: t.patch), "gold"))
    empty = asyncio.run(run_all(make_evaluator(lambda t: ""), "empty"))
    df = pd.DataFrame(gold).merge(pd.DataFrame(empty)[["id", "resolved"]].rename(
        columns={"resolved": "empty_resolved"}), on="id")
    df["sound"] = df["resolved"] & ~df["empty_resolved"]
    df.to_csv(WORK / "soundness.csv", index=False)
    print(df.groupby("repo")[["resolved", "empty_resolved", "sound"]].sum())
    print(f"sound tasks: {int(df['sound'].sum())}/{len(df)}")
else:
    # Agent tasks run one at a time, like the scorer (run_command blocks the event loop).
    rows = []
    for rnd in range(1, ROUNDS + 1):
        label = "agent" if rnd == 1 else f"agent_r{rnd}"
        rows += [dict(r, round=rnd, label=label) for r in asyncio.run(run_all(make_evaluator(None), label))]
    df = pd.DataFrame(rows)
    df.to_csv(WORK / "report.csv", index=False)
    print(df.groupby("repo")["resolved"].agg(["sum", "count"]))
    print(f"resolved {int(df['resolved'].sum())}/{len(df)}; mean {df['seconds'].mean():.0f}s/task; "
          f"projected 120 tasks: {df['seconds'].mean() * 120 / 3600:.2f} h")
    if server is not None:
        server.stop()
print(f"total wall time {(time.time() - t_start) / 60:.1f} min")
