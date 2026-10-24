"""Compile a submission directory with the official adk-submission compiler
using stub tools, and print the resulting agent tree."""
import sys
import adk_submission as a


TOOLS = ["run_command", "submit_patch", "get_status", "read_file", "edit_file", "write_file",
         "get_code_neighbors", "search_similar_code", "get_code_subgraph"]


def make(name):
    def f(**kw):
        return "{}"
    f.__name__ = name
    return f


sub = sys.argv[1]
a.validate_directory(sub)
models = a.discover_declared_models(sub)
print("models:", models)
reg = a.ModelRegistry()
for m in models:
    reg.register(m, m)
agent = a.compile_submission(sub, {n: make(n) for n in TOOLS}, reg)


def show(ag, d=0):
    tools = [getattr(t, "name", type(t).__name__) for t in getattr(ag, "tools", [])]
    print("  " * d + f"{type(ag).__name__} {ag.name} tools={tools}")
    gcc = getattr(ag, "generate_content_config", None)
    if gcc:
        print("  " * d + "  gen:", gcc.model_dump(exclude_none=True))
    print("  " * d + f"  instruction chars: {len(getattr(ag, 'instruction', '') or '')}")
    for s in getattr(ag, "sub_agents", []):
        show(s, d + 1)


show(agent)
print("OK")
