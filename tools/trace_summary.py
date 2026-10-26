"""Per-task summary of agent traces: tool-call counts, toolkit failures, first edit time.

usage: python3 tools/trace_summary.py runs/<kernel>/results/agent/traces
"""
import json,sys,glob,os,re
from collections import Counter
for f in sorted(glob.glob(sys.argv[1]+'/trace_*.json')):
    d=json.load(open(f)); tid=os.path.basename(f)[6:-5]
    calls=[]; 
    for s in d['steps']:
        if s['source']!='agent': continue
        obs=str((s.get('observation') or {}).get('content',''))
        for c in s.get('tool_calls') or []:
            calls.append((c['extra'].get('elapsed_s',0),c['function_name'],json.dumps(c['arguments']),obs))
    cnt=Counter(c[1] for c in calls)
    tk=[c for c in calls if '/tmp/t/' in c[2]]; tkfail=[c for c in tk if 'No such file' in c[3]]
    edits=[c for c in calls if re.search(r"edit\.py|sed -i|open\(.*'w'|write_text|> src/|cat > src",c[2])]
    first_edit=edits[0][0] if edits else None
    dup=sum(v-1 for v in Counter(c[1]+c[2] for c in calls).values() if v>1)
    errs=sum('"status": "error"' in c[3] for c in calls)
    rsk=[c for c in calls if 'run_skill_script' in c[2] and c[1]=='run_command']
    ag=[s for s in d['steps'] if s['source']=='agent']
    raw=sum('<|tool_call>' in (s.get('message') or '') for s in ag)  # tool call written as text
    text_end=bool(ag) and not ag[-1].get('tool_calls')
    print(f"{tid:<15} calls={len(calls):>2} {dict(cnt)} toolkit_calls={len(tk)} toolkit_fail={len(tkfail)} skill_in_shell={len(rsk)} first_edit={first_edit and round(first_edit)}s dup_calls={dup} err_results={errs} submit={'submit_patch' in cnt} pip={sum('pip install' in c[2] for c in calls)} raw_toolcall_text={raw} ended_with_text={text_end}")
