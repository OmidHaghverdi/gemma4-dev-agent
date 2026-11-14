import csv, os, re, sys, itertools, random
from collections import Counter, defaultdict

def norm(patch):
    """file -> (frozenset(removed), frozenset(added)), source files only, whitespace-insensitive."""
    out = {}; cur = None
    for l in patch.splitlines():
        if l.startswith('+++ b/'):
            cur = l[6:].strip()
            if not cur.endswith('.py') or re.search(r'(^|/)(tests?|testing)/|test_|_test\.py|repro|reproduce|conftest|scratch|check', cur): cur = None
            else: out[cur] = (set(), set())
        elif cur and l.startswith('-') and not l.startswith('---'):
            s = re.sub(r'\s+', '', l[1:]);  s and not s.startswith('#') and out[cur][0].add(s)
        elif cur and l.startswith('+') and not l.startswith('+++'):
            s = re.sub(r'\s+', '', l[1:]);  s and not s.startswith('#') and out[cur][1].add(s)
    return {f: (frozenset(a), frozenset(b)) for f, (a, b) in out.items() if a or b}

def sim(p, q):
    if not p or not q: return 0.0
    if set(p) != set(q): return 0.0
    num = den = 0
    for f in p:
        A = p[f][0] | {'+' + x for x in p[f][1]}; B = q[f][0] | {'+' + x for x in q[f][1]}
        num += len(A & B); den += len(A | B)
    return num / den if den else 0.0

def load(run):
    rows = {r['id']: r['resolved'].lower() == 'true' for r in csv.DictReader(open(f'runs/{run}/report.csv'))}
    P = {}
    for t in rows:
        f = f'runs/{run}/results/agent/patches/{t}.patch'
        P[t] = norm(open(f, errors='replace').read()) if os.path.exists(f) else {}
    return rows, P

def simulate(runs, thr=0.5):
    data = [load(r) for r in runs]
    tasks = sorted(data[0][0])
    exp = 0.0; rows = []
    for t in tasks:
        cands = [(d[1][t], d[0][t]) for d in data]          # (patch, resolved)
        nonempty = [c for c in cands if c[0]]
        if not nonempty: rows.append((t, 0, 'no patch', 0.0)); continue
        # greedy clustering
        clusters = []
        for c in nonempty:
            for cl in clusters:
                if sim(cl[0][0], c[0]) >= thr: cl.append(c); break
            else: clusters.append([c])
        top = max(len(cl) for cl in clusters)
        best = [cl for cl in clusters if len(cl) == top]
        # winner = first member of a top cluster; ties between clusters -> uniform
        p = sum(1.0 if cl[0][1] else 0.0 for cl in best) / len(best)
        exp += p
        rows.append((t, sum(c[1] for c in cands), ' '.join(f"{len(cl)}{'✓' if cl[0][1] else '✗'}" for cl in sorted(clusters, key=len, reverse=True)), p))
    return exp, rows

for name, runs in (('E4B', ['g4-panel24-e4b-oct31', 'g4-panel24-e4b2try', 'g4-panel24-e4bmx', 'panel24-e4b-v3']),
                   ('31B', ['g4-panel24-31b', 'g4-panel24-v24', 'g4-panel24-v24loc'])):
    singles = [sum(load(r)[0].values()) for r in runs]
    for thr in (0.99, 0.5, 0.3):
        exp, rows = simulate(runs, thr)
        print(f"{name}: single runs {singles} mean {sum(singles)/len(singles):.1f}; plurality vote (sim>={thr}) expected {exp:.2f}")
    exp, rows = simulate(runs, 0.5)
    for t, k, cl, p in rows:
        if k or 'no patch' not in cl: print(f"   {t:15s} solved_in={k}/{len(runs)}  clusters: {cl:22s} P(vote correct)={p:.2f}")
