"""Two loops with the general engine (no hand-derived projection).

All of f, a, i, j, g, h, k, l and the one-loop b, c are taken from the paper; the two-loop
b, c are unknown; gauge: no loop terms in J J when a label is 0.  The result for c is
compared with the hand-derived system in assoc/csolve.py for both signs of the j-terms
(SJ = +1: eq. (B.44);  SJ = -1: eq. (B.40), whose solution is (B.41)-(B.42)).

    PYTHONPATH=. python3 research/checks/engine_two_loop.py [su2|sl3] [L] [chain|general]
"""
import sys, time
from itertools import product
from assoc import csolve
from assoc.algebra import su2_eps, sl
from assoc.csolve import solve, solve_c
from assoc.paper import Paper

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


z = (0, 0)
g = sl(3) if (len(sys.argv) > 1 and sys.argv[1] == 'sl3') else su2_eps()
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
cb = sys.argv[3] if len(sys.argv) > 3 else 'chain'
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
P = Paper(g, 2, cbasis=cb, mode=PRINTED)
rows = []
for ty in product(('J', 'Jt', 'E', 'F'), repeat=3):
    if ty.count('J') >= 2:
        t0 = time.time()
        r = P.equations(product(P.gens(ty[0], labels), P.gens(ty[1], labels), P.gens(ty[2], labels)))
        print(f"  {ty}: rows={len(r)} with no unknowns={sum(1 for x in r if set(x) == {None})} [{time.time()-t0:.0f}s]", flush=True)
        rows += r
rows = [{k: v for k, v in r.items() if k is None or not (k[2] == z or k[3] == z)} for r in rows]
t0 = time.time()
sol, free, bad = solve(rows)
print(f"{g.name} two loops, |t|<={L}, basis={cb}: rows={len(rows)} consistent={not bad} free={len(free)} [{time.time()-t0:.0f}s]")

def val(key):
    v = sol.get(key)
    if v is None:
        return 'free' if key in free else 0
    return v.get(None, 0) if set(v) <= {None} else 'depends on free'

if cb == 'chain':
    for sj in (+1, -1):
        csolve.SJ = sj
        nb = n = 0
        for t in labels:
            for r in labels:
                if t == z or r == z or t > r:
                    continue
                s2, f2, bad2 = solve_c(g, 2, t, r)
                for key, v in s2.items():
                    if key[0] not in labels or key[1] not in labels:
                        continue
                    hand = v.get(None, 0) if set(v) <= {None} else 'depends on free'
                    eng = val(('c', 2) + key)
                    n += 1
                    if eng != hand:
                        nb += 1
                        if nb <= 6:
                            print(f"     SJ={sj:+d} {key}: engine {eng}  hand-derived {hand}")
        print(f"  compare with csolve, SJ={sj:+d}: {n} values, {nb} differ")
    csolve.SJ = 1
