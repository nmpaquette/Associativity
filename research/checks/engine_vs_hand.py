"""Which sign of the j-terms does the general engine give in the two-loop c equation?

Same equation as assoc/csolve.py: eq. (3.4) with third operator J_c[0], poles (1,1), projected
on Jt-only operators, chain ansatz for c, no loop terms when a label is 0.  The engine applies
the Wick rules mechanically; csolve uses the hand-derived terms T1..T5 with SJ = +1 (B.44)
or SJ = -1 (B.40).

    PYTHONPATH=. python3 research/checks/engine_vs_hand.py
"""
from itertools import product
from assoc import csolve
from assoc.algebra import su2_eps
from assoc.csolve import solve, solve_c
from assoc.paper import Paper

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


z = (0, 0)
g = su2_eps()
P = Paper(g, 2, cbasis='chain', mode=PRINTED)
pairs = [((1, 1), (1, 1)), ((2, 0), (0, 2)), ((1, 2), (1, 0)), ((2, 1), (0, 1)), ((2, 1), (1, 1)),
         ((1, 2), (2, 1)), ((2, 2), (1, 1)), ((3, 0), (0, 2)), ((2, 2), (1, 0))]
tot = {+1: 0, -1: 0}
n = 0
for t, r in pairs:
    rows = []
    for T, R in ((t, r), (r, t)) if t != r else ((t, r),):
        for a, b, c in product(range(3), repeat=3):
            el = P.alg.jacobi(('J', a, T), ('J', b, R), ('J', c, z), 4).get((1, 1), {})
            by = {}
            for (mono, u), v in el.items():
                if all(l[0][0] == 'Jt' for l in mono):
                    by.setdefault(mono, {})[u] = v
            rows += list(by.values())
    rows = [{k: v for k, v in row.items() if k is None or not (k[2] == z or k[3] == z)} for row in rows]
    sol, free, bad = solve(rows)
    eng = {k[2:]: (v.get(None, 0) if set(v) <= {None} else 'free-dep') for k, v in sol.items() if k[0] == 'c'}
    line = f"{t},{r}: engine consistent={not bad}"
    for sj in (+1, -1):
        csolve.SJ = sj
        s2, f2, bad2 = solve_c(g, 2, t, r)
        hand = {k: (v.get(None, 0) if set(v) <= {None} else 'free-dep') for k, v in s2.items()}
        keys = set(eng) | set(hand)
        diff = sum(1 for k in keys if eng.get(k, 0) != hand.get(k, 0))
        tot[sj] += diff
        line += f"  | SJ={sj:+d}: {diff}/{len(keys)} differ"
    n += 1
    print(line, flush=True)
csolve.SJ = 1
print("total differing values:  SJ=+1 (B.44):", tot[1], "   SJ=-1 (B.40):", tot[-1])
