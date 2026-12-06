"""One loop with the general engine: all J, Jt, E, F triples with >= 2 J's.  f, a, i, j, g, h, k, l
are the closed forms; b, c are unknown on a general tensor basis and solved for, with no loop terms
when a label is 0.  The solution is compared with b = -det(t, r)/6, c = b/2.

    PYTHONPATH=. python3 research/checks/engine_one_loop.py [su2|sl3] [L]
"""
import sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.linsolve import solve
from assoc.paper import Paper

z = (0, 0)
g = sl(3) if (len(sys.argv) > 1 and sys.argv[1] == 'sl3') else su2_eps()
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
P = Paper(g, 1)
rows = []
for ty in product(('J', 'Jt', 'E', 'F'), repeat=3):
    if ty.count('J') >= 2:
        rows += P.equations(product(P.gens(ty[0], labels), P.gens(ty[1], labels), P.gens(ty[2], labels)))
gauge = lambda k: k[2] == z or k[3] == z
rows = [{k: v for k, v in r.items() if k is None or not gauge(k)} for r in rows]
t0 = time.time()
sol, free, bad = solve(rows)
print(f"{g.name}: rows={len(rows)} consistent={not bad} free={len(free)} [{time.time()-t0:.0f}s]")
print("free kinds:", sorted({k[0] for k in free}), " free with both labels in range:",
      sum(1 for k in free if k[2] in labels and k[3] in labels))
# normalisation of the single rank-1 basis tensor relative to 2 h^vee K^d_ab
(lab, ten), = P.basis2(1)
ab, lst = next(iter(ten.items()))
ds, tv = lst[0]
kv = dict(g.chain(1)[ab])[ds] * 2 * g.hvee
x = kv / tv
nbad = 0
for t in labels:
    for r in labels:
        if t == z or r == z:
            continue
        for name, pred in (('c', Fr(t[1] * r[0] - t[0] * r[1], 12)), ('b', Fr(t[1] * r[0] - t[0] * r[1], 6))):
            ks = (tuple(a + b - 1 for a, b in zip(t, r)),)
            if min(ks[0]) < 0:
                continue
            key = (name, 1, t, r, lab, ks)
            v = sol.get(key)
            if v is None:
                val = 'free' if key in free else 0
            else:
                val = v.get(None, 0) if set(v) <= {None} else 'depends on free'
            ok = (val == pred * x)
            nbad += not ok
            if not ok:
                print("   MISMATCH", key[:4], "engine:", val, " paper:", pred * x)
print("b, c compared with the closed one-loop values: mismatches =", nbad)
