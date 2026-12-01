"""One loop with the F-term coefficient i left free and fibre-SL(2) covariance imposed.

    PYTHONPATH=. python3 research/checks/covariant_one_loop.py [su2|sl3] [L]
"""
import sys, pickle
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.coeffs import i_scalar
from assoc.csolve import solve_sparse
from assoc.paper import Paper, covariance_rows

z = (0, 0)
g = sl(3) if (len(sys.argv) > 1 and sys.argv[1] == 'sl3') else su2_eps()
L = int(sys.argv[2]) if len(sys.argv) > 2 else 3
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
P = Paper(g, 1, mode={'i': 'free'})
jac = []
for ty in product(('J', 'Jt', 'E', 'F'), repeat=3):
    if ty.count('J') >= 2:
        jac += P.equations(product(*[P.gens(x, labels) for x in ty]))
cov = []
for g1 in P.gens('J', labels):
    for g2 in P.gens('J', labels):
        cov += [row for _, row in covariance_rows(P, g1, g2)]
inr = lambda k: k[2] in labels and k[3] in labels
for name, rows in (("associativity only", jac), ("associativity + SL(2) covariance", jac + cov)):
    sol, free, bad = solve_sparse(rows)
    fi = [k for k in free if inr(k)]
    print(f"{g.name}, |t|<={L}, {name}: consistent={not bad}; free in range: " +
          ", ".join(f"{n}:{sum(1 for k in fi if k[0]==n)}" for n in ('i', 'b', 'c')), flush=True)
if not bad:
    # compare the covariant i with the printed one: basis tensor vs K^{d}_{ab}
    (lab, ten), = [b for b in P.basis2(1)][:1]
    ab, lst = next(iter(ten.items()))
    ds, tv = lst[0]
    x = dict(g.chain(1)[ab])[ds] / tv
    diffs = {}
    for k, v in sol.items():
        if k[0] == 'i' and inr(k) and k[4] == lab and set(v) <= {None}:
            new = v.get(None, 0) / x
            old = i_scalar(1, k[2], k[3], k[5])
            if new != old:
                diffs[(k[2], k[3], k[5])] = (old, new)
    print(f"   i^(1) entries (in range, determined) differing from the printed formula: {len(diffs)}")
    byK = {}
    for (t, r, ks), (old, new) in sorted(diffs.items()):
        byK.setdefault((t[0] + r[0], t[1] + r[1]), []).append((t, r, ks, old, new))
    for K in sorted(byK)[:4]:
        for t, r, ks, old, new in byK[K][:12]:
            print(f"      total {K}: t={t} r={r} k={ks}: printed {old}  covariant {new}  difference {new-old}")
    pickle.dump({k: v.get(None, 0) for k, v in sol.items() if set(v) <= {None}}, open(sys.argv[3], 'wb')) if len(sys.argv) > 3 else None
