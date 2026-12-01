"""Compare the engine's sl(3) two-loop solution with the 'nonzero d/e' handoff table.

Needs the cached solution written by
    SOFT_CACHE=<file> PYTHONPATH=. python3 research/checks/soft_sl3.py sl3 48 1
Asks: is there a member of the engine's solution family whose simple-pole tensors C_(t,r)
(coefficient of :dJt_d[0] Jt_e[0]:) lie in the handoff's five even tensors
    C = 6(c1 K^{de} + c2 K^{ed}) - 3(e1 I + e2 S + e3 G),
and whose soft double pole is  sig X_a X_b + tau K_ab K^{de} X_d X_e + chi K_ab^{de} X_d X_e ?
All pairs are fitted jointly, since they share the family's free parameters.

    PYTHONPATH=. python3 research/checks/compare_handoff.py <cache file>
"""
import pickle, sys
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.csolve import solve_sparse
from assoc.paper import Paper

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


z, K = (0, 0), (2, 2)
g = sl(3)
P = Paper(g, 2, mode=PRINTED)
sol, free, bad = pickle.load(open(sys.argv[1], 'rb'))
ks = (z, z)
ch = {ab: dict(lst) for ab, lst in g.chain(2).items()}


def engine_tensor(kind, t, r):
    T = {}
    for lab, ten in P.basis2(2):
        key = (kind, 2, t, r, lab, ks)
        form = dict(sol[key]) if key in sol else ({key: Fr(1)} if key in free else {})
        for (a, b), lst in ten.items():
            for ds, tv in lst:
                row = T.setdefault((a, b) + ds, {})
                for fk, fv in form.items():
                    row[fk] = row.get(fk, 0) + tv * fv
    return T


def five(a, b, d, e):
    return {'c1': 6 * ch.get((a, b), {}).get((d, e), 0), 'c2': 6 * ch.get((a, b), {}).get((e, d), 0),
            'e1': -3 * int(a == d and b == e), 'e2': -3 * int(a == e and b == d), 'e3': -3 * g.Kdn[a][b] * g.Kup[d][e]}


pairs = [((1, 1), (1, 1)), ((2, 0), (0, 2)), ((0, 2), (2, 0)), ((1, 2), (1, 0)), ((1, 0), (1, 2)), ((2, 1), (0, 1)), ((0, 1), (2, 1))]
rows = []
for t, r in pairs:
    T = engine_tensor('c', t, r)
    for x in product(range(g.dim), repeat=4):
        row = {('phi', fk): v for fk, v in T.get(x, {}).items() if fk is not None}
        row[None] = T.get(x, {}).get(None, 0)
        for n, v in five(*x).items():
            if v != 0:
                row[(n, t, r)] = -v
        rows.append(row)
# soft double pole (symmetrised in the two equal-mode outputs)
T = engine_tensor('b', z, K)
for x in product(range(g.dim), repeat=4):
    a, b, d, e = x
    y = (a, b, e, d)
    row = {}
    for src in (x, y):
        for fk, v in T.get(src, {}).items():
            k2 = None if fk is None else ('phi', fk)
            row[k2] = row.get(k2, 0) + v / 2
    row['sig'] = -Fr(int(a == d and b == e) + int(a == e and b == d), 2)
    row['tau'] = -g.Kdn[a][b] * g.Kup[d][e]
    row['chi'] = -(ch.get((a, b), {}).get((d, e), 0) + ch.get((a, b), {}).get((e, d), 0)) / 2
    rows.append(row)


def report(name, extra):
    s2, f2, bad2 = solve_sparse(rows + extra)
    print(f"{name}: {'possible' if not bad2 else 'IMPOSSIBLE'}")
    if bad2:
        return
    def show(k):
        if k in s2:
            v = s2[k]
            dep = [kk for kk, c in v.items() if kk is not None and c != 0]
            named = [f"({v[kk]})*{kk if isinstance(kk, str) else kk[0]+str(kk[1:])}" for kk in dep if not (isinstance(kk, tuple) and kk[0] == 'phi')]
            nphi = sum(1 for kk in dep if isinstance(kk, tuple) and kk[0] == 'phi')
            return str(v.get(None, 0)) + "".join(" + " + x for x in named) + (f" + [{nphi} family dirs]" if nphi else "")
        return "free"
    print("   soft double pole:  sig =", show('sig'), "  tau =", show('tau'), "  chi =", show('chi'))
    for t, r in pairs:
        print(f"   C_({t},{r}): " + ", ".join(f"{n}={show((n, t, r))}" for n in ('c1', 'c2', 'e1', 'e2', 'e3')))


report("five even tensors, soft pole unrestricted", [])
report("handoff gauge: tau = chi = 0", [{'tau': Fr(1)}, {'chi': Fr(1)}])
report("chi = 0 only", [{'chi': Fr(1)}])
