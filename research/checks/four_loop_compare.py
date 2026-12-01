"""Compare the engine's four-loop su(2) solution at label total (4,4) with the analytic minimal
m = 4 tensors of 'research/analytic work/bc_analytic_formulas_paper_notation.tex' (written there for sl(3)).

The sl(3) formula is split into groups of terms and each group is given an unknown multiplier:
    c:  x1 * chains  +  x2 * K^{d3d4}(13 K^{d1d2}_{ab} + 7 K^{d2d1}_{ab})/80-type  +  x3 * K^{d1d2} K^{d3d4}_{ab}
        +  x4 * K^{d1e}(delta_a^{d2} K_{eb}^{d3d4} - delta_b^{d2} K_{ea}^{d3d4})
    b:  y1 * Sym chain  +  y2 * Sym K^{d1d2}_{ab} K^{d3d4}
The multipliers are then solved for.  If the split 'chains ~ 2h, everything else ~ lam-hat^2' of
two and three loops persists, su(2) needs x1 = y1 = (2h)/6 = 2/3 and the others = lam2/(-3) = 8/9.

    PYTHONPATH=. python3 research/checks/four_loop_compare.py research/engine
"""
import os, pickle, sys
from fractions import Fraction as Fr
from itertools import product
from math import factorial
from assoc.algebra import su2_eps
from assoc.csolve import solve_sparse
from assoc.paper import Paper
from assoc.solve import known_from, operator_terms

d0 = sys.argv[1]
g = su2_eps()
D = range(g.dim)
z = (0, 0)
known = {}
for N in (2, 3):
    sol, free = pickle.load(open(os.path.join(d0, f"four_loop_test_su2_order{N}.pkl"), 'rb'))
    known.update(known_from(sol, free, N))
sol4, free4 = pickle.load(open(os.path.join(d0, "four_loop_test_su2_order4.pkl"), 'rb'))
P = Paper(g, 4, known=known)
ch = {n: {ab: dict(l) for ab, l in g.chain(n).items()} for n in (2, 4)}
K = lambda a, b, *ds: ch[len(ds)].get((a, b), {}).get(tuple(ds), 0)
Kup = g.Kup
phi = lambda t: Fr((-1) ** t[1] * factorial(t[0]) * factorial(t[1]), 24)

C_GROUPS = {
    'x1 chains': lambda a, b, d1, d2, d3, d4: -Fr(1, 120) * (7 * K(a, b, d1, d2, d3, d4) + 9 * K(a, b, d2, d1, d3, d4)
                                                             + 11 * K(a, b, d2, d3, d1, d4) + 13 * K(a, b, d2, d3, d4, d1)),
    'x2 K^{34}(13K^{12}+7K^{21})': lambda a, b, d1, d2, d3, d4: -Fr(1, 80) * Kup[d3][d4] * (13 * K(a, b, d1, d2) + 7 * K(a, b, d2, d1)),
    'x3 K^{12}K^{34}_{ab}': lambda a, b, d1, d2, d3, d4: -Fr(1, 4) * Kup[d1][d2] * K(a, b, d3, d4),
    'x4 K delta K': lambda a, b, d1, d2, d3, d4: Fr(1, 4) * sum(Kup[d1][e] * ((a == d2) * K(e, b, d3, d4) - (b == d2) * K(e, a, d3, d4)) for e in D),
}
B_GROUPS = {
    'y1 chain': lambda a, b, d1, d2, d3, d4: -Fr(1, 6) * K(a, b, d1, d2, d3, d4),
    'y2 K^{12}_{ab}K^{34}': lambda a, b, d1, d2, d3, d4: -Fr(1, 4) * K(a, b, d1, d2) * Kup[d3][d4],
}


def op_of(tens, a, b, pole, fac):
    out = {}
    for ds in product(D, repeat=4):
        v = tens(a, b, *ds) * fac
        if v:
            mono = P.alg.sort([(('Jt', d, z), 1 if (pole == 1 and i == 0) else 0) for i, d in enumerate(ds)])
            out[mono] = out.get(mono, 0) + v
    return out


for name, pole, groups in (("simple pole c", 1, C_GROUPS), ("double pole b", 2, B_GROUPS)):
    rows, nz = [], 0
    for x in range(5):
        t, r = (x, 4 - x), (4 - x, x)
        for a, b in product(D, repeat=2):
            mine = {m: row[None] for (q, m), row in operator_terms(P, sol4, t, r, a, b).items() if q == pole}
            pred = {gname: op_of(tens, a, b, pole, phi(t)) for gname, tens in groups.items()}
            for mono in set(mine) | {m for p in pred.values() for m in p}:
                row = {gname: p.get(mono, 0) for gname, p in pred.items() if p.get(mono, 0) != 0}
                row[None] = -mine.get(mono, 0)
                nz += mono in mine
                rows.append(row)
    s2, f2, bad = solve_sparse(rows)
    print(f"{name}: {nz} non-zero engine coefficients over all five splits of (4,4), {len(rows)} equations: "
          + ("NOT reproducible by rescaling the groups" if bad else "reproduced exactly with multipliers"))
    if not bad:
        for gname in groups:
            if gname in s2:
                v = s2[gname]
                print(f"      {gname:32s} = {v.get(None, 0)}" + "".join(f" + ({c})*[{k}]" for k, c in v.items() if k is not None and c != 0))
            else:
                print(f"      {gname:32s} = undetermined (su(2) relation among the groups)")
print("for reference: 2h/6 =", Fr(2 * g.hvee, 6), "  lam2/(-3) =", P.lam2 / -3, "  (2h/6)*(lam2/-3) =", Fr(2 * g.hvee, 6) * P.lam2 / -3)
