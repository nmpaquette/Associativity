"""The universal minimal two-loop double pole of 'full_b_double_pole_paper_notation.tex'
(eq. full-b-front-minimal), for a simple factor with nu = 2h - T(R):

    b_lambda^(2)_((1,1),(1,1))[0,0]^{de}_{ab}
        = u^2 [ nu/24 (K^{de}_{ab} + K^{ed}_{ab}) - lambda^2/12 (delta_a^d delta_b^e + delta_a^e delta_b^d)
                - lambda^2/36 K_ab K^{de} ],      and  -2 times this at ((2,0),(0,2)),

against the engine: sl(2) with N_f = 0, 1, 2, 3, 8 flavours (lambda^2 = 8 - N_f) and sl(3) axion only.

    PYTHONPATH=. python3 research/checks/universal_b2.py [research/engine]
"""
import os, pickle, sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.matter import PaperMatter
from assoc.paper import Paper
from assoc.solve import operator_terms, solve_order, uniqueness

z = (0, 0)


def predicted(P, a, b, fac):
    g = P.g
    nu, lam_sq = P.colour, -3 * P.lam2                  # lam2 = -lambda^2/3
    ch = {ab: dict(l) for ab, l in g.chain(2).items()}
    out = {}
    for d, e in product(range(g.dim), repeat=2):
        v = (Fr(nu, 24) * (ch.get((a, b), {}).get((d, e), 0) + ch.get((a, b), {}).get((e, d), 0))
             - lam_sq / 12 * (int(a == d and b == e) + int(a == e and b == d))
             - lam_sq / 36 * g.Kdn[a][b] * g.Kup[d][e]) * fac
        if v:
            mono = P.alg.sort([(('Jt', d, z), 0), (('Jt', e, z), 0)])
            out[mono] = out.get(mono, 0) + v
    return {k: v for k, v in out.items() if v != 0}


def compare(name, P, sol):
    n = bad = 0
    for (t, r), fac in ((((1, 1), (1, 1)), 1), (((2, 0), (0, 2)), -2), (((0, 2), (2, 0)), -2)):
        for a, b in product(range(P.g.dim), repeat=2):
            mine = {m: row[None] for (q, m), row in operator_terms(P, sol, t, r, a, b).items() if q == 2}
            pred = predicted(P, a, b, fac)
            for mono in set(mine) | set(pred):
                n += 1
                bad += mine.get(mono, 0) != pred.get(mono, 0)
    print(f"{name}: nu = {P.colour}, lambda^2 = {-3 * P.lam2}: {n} double-pole coefficients; differ {bad}", flush=True)


g = sl(2)
for nf in (0, 1, 2, 3, 8):
    mk = (lambda gg, N, **kw: Paper(gg, N, **kw)) if nf == 0 else \
         (lambda gg, N, nf=nf, **kw: PaperMatter(gg, N, nf, lam2=-Fr(8 - nf) / 3, **kw))
    P, sol, free, bad, _ = solve_order(g, 2, [(2, 2), (2, 3), (3, 2)], make=mk)
    assert not bad and uniqueness(P, sol, (2, 2))[1] == 0
    compare(f"sl(2), N_f = {nf}", P, sol)

if len(sys.argv) > 1 and os.path.exists(os.path.join(sys.argv[1], "two_loop_sl3_6.pkl")):
    class Known(dict):
        def __contains__(self, k):
            return True
        def __getitem__(self, k):
            return {None: self.get(k, Fr(0))}
    compare("sl(3), axion only", Paper(sl(3), 2), Known(pickle.load(open(os.path.join(sys.argv[1], "two_loop_sl3_6.pkl"), 'rb'))))
