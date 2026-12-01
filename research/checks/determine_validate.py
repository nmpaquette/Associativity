"""Validate assoc/determine.py (direct determination of the full J J poles) against the engine's
exact solutions of the complete J J J + covariance systems.

    PYTHONPATH=. python3 research/checks/determine_validate.py research/engine [su2] [matter] [sl3]
"""
import os, pickle, sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl, su2_eps
from assoc.determine import Determiner
from assoc.matter import PaperMatter
from assoc.paper import Paper
from assoc.solve import known_from, operator_terms, pairs_with_total, solve_order, uniqueness

cache = sys.argv[1]
what = set(sys.argv[2:]) or {'su2', 'matter', 'sl3'}


class Known(dict):
    def __contains__(self, k):
        return True
    def __getitem__(self, k):
        return {None: self.get(k, Fr(0))}


def compare(tag, D, P, sol, m, totals):
    for T in totals:
        t0 = time.time()
        n = bad = 0
        for t, r in pairs_with_total(T):
            for a, e in product(range(P.g.dim), repeat=2):
                mine = D.poles(m, t, r, a, e)
                eng = {}
                for (q, mono), row in operator_terms(P, sol, t, r, a, e).items():
                    eng.setdefault(q, {})[mono] = row[None]
                for pole in (1, 2):
                    x = {k[0]: v for k, v in mine[pole].items()}
                    y = eng.get(pole, {})
                    for mono in set(x) | set(y):
                        n += 1
                        bad += x.get(mono, 0) != y.get(mono, 0)
        print(f"{tag}: {m} loops, total {T}: {n} coefficients (both poles); differ {bad}  [{time.time()-t0:.0f}s]", flush=True)


if 'su2' in what:
    g = su2_eps()
    known = {}
    stages = [(2, [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2), (3, 4), (4, 3), (4, 4)]),
              (3, [(3, 3), (3, 4), (4, 3), (4, 4)]), (4, [(4, 4)])]
    for lf in (0, 1):
        D = Determiner(g, lower_first=lf)
        known = {}
        for m, totals in stages:
            sol, free = pickle.load(open(os.path.join(cache, f"four_loop_test_su2_order{m}.pkl"), 'rb'))
            compare(f"su(2) axion only, lowering {lf}", D, Paper(g, m, known=dict(known)), sol, m, totals if lf == 0 else totals[-1:])
            known.update(known_from(sol, free, m))

if 'matter' in what:
    g = sl(2)
    for nf in (3, 8):
        mk = lambda gg, N, nf=nf, **kw: PaperMatter(gg, N, nf, lam2=-Fr(8 - nf) / 3, **kw)
        D = Determiner(g, make=mk)
        P, sol, free, bad, _ = solve_order(g, 2, [(2, 2), (2, 3), (3, 2)], make=mk)
        assert not bad
        compare(f"sl(2), N_f = {nf}", D, P, sol, 2, [(2, 2), (2, 3), (3, 2)])
        known2 = known_from(sol, free, 2)
        P2, sol2, free2, bad2, _ = solve_order(g, 2, [(3, 3), (2, 4), (4, 2)], make=mk)
        known2.update(known_from(sol2, free2, 2))
        P3, sol3, free3, bad3, _ = solve_order(g, 3, [(3, 3)], known=known2, make=mk)
        assert not bad3 and uniqueness(P3, sol3, (3, 3))[1] == 0
        compare(f"sl(2), N_f = {nf}", D, P3, sol3, 3, [(3, 3)])

if 'sl3' in what:
    g = sl(3)
    known2 = pickle.load(open(os.path.join(cache, "two_loop_sl3_6.pkl"), 'rb'))
    sol3, _ = pickle.load(open(os.path.join(cache, "three_loop_sl3_33.pkl"), 'rb'))
    D = Determiner(g)
    compare("sl(3) axion only", D, Paper(g, 2), Known(known2), 2, [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)])
    compare("sl(3) axion only", D, Paper(g, 3, known=known2), sol3, 3, [(3, 3)])
