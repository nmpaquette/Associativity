"""Benchmark the analytic b/c results in 'research/analytic work/' against the engine (sl(3), axion only).

 (1) the saved general two-loop block c_lambda at ((2,1),(1,2)) (outputs of total degree 2)
     from associativity_bc_analytic_handoff.zip  [research/analytic_general_c2_21_12.json];
 (2) the minimal-mode formulas of bc_analytic_formulas_paper_notation.tex at m = 2, 3:
     c_lambda (eqs. paper-minimal-c2, -c3) and b_lambda (paper-minimal-two-loop-b, -b-all-m).

Needs the engine's cached sl(3) solutions:  two_loop_sl3_6.pkl and three_loop_sl3_33.pkl
(written by  SAMPLE=48 PYTHONPATH=. python3 research/checks/three_loop.py <dir> sl3 3,3).

    PYTHONPATH=. python3 research/checks/benchmark_analytic.py <cache dir> [path to analytic_general_c2_21_12.json]
"""
import json, os, pickle, sys
from fractions import Fraction as Fr
from itertools import permutations, product
from math import factorial
from assoc.algebra import sl
from assoc.paper import Paper
from assoc.solve import operator_terms

cache = sys.argv[1]
g = sl(3)
D = range(g.dim)
z = (0, 0)


class Known(dict):
    """solution dict in which every unlisted unknown is zero"""
    def __contains__(self, k):
        return True
    def __getitem__(self, k):
        return {None: self.get(k, Fr(0))}


known2 = pickle.load(open(os.path.join(cache, "two_loop_sl3_6.pkl"), 'rb'))
sol3, free3 = pickle.load(open(os.path.join(cache, "three_loop_sl3_33.pkl"), 'rb'))
P2 = Paper(g, 2)
P3 = Paper(g, 3, known=known2)
S2 = Known(known2)


def engine(P, sol, t, r, a, b, pole):
    return {mono: row[None] for (q, mono), row in operator_terms(P, sol, t, r, a, b).items() if q == pole}


# ---- (1) general two-loop block
if len(sys.argv) > 2:
    blk = json.load(open(sys.argv[2]))
    t, r = tuple(blk['t']), tuple(blk['r'])
    n = bad = 0
    seen = set()
    # the handoff orders the sl(3) basis E12,E21,E13,E31,E23,E32,H1,H2; ours is E12,E13,E21,E23,E31,E32,H1,H2
    PERM = [0, 2, 1, 4, 3, 5, 6, 7]
    for ent in blk['coefficients']:
        a, b = PERM[ent['a']], PERM[ent['b']]
        seen.add((a, b))
        theirs = {}
        for letters, val in ent['terms']:
            mono = P2.alg.sort([(('Jt', PERM[d], tuple(k)), nd) for nd, d, k in letters])
            theirs[mono] = theirs.get(mono, 0) + Fr(val)
        mine = engine(P2, S2, t, r, a, b, 1)
        for mono in set(theirs) | set(mine):
            n += 1
            bad += theirs.get(mono, 0) != mine.get(mono, 0)
    for a, b in product(D, repeat=2):
        if (a, b) not in seen:
            m = engine(P2, S2, t, r, a, b, 1)
            n += len(m)
            bad += len(m)
    print(f"(1) two-loop c_lambda at {t},{r}: {n} operator coefficients compared with the saved analytic block; differ: {bad}")

# ---- (2) minimal-mode formulas
ch = {n: {ab: dict(l) for ab, l in g.chain(n).items()} for n in (0, 1, 2, 3)}
K = lambda a, b, *ds: ch[len(ds)].get((a, b), {}).get(tuple(ds), 0)
Kup = g.Kup
phi = lambda m, t: Fr((-1) ** t[1] * factorial(t[0]) * factorial(t[1]), factorial(m))


def c2(a, b, d1, d2):
    return (-Fr(1, 3) * K(a, b, d1, d2) - Fr(2, 3) * K(a, b, d2, d1) + Fr(9, 2) * (a == d1) * (b == d2)
            - Fr(3, 2) * (a == d2) * (b == d1) + Fr(1, 2) * g.Kdn[a][b] * Kup[d1][d2])


def b2(a, b, d1, d2):
    return -K(a, b, d1, d2) + Fr(1, 2) * g.Kdn[a][b] * Kup[d1][d2] + 3 * (a == d1) * (b == d2)


def c3(a, b, d1, d2, d3):
    v = -Fr(1, 6) * K(a, b, d1, d2, d3) - Fr(1, 4) * K(a, b, d2, d1, d3) - Fr(1, 3) * K(a, b, d2, d3, d1)
    v += Fr(1, 4) * g.f[a][b][d1] * Kup[d2][d3] + Fr(1, 2) * g.f[a][b][d2] * Kup[d1][d3]
    v += Fr(3, 4) * sum(Kup[d1][e] * ((a == d2) * K(e, b, d3) + (b == d2) * K(e, a, d3)) for e in D)
    return v


def b3(a, b, d1, d2, d3):
    return -Fr(1, 2) * K(a, b, d1, d2, d3) - Fr(1, 2) * K(a, b, d1) * Kup[d2][d3]


def predicted(P, m, tens, a, b, pole, f):
    """operator from a tensor formula: the derivative (if pole 1) sits on d_1; outputs all at mode 0"""
    out = {}
    for ds in product(D, repeat=m):
        v = tens(a, b, *ds) * f
        if v:
            mono = P.alg.sort([(('Jt', d, z), 1 if (pole == 1 and i == 0) else 0) for i, d in enumerate(ds)])
            out[mono] = out.get(mono, 0) + v
    return {k: v for k, v in out.items() if v != 0}


for m, P, sol, cf, bf in ((2, P2, S2, c2, b2), (3, P3, sol3, c3, b3)):
    for name, pole, tens in (("c_lambda", 1, cf), ("b_lambda", 2, bf)):
        n = bad = 0
        for x in range(m + 1):
            t, r = (x, m - x), (m - x, x)
            for a, b in product(D, repeat=2):
                mine = engine(P, sol, t, r, a, b, pole)
                theirs = predicted(P, m, tens, a, b, pole, phi(m, t))
                for mono in set(mine) | set(theirs):
                    n += 1
                    bad += mine.get(mono, 0) != theirs.get(mono, 0)
        print(f"(2) minimal {name} at m = {m} (all {m+1} splits of ({m},{m}), all colours): {n} operator coefficients; differ: {bad}")
