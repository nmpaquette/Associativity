"""Four-loop matter scan at the minimal level: sl(2) with N_f flavours (nu = 2h - T(R) = 4 - 2 N_f,
lambda^2 = 8 - N_f), label total (4,4), all outputs Jt[0].  The full poles come from
assoc.determine (direct recursion from associativity).

 (1) degree in N_f of every operator coefficient (divided differences);
 (2) the analytic minimal m = 4 tensors of 'research/analytic work/bc_analytic_formulas_paper_notation.tex'
     (written for sl(3): nu = 6, lambda^2 = 9) rescaled as
         chains * nu/6   +   every other group * lambda^2/9
     for both the simple pole and the double pole.

    PYTHONPATH=. python3 research/checks/four_loop_matter_scan.py [N_f values ...]
"""
import sys, time
from fractions import Fraction as Fr
from itertools import product
from math import factorial
from assoc.algebra import sl
from assoc.determine import Determiner
from assoc.matter import PaperMatter
from assoc.paper import Paper

NFS = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4, 5, 8]
g = sl(2)
D = range(g.dim)
z = (0, 0)
ch = {n: {ab: dict(l) for ab, l in g.chain(n).items()} for n in (2, 4)}
K = lambda a, b, *ds: ch[len(ds)].get((a, b), {}).get(tuple(ds), 0)
Kup = g.Kup
phi = lambda t: Fr((-1) ** t[1] * factorial(t[0]) * factorial(t[1]), 24)

C_CHAIN = lambda a, b, d1, d2, d3, d4: -Fr(1, 120) * (7 * K(a, b, d1, d2, d3, d4) + 9 * K(a, b, d2, d1, d3, d4)
                                                      + 11 * K(a, b, d2, d3, d1, d4) + 13 * K(a, b, d2, d3, d4, d1))
C_REST = lambda a, b, d1, d2, d3, d4: (-Fr(1, 80) * Kup[d3][d4] * (13 * K(a, b, d1, d2) + 7 * K(a, b, d2, d1))
                                       - Fr(1, 4) * Kup[d1][d2] * K(a, b, d3, d4)
                                       + Fr(1, 4) * sum(Kup[d1][e] * ((a == d2) * K(e, b, d3, d4) - (b == d2) * K(e, a, d3, d4)) for e in D))
B_CHAIN = lambda a, b, d1, d2, d3, d4: -Fr(1, 6) * K(a, b, d1, d2, d3, d4)
B_REST = lambda a, b, d1, d2, d3, d4: -Fr(1, 4) * K(a, b, d1, d2) * Kup[d3][d4]
SPLITS = [(x, 4 - x) for x in range(5)]


def op_of(P, tens, a, b, pole, fac):
    out = {}
    for ds in product(D, repeat=4):
        v = tens(a, b, *ds) * fac
        if v:
            mono = P.alg.sort([(('Jt', d, z), 1 if (pole == 1 and i == 0) else 0) for i, d in enumerate(ds)])
            out[mono] = out.get(mono, 0) + v
    return out


data = {}
for nf in NFS:
    t0 = time.time()
    lam_sq = 8 - nf
    mk = (lambda gg, N, **kw: Paper(gg, N, **kw)) if nf == 0 else \
         (lambda gg, N, nf=nf, **kw: PaperMatter(gg, N, nf, lam2=-Fr(8 - nf) / 3, **kw))
    Dm = Determiner(g, make=mk)
    nu = Dm.colour
    P = Dm.P(4)
    ops, res = {}, {1: [0, 0], 2: [0, 0]}
    for t in SPLITS:
        r = (4 - t[0], 4 - t[1])
        for a, e in product(D, repeat=2):
            got = Dm.poles(4, t, r, a, e)
            for pole, chain, rest in ((1, C_CHAIN, C_REST), (2, B_CHAIN, B_REST)):
                mine = {k[0]: v for k, v in got[pole].items()}
                pred = {}
                for mono, v in op_of(P, chain, a, e, pole, phi(t) * Fr(nu, 6)).items():
                    pred[mono] = pred.get(mono, 0) + v
                for mono, v in op_of(P, rest, a, e, pole, phi(t) * Fr(lam_sq, 9)).items():
                    pred[mono] = pred.get(mono, 0) + v
                for mono in set(mine) | set(pred):
                    res[pole][0] += 1
                    res[pole][1] += mine.get(mono, 0) != pred.get(mono, 0)
                    ops[(t, a, e, pole, mono)] = mine.get(mono, Fr(0))
    data[nf] = ops
    print(f"N_f = {nf}: nu = {nu}, lambda^2 = {lam_sq}: simple pole {res[1][0]} coefficients, differ from rescaled formula {res[1][1]}; "
          f"double pole {res[2][0]}, differ {res[2][1]}  [{time.time()-t0:.0f}s]", flush=True)

xs = sorted(data)
keys = sorted({k for o in data.values() for k in o}, key=repr)
maxdeg = 0
for k in keys:
    col = [data[x].get(k, Fr(0)) for x in xs]
    deg, lvl = 0, 0
    while len(col) > 1:
        lvl += 1
        col = [(col[i + 1] - col[i]) / (xs[i + lvl] - xs[i]) for i in range(len(col) - 1)]
        if any(v != 0 for v in col):
            deg = lvl
    maxdeg = max(maxdeg, deg)
print(f"{len(keys)} operator coefficients over {len(xs)} values of N_f: highest degree in N_f = {maxdeg}")
