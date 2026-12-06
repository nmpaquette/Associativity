"""Sufficiency test of the all-order b, c formulas (assoc/kpq.py): complete J J J Jacobi identities.

The K, P, Q scalars were obtained from necessary conditions: the (1,1) and (1,2) components of
J_a[t] J_b[v] J_c[eps] with eps a unit label, the Jt-only part at top order (assoc/determine.py),
plus Ward and soft identities.  Here the formula values are put into the full OPE table and EVERY
component (p, q) of the Jacobi identity of three J's is evaluated, at every order <= m, for general
labels t + r + s = T (no unit label required).  J J J is the only family of triples in which b, c
enter (Jt-only terms have regular OPE with Jt, E, F and matter fields act on them trivially).

    PYTHONPATH=. python3 research/checks/sufficiency.py FAMILY:N[:NF] M T1,T2 [T1,T2 ...]
                 [--sample K] [--seed S] [--break X] [--all-orderings]

--sample K        K random colour triples per label triple (default: all)
--break X         negative control: multiply one sector (K, P or Q) of the order-M formula by 11/10
--all-orderings   every ordered label triple instead of t <= r <= s

Prints, per label total, the number of non-zero Jacobi coefficients by order (none = associative).
The engine returns only non-zero components, so sensitivity is shown by the --break controls.
"""
import argparse, random, sys, time
from fractions import Fraction as Fr
from itertools import product

from assoc import kpq
from assoc.theory import Theory

ap = argparse.ArgumentParser()
ap.add_argument('theory'); ap.add_argument('m', type=int); ap.add_argument('totals', nargs='+')
ap.add_argument('--sample', type=int, default=0); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--break', dest='brk', default=None); ap.add_argument('--all-orderings', action='store_true')
ns = ap.parse_args()
parts = ns.theory.split(':')
T = Theory(int(parts[1]), nf=int(parts[2]) if len(parts) > 2 else None, family=parts[0])
m = ns.m
g = T.g
rnd = random.Random(ns.seed)

if ns.brk:
    orig = kpq._coefficients                      # the function kpq.operators calls
    def broken(n, t, r, ks, lower_first):
        res = orig(n, t, r, ks, lower_first)
        if n != m:
            return res
        scale = lambda x: {k: scale(v) for k, v in x.items()} if isinstance(x, dict) else x * Fr(11, 10)
        out = {pole: dict(res[pole]) for pole in ('B', 'C')}
        for pole in ('B', 'C'):
            out[pole][ns.brk] = scale(res[pole][ns.brk])
        return out
    kpq._coefficients = broken

P = T._det.P(m + 1)                 # order-(m+1) table: b, c of orders <= m come from the formulas
alg = P.alg
print(f"{T!r}; J J J through {m} loops" + (f"; CONTROL: {ns.brk} sector x 11/10" if ns.brk else ""), flush=True)
grand_bad = 0
for tot in ns.totals:
    Tt = tuple(int(x) for x in tot.split(','))
    box = [(x, y) for x in range(Tt[0] + 1) for y in range(Tt[1] + 1)]
    t0 = time.time()
    bad = {}
    ntrip = 0
    for t in box:
        for r in box:
            s = (Tt[0] - t[0] - r[0], Tt[1] - t[1] - r[1])
            if min(s) < 0 or not (ns.all_orderings or t <= r <= s):
                continue
            colours = list(product(range(g.dim), repeat=3))
            if ns.sample and ns.sample < len(colours):
                colours = rnd.sample(colours, ns.sample)
            for a, b, c in colours:
                ntrip += 1
                comps = alg.jacobi(('J', a, t), ('J', b, r), ('J', c, s), 2 * m)
                for pq, el in comps.items():
                    for (mono, u), v in el.items():
                        o = alg.w(mono) // 2
                        bad[o] = bad.get(o, 0) + 1
    nb = sum(bad.values())
    grand_bad += nb
    print(f"  total {Tt}: {ntrip} triples; non-zero Jacobi coefficients by order: {dict(sorted(bad.items())) or 'none'}"
          f"  [{time.time()-t0:.0f}s]", flush=True)
print("PASS" if not grand_bad else f"FAIL ({grand_bad} non-zero coefficients)")
