"""Three-loop test of the corrected i.  The F Jt^3 terms first appear at label total (4,4),
but there all four outputs have label 0 and the su(2) colour tensor vanishes on the symmetric
product, so the first non-trivial level is (4,5).

    PYTHONPATH=. python3 research/checks/corrected_i_three_loop.py [T1 T2]
"""
import sys, time
from itertools import product
from assoc.algebra import su2_eps
from assoc.paper import Paper, covariance_rows

g = su2_eps()
hasF = lambda mono: any(l[0][0] == 'F' for l in mono)
nJt = lambda mono: sum(1 for l in mono if l[0][0] == 'Jt')
T = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (4, 5)
box = [(x, y) for x in range(T[0] + 1) for y in range(T[1] + 1)]
for mode in ('paper', 'covariant'):
    P = Paper(g, 3, mode={'i': mode})
    t0 = time.time()
    cov, covtot = {}, {}
    for t in box:
        r = (T[0] - t[0], T[1] - t[1])
        for g1, g2 in product(P.gens('J', [t]), P.gens('J', [r])):
            for (q, mono), row in covariance_rows(P, g1, g2):
                if hasF(mono):
                    covtot[nJt(mono)] = covtot.get(nJt(mono), 0) + 1
                    if row.get(None, 0) != 0:
                        cov[nJt(mono)] = cov.get(nJt(mono), 0) + 1
    print(f"i = {mode}: covariance rows by m: {dict(sorted(covtot.items()))}, violations: {dict(sorted(cov.items())) or 'none'} [{time.time()-t0:.0f}s]", flush=True)
    jac, tot = {}, {}
    n = 0
    for t in box:
        for r in box:
            s = (T[0] - t[0] - r[0], T[1] - t[1] - r[1])
            if min(s) < 0 or not (t <= r <= s):
                continue
            for A, B, C in product(P.gens('J', [t]), P.gens('J', [r]), P.gens('J', [s])):
                n += 1
                for pq, el in P.alg.jacobi(A, B, C, 6).items():
                    for (mono, u), v in el.items():
                        if hasF(mono):
                            m = nJt(mono)
                            tot[m] = tot.get(m, 0) + 1
                            if u is None:
                                jac[m] = jac.get(m, 0) + 1
    print(f"   J J J at label total {T}, {n} triples: F Jt^m terms by m: {dict(sorted(tot.items()))}, residual: {dict(sorted(jac.items())) or 'none'} [{time.time()-t0:.0f}s]", flush=True)
