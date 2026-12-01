"""Tests of the corrected, SL(2)-covariant coefficient i (assoc.coeffs.i_covariant, transcribed
from i_replacement_paper_notation.tex) against the general engine.

 (a) fibre-SL(2) covariance of the F Jt^m terms of the J J OPE;
 (b) the F-content part of J J J associativity (no unknowns enter it: b, c never multiply F).
Both are run with the printed i for contrast.

    PYTHONPATH=. python3 research/checks/corrected_i.py [N] [su2|sl3] [L]
"""
import sys, time
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.paper import Paper, covariance_rows

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
g = sl(3) if (len(sys.argv) > 2 and sys.argv[2] == 'sl3') else su2_eps()
L = int(sys.argv[3]) if len(sys.argv) > 3 else 3
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
hasF = lambda mono: any(l[0][0] == 'F' for l in mono)
nJt = lambda mono: sum(1 for l in mono if l[0][0] == 'Jt')

for mode in ('paper', 'covariant'):
    P = Paper(g, N, mode={'i': mode})
    t0 = time.time()
    cov = {}
    cl = [(x, y) for x in range(2 * L + 1) for y in range(2 * L + 1) if x + y <= L + 1]
    for g1 in P.gens('J', cl):
        for g2 in P.gens('J', cl):
            for (q, mono), row in covariance_rows(P, g1, g2):
                if hasF(mono) and None in row and row[None] != 0:
                    cov[nJt(mono)] = cov.get(nJt(mono), 0) + 1
    jac = {}
    tot = {}
    J = P.gens('J', labels)
    for A, B, C in product(J, J, J):
        for pq, el in P.alg.jacobi(A, B, C, 2 * N).items():
            for (mono, u), v in el.items():
                if hasF(mono):
                    m = nJt(mono)
                    tot[m] = tot.get(m, 0) + 1
                    if u is None:
                        jac[m] = jac.get(m, 0) + 1
    print(f"{g.name}, order <= {N}, i = {mode}: covariance violations by loop order m: {dict(sorted(cov.items())) or 'none'};"
          f"  F Jt^m associativity residuals: {dict(sorted(jac.items())) or 'none'}  [{time.time()-t0:.0f}s]", flush=True)
