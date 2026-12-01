"""Tests of the repaired, canonical j (assoc.coeffs.bj_covariant, from
j_replacement_paper_notation.tex / j_repair.py) with the general engine.

 (a) operator-level comparison of the E J OPE with the printed (B.12);
 (b) fibre-SL(2) covariance of the E J OPE;
 (c) E J J associativity (all orderings).

    PYTHONPATH=. python3 research/checks/corrected_j.py [N] [su2|sl3] [D]      (D = max degree of the E label)
"""
import sys, time
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.paper import Paper, covariance_rows

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
g = sl(3) if (len(sys.argv) > 2 and sys.argv[2] == 'sl3') else su2_eps()
D = int(sys.argv[3]) if len(sys.argv) > 3 else 5
El = [(x, y) for x in range(D + 1) for y in range(D + 1) if 1 <= x + y <= D]
Jl = [(x, y) for x in range(5) for y in range(5) if x + y <= max(3, N)]
loop = lambda mono: len(mono) - 1                      # E J -> Jt^(m+1)

P = {mode: Paper(g, N, mode={'j': mode}) for mode in ('paper', 'covariant')}
t0 = time.time()
diff = {}
for t in El:
    for r in Jl:
        for b in range(g.dim):
            A = P['paper'].alg._table(('E', t), ('J', b, r)).get(1, {})
            B = P['covariant'].alg._table(('E', t), ('J', b, r)).get(1, {})
            for key in set(A) | set(B):
                if A.get(key, 0) != B.get(key, 0):
                    k = (loop(key[0]), sum(t))
                    diff[k] = diff.get(k, 0) + 1
print(f"{g.name}: operator coefficients where repaired j != printed j, by (loop order m, degree of E): {dict(sorted(diff.items())) or 'none'}")

for mode in ('paper', 'covariant'):
    Pm = P[mode]
    t0 = time.time()
    cov = {}
    for t in El:
        for r in Jl:
            if sum(r) > max(2, N):
                continue
            for g1, g2 in product(Pm.gens('E', [t]), Pm.gens('J', [r])):
                for (q, mono), row in covariance_rows(Pm, g1, g2):
                    if row.get(None, 0) != 0:
                        k = (loop(mono), sum(t))
                        cov[k] = cov.get(k, 0) + 1
    res, ntrip = {}, 0
    small = [r for r in Jl if sum(r) <= 2] if N <= 2 else [r for r in Jl if sum(r) in (0, 1, N)]
    for t in El:
        for r, s in product(small, small):
            for ty, labs in ((('E', 'J', 'J'), (t, r, s)), (('J', 'E', 'J'), (r, t, s)), (('J', 'J', 'E'), (r, s, t))):
                for A, B, C in product(*[Pm.gens(x, [l]) for x, l in zip(ty, labs)]):
                    ntrip += 1
                    for pq, el in Pm.alg.jacobi(A, B, C, 2 * N).items():
                        for (mono, u), v in el.items():
                            k = (len(mono) - 1, sum(t))
                            res[k] = res.get(k, 0) + 1
    print(f"   j = {mode}: covariance violations by (m, degree of E): {dict(sorted(cov.items())) or 'none'}")
    print(f"      E J J associativity, {ntrip} triples: residual terms {dict(sorted(res.items())) or 'none'}  [{time.time()-t0:.0f}s]", flush=True)
