"""Two loops with only fibre-SL(2)-covariant terms allowed.

Unknown: the F-term coefficient i at one and two loops, and the two-loop b, c on all invariant
tensors (so d, e keep their full tensor structure).  Everything else as printed (all of it
passes the covariance test).  Imposed: every J J J identity whose labels sum to one of TOTALS,
and SL(2) covariance of the J J OPE.  Nothing is assumed about J[0].

    PYTHONPATH=. python3 research/checks/covariant_two_loop.py [su2|sl3] [sample]
"""
import sys, time, random
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.csolve import solve_sparse
from assoc.paper import Paper, covariance_rows

z = (0, 0)
TOTALS = [(2, 2), (2, 3), (3, 2)]
g = sl(3) if (len(sys.argv) > 1 and sys.argv[1] == 'sl3') else su2_eps()
sample = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 0
rnd = random.Random(3)
JFREE = 'jfree' in sys.argv
ICOV = 'icov' in sys.argv          # i fixed to the corrected covariant expression
mode = {} if ICOV else {'i': 'freeall'}
if JFREE:
    mode['j'] = 'free'
if 'jcov' in sys.argv:             # j fixed to the repaired canonical expression
    mode['j'] = 'covariant'
P = Paper(g, 2, mode=mode)
t0 = time.time()
jac = []
big = [(x, y) for x in range(4) for y in range(4)]
for T in TOTALS:
    for t in big:
        for r in big:
            s = (T[0] - t[0] - r[0], T[1] - t[1] - r[1])
            if min(s) < 0:
                continue
            trip = list(product(P.gens('J', [t]), P.gens('J', [r]), P.gens('J', [s])))
            if sample and len(trip) > sample:
                trip = rnd.sample(trip, sample)
            jac += P.equations(trip)
            if JFREE:
                for ty in (('E', 'J', 'J'), ('J', 'E', 'J'), ('J', 'J', 'E')):
                    trip = list(product(*[P.gens(x, [l]) for x, l in zip(ty, (t, r, s))]))
                    if sample and len(trip) > sample:
                        trip = rnd.sample(trip, sample)
                    jac += P.equations(trip)
print(f"{g.name}: Jacobi rows={len(jac)} [{time.time()-t0:.0f}s]", flush=True)
t0 = time.time()
cov = []
deg = [(x, y) for x in range(6) for y in range(6) if x + y <= 5]
for t in deg:
    for r in deg:
        if t[0] + t[1] + r[0] + r[1] not in (4, 5):
            continue
        pairs = list(product(P.gens('J', [t]), P.gens('J', [r])))
        if sample and len(pairs) > sample:
            pairs = rnd.sample(pairs, sample)
        for g1, g2 in pairs:
            cov += [row for _, row in covariance_rows(P, g1, g2)]
        if JFREE:
            for g1, g2 in product(P.gens('E', [t]), P.gens('J', [r])):
                cov += [row for _, row in covariance_rows(P, g1, g2)]
print(f"   covariance rows={len(cov)} [{time.time()-t0:.0f}s]", flush=True)


def summary(name, rows):
    t0 = time.time()
    sol, free, bad = solve_sparse(rows)
    print(f"   {name}: consistent={not bad} unknowns={len(sol)+len(free)} free={len(free)} [{time.time()-t0:.0f}s]", flush=True)
    if bad:
        return None
    soft = [k for k in list(sol) + free if k[0] in ('b', 'c') and (k[2] == z or k[3] == z)]
    nz = [k for k in soft if k in free or any(v != 0 for v in sol[k].values())]
    print(f"      two-loop terms with a zero label: {len(soft)} unknowns, {len(nz)} not forced to vanish")
    return sol, free


summary("associativity only", jac)
res = summary("associativity + covariance", jac + cov)
if res:
    sol, free = res
    kinds = {}
    for k in free:
        kinds[k[:2]] = kinds.get(k[:2], 0) + 1
    print("      free parameters by kind:", kinds)
    # (the comparison of i and j with the printed formulas is done at operator level in
    #  research/checks/covariant_report.py)
    import pickle, os
    if os.environ.get('COV_CACHE'):
        pickle.dump((sol, free), open(os.environ['COV_CACHE'], 'wb'))
