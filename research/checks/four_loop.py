"""A first four-loop test: su(2), axion only, label total (4,4), by solving (assoc/solve.py)
(the minimal level: inputs ((a,4-a),(4-a,a)), all four outputs Jt[0]).

Stages (each solved with all J J J identities at its label totals + covariance of its own order):
  two loops   at every total <= (4,4)
  three loops at (3,3), (3,4), (4,3), (4,4)
  four loops  at (4,4)
Lower orders are cached in <dir>.  This is the first time f, a, i, j, g, h, k, l enter at four loops.

    PYTHONPATH=. python3 research/checks/four_loop.py <dir> [su2|sl2]
"""
import os, pickle, sys, time
from assoc.algebra import su2_eps, sl
from assoc.solve import known_from, solve_order, uniqueness

d0 = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else 'su2'
g = su2_eps() if name == 'su2' else sl(2)
STAGES = [(2, [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2), (3, 4), (4, 3), (4, 4)]),
          (3, [(3, 3), (3, 4), (4, 3), (4, 4)]),
          (4, [(4, 4)])]
known = {}
for N, totals in STAGES:
    fn = os.path.join(d0, f"four_loop_test_{name}_order{N}.pkl")
    if os.path.exists(fn):
        sol, free = pickle.load(open(fn, 'rb'))
        print(f"order {N}: loaded from cache")
    else:
        t0 = time.time()
        P, sol, free, bad, n = solve_order(g, N, totals, known=known, cov_top_only=True)
        print(f"order {N}, totals {totals}: {n} equations, consistent={not bad}, unknowns={len(sol)+len(free)} [{time.time()-t0:.0f}s]", flush=True)
        if bad:
            sys.exit("inconsistent")
        uq = {T: uniqueness(P, sol, T) for T in totals}
        print("   (non-zero operator coefficients, depending on free parameters):", uq, flush=True)
        assert all(dep == 0 for _, dep in uq.values())
        pickle.dump((sol, free), open(fn, 'wb'))
    known.update(known_from(sol, free, N))
