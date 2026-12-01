"""Two loops without assuming J[0]J[K] is tree-level exact: solve all splits t + r = K together.

Run from the project root:   PYTHONPATH=. python3 research/checks/sl3_two_loop.py
"""
import sys, time
from assoc.algebra import sl, trace_basis
from assoc.csolve import solve_total, chain_basis

z = (0, 0)
for N, bname in ((2, "chain"), (2, "trace"), (3, "chain"), (3, "trace")):
    g = sl(N)
    basis = chain_basis(g, 2) if bname == "chain" else trace_basis(g, 2)
    for K in ((2, 2), (2, 3)):
        t0 = time.time()
        sol, free, bad = solve_total(g, 2, K, basis)
        nzK0 = sum(1 for k, v in sol.items() if k[1] == z and (len(v) > 1 or v[None] != 0))
        nz0K = sum(1 for k, v in sol.items() if k[0] == z and (len(v) > 1 or v[None] != 0))
        fK0 = sum(1 for k in free if k[1] == z or k[0] == z)
        print(f"{g.name} {bname:5s} basis, t+r={K}: consistent={not bad}, determined={len(sol)}, free={len(free)}"
              f" (of which zero-label: {fK0}); non-zero c_(K,0): {nzK0}, non-zero c_(0,K): {nz0K}   [{time.time()-t0:.0f}s]")
        sys.stdout.flush()
