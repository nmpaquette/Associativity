"""Order-by-order associativity of the full gauge sector with the general engine.

    PYTHONPATH=. python3 research/checks/engine_loop.py [N] [su2|sl3] [maxlabel]
"""
import sys, time
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.csolve import solve
from assoc.paper import Paper

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


def collect(P, labels, types=('J', 'Jt', 'E', 'F')):
    rows = []
    for ty in product(types, repeat=3):
        if ty.count('J') < 2:
            continue
        t0 = time.time()
        r = P.equations(product(P.gens(ty[0], labels), P.gens(ty[1], labels), P.gens(ty[2], labels)))
        bad = sum(1 for x in r if set(x) == {None})
        print(f"  {ty}: rows={len(r)} pure-constant={bad} [{time.time()-t0:.0f}s]", flush=True)
        rows += r
    return rows

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    g = sl(3) if (len(sys.argv) > 2 and sys.argv[2] == 'sl3') else su2_eps()
    L = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
    P = Paper(g, N, mode=PRINTED)
    rows = collect(P, labels)
    sol, free, bad = solve(rows)
    print(f"{g.name} order {N}, labels |t|<={L}: rows={len(rows)} unknowns={len(sol)+len(free)} free={len(free)} consistent={not bad}")
    for k in sorted(sol, key=repr):
        v = sol[k]
        s = " + ".join((str(c) if kk is None else f"({c})*{kk}") for kk, c in v.items() if c != 0) or "0"
        if s != "0":
            print("   ", k, "=", s)
    print("   free:", sorted(free, key=repr)[:40])
