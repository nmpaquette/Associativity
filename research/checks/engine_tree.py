"""Tree-level (order hbar^0) and order-hbar^1 'tree' axion terms: Jacobi for all triples.

    PYTHONPATH=. python3 research/checks/engine_tree.py
"""
import sys, time
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.paper import Paper

def run(g, N, labels, types=('J', 'Jt', 'E', 'F'), mode=None):
    P = Paper(g, N, mode=mode)
    t0 = time.time()
    nbad = ntot = 0
    for ty in product(types, repeat=3):
        if ty.count('J') < 2:
            continue
        trip = product(P.gens(ty[0], labels), P.gens(ty[1], labels), P.gens(ty[2], labels))
        rows = P.equations(trip)
        ntot += len(rows)
        bad = [r for r in rows if set(r) == {None}]
        nbad += len(bad)
        if rows:
            print(f"  {ty}: {len(rows)} nonzero rows, {len(bad)} with no unknowns")
    print(f"{g.name} order {N}: rows={ntot} violations={nbad} [{time.time()-t0:.0f}s]")
    return P

if __name__ == "__main__":
    labels = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0)]
    run(su2_eps(), 0, labels)
