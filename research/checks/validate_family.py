"""First associativity checks outside sl(2), sl(3):  Theory(N, family=...) at one loop (sampled
colour components: all rows must be solvable with the one-loop b, c on invariant tensors, J[0]
tree-level) and, at two loops, independence of the full J J poles of the lowering direction.

    PYTHONPATH=. python3 research/checks/validate_family.py sp 2      |  so 8  |  sl 4
"""
import random, sys, time
from itertools import product
from assoc.linsolve import solve_sparse
from assoc.determine import Determiner
from assoc.theory import Theory

fam, N = sys.argv[1], int(sys.argv[2])
SAMPLE = int(sys.argv[3]) if len(sys.argv) > 3 else 150
T = Theory(N, family=fam)
print(T, f"dim g = {T.g.dim}", flush=True)
g, z = T.g, (0, 0)
rnd = random.Random(11)
labels = [(0, 0), (1, 0), (0, 1), (1, 1)]
P = T.make(g, 1)
t0 = time.time()
rows = []
types = [('J', 'J', 'J')] + ([('M', 'J', 'J'), ('Mt', 'J', 'J'), ('Mt', 'M', 'J'), ('J', 'M', 'Mt')] if T.nf else []) \
        + ([('E', 'J', 'J'), ('F', 'J', 'J')] if T.lam_sq else [])
for ty in types:
    for labs in product(labels, repeat=3):
        trip = list(product(*[P.gens(x, [l]) for x, l in zip(ty, labs)]))
        if len(trip) > SAMPLE // 10:
            trip = rnd.sample(trip, max(1, SAMPLE // 10))
        rows += P.equations(trip)
rows = [{k: v for k, v in r.items() if k is None or not (k[2] == z or k[3] == z)} for r in rows]
viol = sum(1 for r in rows if set(r) == {None})
sol, free, bad = solve_sparse(rows)
print(f"one loop: {len(rows)} sampled equations, {viol} with no unknowns violated; consistent={not bad}  [{time.time()-t0:.0f}s]", flush=True)

t0 = time.time()
D0, D1 = Determiner(g, make=T.make, lower_first=0), Determiner(g, make=T.make, lower_first=1)
pairs = rnd.sample(list(product(range(g.dim), repeat=2)), 4)
n = bad2 = 0
for a, e in pairs:
    for t, r in (((1, 1), (1, 1)), ((2, 0), (0, 2))):
        x, y = D0.poles(2, t, r, a, e), D1.poles(2, t, r, a, e)
        for pole in (1, 2):
            n += len(set(x[pole]) | set(y[pole]))
            bad2 += x[pole] != y[pole]
print(f"two loops: poles of J J at total (2,2) for {len(pairs)} colour pairs: {n} coefficients; lowering directions disagree in {bad2} blocks  [{time.time()-t0:.0f}s]", flush=True)
