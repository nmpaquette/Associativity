"""Three loops by solving: b, c free on all invariant tensors, J J J associativity and
fibre-SL(2) covariance imposed (assoc/solve.py).

Stage 1: two-loop b, c at every label total a three-loop equation can reach (cached).
Stage 2: three-loop b, c from the J J J identities at the given totals + SL(2) covariance.

    PYTHONPATH=. python3 research/checks/three_loop.py <cache dir> [su2] [totals such as 3,3 3,4 4,3]
"""
import os, pickle, sys, time
from assoc.algebra import su2_eps, sl
from assoc.solve import known_from, solve_order, uniqueness

cache = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else 'su2'
g = {'su2': su2_eps, 'sl2': lambda: sl(2), 'sl3': lambda: sl(3)}[name]()
tot3 = [tuple(int(x) for x in a.split(',')) for a in sys.argv[3:]] or [(3, 3)]
TWO = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2), (3, 4), (4, 3), (2, 5), (5, 2)]
if tot3 == [(3, 3)]:                 # total (3,3) only needs two-loop totals up to degree 6
    TWO = TWO[:6]
SAMPLE = int(os.environ.get('SAMPLE', 0)) or None      # colour components per label triple (sl3)

f2 = os.path.join(cache, f"two_loop_{name}_{len(TWO)}.pkl")
if os.path.exists(f2):
    known2 = pickle.load(open(f2, 'rb'))
else:
    # reuse a smaller cached table if there is one: label totals are solved independently
    known2, todo = {}, list(TWO)
    f6 = os.path.join(cache, f"two_loop_{name}_6.pkl")
    if len(TWO) > 6 and os.path.exists(f6):
        known2 = pickle.load(open(f6, 'rb'))
        todo = TWO[6:]
    for chunk in ([todo[:2], todo[2:]] if len(todo) == 4 else [todo]):
        if not chunk:
            continue
        t0 = time.time()
        P, sol, free, bad, n = solve_order(g, 2, chunk, sample=SAMPLE)
        assert not bad, "two loops inconsistent"
        uq = {T: uniqueness(P, sol, T) for T in chunk}
        assert all(d == 0 for _, d in uq.values()), uq
        known2.update(known_from(sol, free, 2))
        print(f"{name}: two-loop totals {chunk}: unique [{time.time()-t0:.0f}s]", flush=True)
    pickle.dump(known2, open(f2, 'wb'))
    print(f"{name}: two-loop table: {len(known2)} tensor coefficients at {TWO}", flush=True)

t0 = time.time()
P, sol, free, bad, n = solve_order(g, 3, tot3, known=known2, sample=SAMPLE)
print(f"{name}: three loops, totals {tot3}: rows={n} consistent={not bad} unknowns={len(sol)+len(free)} free={len(free)} [{time.time()-t0:.0f}s]", flush=True)
if not bad:
    for T in tot3:
        print(f"   total {T}: (non-zero operator coefficients, depending on free parameters) = {uniqueness(P, sol, T)}", flush=True)
    pickle.dump((sol, free), open(os.path.join(cache, f"three_loop_{name}_{'_'.join('%d%d' % T for T in tot3)}.pkl"), 'wb'))
