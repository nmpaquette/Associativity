"""How do the two- and three-loop J J coefficients depend on the matter content?

sl(2) with N_f (F + Fbar): 2h - T(R) = 4 - 2 N_f and lam2 = lam-hat^2 hbar/u = -(8 - N_f)/3.
b, c free on all invariant tensors, J J J associativity and fibre-SL(2) covariance imposed;
solved for several N_f.  Tests:

 (1) every operator coefficient is a polynomial in N_f of low degree (finite differences);
 (2) universality: the sl(2) operator equals
         (2h - T(R)) * [chain part]  +  lam2 * [e part]
     built from the pure numbers found in sl(3) (which has 2h = 6, lam2 = -3).

    PYTHONPATH=. python3 research/checks/matter_scan.py [2|3] [N_f values...]
"""
import sys, time
from fractions import Fraction as Fr
from itertools import permutations, product
from assoc.algebra import sl
from assoc.matter import PaperMatter
from assoc.paper import Paper
from assoc.solve import known_from, operator_terms, solve_order, uniqueness

LOOPS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
NFS = [int(x) for x in sys.argv[2:]] or [0, 1, 2, 3, 8]
g = sl(2)
D = range(g.dim)
z = (0, 0)


def maker(nf):
    lam2 = -Fr(8 - nf) / 3
    if nf == 0:
        return lambda gg, N, **kw: Paper(gg, N, **kw)
    return lambda gg, N, **kw: PaperMatter(gg, N, nf, lam2=lam2, **kw)


def operator(P, sol, t, r):
    out = {}
    for a, b in product(D, repeat=2):
        for (q, mono), row in operator_terms(P, sol, t, r, a, b).items():
            assert set(row) <= {None}, "not unique"
            out[(a, b, q, mono)] = row[None]
    return out


TWO = [(2, 2), (2, 3), (3, 2)] if LOOPS == 2 else [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
split = ((1, 1), (1, 1)) if LOOPS == 2 else ((3, 0), (0, 3))
ops = {}
for nf in NFS:
    t0 = time.time()
    mk = maker(nf)
    P, sol, free, bad, n = solve_order(g, 2, TWO, make=mk)
    assert not bad, f"N_f={nf}: two loops inconsistent"
    uq = {T: uniqueness(P, sol, T) for T in TWO}
    assert all(d == 0 for _, d in uq.values()), uq
    msg = f"N_f={nf}: two loops consistent and unique at {TWO} [{time.time()-t0:.0f}s]"
    if LOOPS == 3:
        known2 = known_from(sol, free, 2)
        P, sol, free, bad, n = solve_order(g, 3, [(3, 3)], known=known2, make=mk)
        assert not bad, f"N_f={nf}: three loops inconsistent"
        nz, dep = uniqueness(P, sol, (3, 3))
        assert dep == 0
        msg += f"; three loops consistent and unique at (3,3) ({nz} coefficients) [{time.time()-t0:.0f}s]"
    print(msg, flush=True)
    ops[nf] = (P, operator(P, sol, *split))

# ---- (1) polynomial dependence on N_f
keys = sorted({k for _, o in ops.values() for k in o}, key=repr)
xs = sorted(ops)
def divided_differences(vals):
    tab = [list(vals)]
    while len(tab[-1]) > 1:
        prev, k = tab[-1], len(tab)
        tab.append([(prev[i + 1] - prev[i]) / (xs[i + k] - xs[i]) for i in range(len(prev) - 1)])
    return [col[0] for col in tab]
maxdeg = 0
for k in keys:
    dd = divided_differences([ops[x][1].get(k, Fr(0)) for x in xs])
    deg = max([i for i, v in enumerate(dd) if v != 0], default=0)
    maxdeg = max(maxdeg, deg)
print(f"{LOOPS} loops, split {split}: {len(keys)} operator coefficients; highest degree in N_f needed to fit all {len(xs)} points: {maxdeg}"
      + ("  (fewer points than needed to exclude a higher degree)" if maxdeg >= len(xs) - 1 else ""))

# ---- (2) universality with the sl(3) numbers
ch2 = {ab: dict(l) for ab, l in g.chain(2).items()}
ch3 = {ab: dict(l) for ab, l in g.chain(3).items()}
fup = [[[sum(g.Kup[d][x] * g.f[x][b][e] for x in D) for e in D] for d in D] for b in D]

def predict(P):
    col = P.colour
    lam2 = P.lam2
    out = {}
    if LOOPS == 2:
        c1, c2, e1, e2, e3 = Fr(1, 36), Fr(1, 18), Fr(3, 4), Fr(-1, 4), Fr(1, 12)
        for a, b, d, e in product(D, repeat=4):
            v = col * (c1 * ch2.get((a, b), {}).get((d, e), 0) + c2 * ch2.get((a, b), {}).get((e, d), 0)) \
                + lam2 * (e1 * int(a == d and b == e) + e2 * int(a == e and b == d) + e3 * g.Kdn[a][b] * g.Kup[d][e])
            key = (a, b, 1, P.alg.sort([(('Jt', d, z), 1), (('Jt', e, z), 0)]))
            out[key] = out.get(key, 0) + v
    else:
        cs = {(0, 1, 2): Fr(-1, 72), (0, 2, 1): Fr(-1, 72), (1, 0, 2): Fr(-1, 48), (2, 0, 1): Fr(-1, 48),
              (1, 2, 0): Fr(-1, 36), (2, 1, 0): Fr(-1, 36)}          # symmetrised sums split evenly
        for a, b in product(D, repeat=2):
            for d in product(D, repeat=3):
                v = col * sum(c * ch3.get((a, b), {}).get(tuple(d[i] for i in s), 0) for s, c in cs.items())
                v += lam2 * (Fr(1, 8) * (int(a == d[1]) * fup[b][d[0]][d[2]] + int(a == d[2]) * fup[b][d[0]][d[1]])
                             + Fr(1, 8) * (int(b == d[1]) * fup[a][d[0]][d[2]] + int(b == d[2]) * fup[a][d[0]][d[1]])
                             - Fr(1, 12) * (g.Kup[d[0]][d[1]] * g.f[a][b][d[2]] + g.Kup[d[0]][d[2]] * g.f[a][b][d[1]])
                             - Fr(1, 12) * g.Kup[d[1]][d[2]] * g.f[a][b][d[0]])
                key = (a, b, 1, P.alg.sort([(('Jt', d[0], z), 1), (('Jt', d[1], z), 0), (('Jt', d[2], z), 0)]))
                out[key] = out.get(key, 0) + v
    return {k: v for k, v in out.items() if v != 0}

for nf in xs:
    P, op = ops[nf]
    simple = {k: v for k, v in op.items() if k[2] == 1}
    pred = predict(P)
    bad = sum(1 for k in set(simple) | set(pred) if simple.get(k, 0) != pred.get(k, 0))
    print(f"   N_f={nf}: 2h-T(R)={P.colour}, lam2={P.lam2}: simple-pole coefficients {len(simple)}; differing from the universal prediction: {bad}")
