"""Does two-loop associativity fix rho and sigma separately?  (sl(2) vs sl(3), axion only)

Paper basis, b and c on all invariant tensors, nothing imposed.  Only the J J J identities
whose three labels sum to (2,2), (2,3) or (3,2) are used.  (Total (2,2) alone does not
constrain the double pole D of J[0] J[2,2] at all; with (2,3), (3,2) sl(2) reproduces the
result of the full |t| <= 2 run, rho = 4 sigma - 1.)
The solution leaves D = D0 + sum_i phi_i D_i.  We then ask for which rho, sigma there are
phi_i with
        D = lam2 * rho * S - 4 * lam2 * sigma * KK ,        S = (delta delta + delta delta)/2,
i.e. J[0] J'[2,2] tree-level after  J' = J + lam hbar^{3/2} rho :F Jt:,
E' = E + lam hbar^{3/2} sigma K^{de}:Jt_d Jt_e:.

    PYTHONPATH=. python3 research/checks/soft_sl3.py [sl2|sl3]
"""
import sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.csolve import solve, solve_sparse
from assoc.paper import Paper

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


z, K = (0, 0), (2, 2)
TOTALS = [(2, 2), (2, 3), (3, 2)]


def run(g, full=False, sample=None, seed=1):
    import random
    rnd = random.Random(seed)
    P = Paper(g, 2, mode=PRINTED)
    labs = [(x, y) for x in range(3) for y in range(3)]
    t0 = time.time()
    rows = []
    if full:
        labels = [t for t in labs if t[0] + t[1] <= 2]
        J = P.gens('J', labels)
        rows = P.equations(product(J, J, J))
    else:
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
                    rows += P.equations(trip)
            print(f"   total {T} done [{time.time()-t0:.0f}s]", flush=True)
    print(f"{g.name} ({'all |t|<=2' if full else 'label totals ' + str(TOTALS)}): rows={len(rows)} [{time.time()-t0:.0f}s]", flush=True)
    t0 = time.time()
    import os, pickle
    cache = os.environ.get('SOFT_CACHE')
    if cache and os.path.exists(cache):
        sol, free, bad = pickle.load(open(cache, 'rb'))
    else:
        sol, free, bad = solve_sparse(rows)
        if cache:
            pickle.dump((sol, free, bad), open(cache, 'wb'))
    print(f"   consistent={not bad} unknowns={len(sol)+len(free)} free={len(free)} [{time.time()-t0:.0f}s]", flush=True)
    if bad:
        return
    ks = (z, z)
    D = {}
    for lab, ten in P.basis2(2):
        key = ('b', 2, z, K, lab, ks)
        form = dict(sol[key]) if key in sol else ({key: Fr(1)} if key in free else {})
        for (c, d), lst in ten.items():
            for ds, tv in lst:
                for dd in (ds, ds[::-1]):
                    row = D.setdefault((c, d) + dd, {})
                    for fk, fv in form.items():
                        row[fk] = row.get(fk, 0) + tv * fv / 2
    hard_report(P, sol, free)
    lam2 = P.lam2
    eqs = []
    for x in product(range(g.dim), repeat=4):
        c, d, d1, d2 = x
        KK = g.Kdn[c][d] * g.Kup[d1][d2]
        S = Fr(int(c == d1 and d == d2) + int(c == d2 and d == d1), 2)
        row = {('phi', fk): v for fk, v in D.get(x, {}).items() if fk is not None}
        row[None] = D.get(x, {}).get(None, 0)
        row['rho'] = -lam2 * S
        row['sigma'] = 4 * lam2 * KK
        eqs.append(row)
    for name, drop in (("rho and sigma both free", ()), ("sigma = 0 (j as printed)", ('sigma',)),
                       ("rho = 0 (i as printed)", ('rho',)), ("rho = sigma = 0 (pure J redefinition)", ('rho', 'sigma'))):
        s2, f2, bad2 = solve([{k: v for k, v in r.items() if k not in drop} for r in eqs])
        def show(k):
            if k in drop:
                return "0 (imposed)"
            if k in s2:
                v = s2[k]
                return " + ".join((str(c) if kk is None else f"({c})*{kk if isinstance(kk, str) else 'phi'}") for kk, c in v.items() if c != 0) or "0"
            return "free"
        print(f"   {name}: {'possible' if not bad2 else 'IMPOSSIBLE'}" + ("" if bad2 else f";  rho = {show('rho')},  sigma = {show('sigma')}"), flush=True)


def hard_report(P, sol, free):
    """Decompose the two-loop simple-pole tensor C_(t,r) (coefficient of :dJt_d[0] Jt_e[0]:) and
    the soft double pole on  6(c1 K^{de} + c2 K^{ed}) - 3(e1 I + e2 S + e3 G),
    I = delta_a^d delta_b^e, S = delta_a^e delta_b^d, G = K_ab K^{de}  (the normalisation of
    the 'nonzero d/e' handoff, sl(3): 2h = 6, lam2 = -3), for comparison with its table."""
    g = P.g
    names = ['c1', 'c2', 'e1', 'e2', 'e3']
    def tens(i, a, b, d, e):
        if i == 0:
            return 2 * g.hvee * dict(g.chain(2).get((a, b), ())).get((d, e), 0)
        if i == 1:
            return 2 * g.hvee * dict(g.chain(2).get((a, b), ())).get((e, d), 0)
        if i == 2:
            return P.lam2 * int(a == d and b == e)
        if i == 3:
            return P.lam2 * int(a == e and b == d)
        return P.lam2 * g.Kdn[a][b] * g.Kup[d][e]
    ks = (z, z)
    for kind, t, r in (('c', (1, 1), (1, 1)), ('c', (2, 0), (0, 2)), ('c', (1, 2), (1, 0)), ('c', (2, 1), (0, 1)),
                       ('c', K, z), ('b', z, K)):
        T = {}
        for lab, ten in P.basis2(2):
            key = (kind, 2, t, r, lab, ks)
            form = dict(sol[key]) if key in sol else ({key: Fr(1)} if key in free else {})
            for (a, b), lst in ten.items():
                for ds, tv in lst:
                    row = T.setdefault((a, b) + ds, {})
                    for fk, fv in form.items():
                        row[fk] = row.get(fk, 0) + tv * fv
        parts = {fk for row in T.values() for fk in row}
        out, okall = {}, True
        for fk in parts:
            rows = []
            for x in product(range(g.dim), repeat=4):
                row = {names[i]: tens(i, *x) for i in range(5)}
                row[None] = -T.get(x, {}).get(fk, 0)
                rows.append(row)
            s2, f2, bad2 = solve_sparse(rows)
            if bad2:
                okall = False
                continue
            for n in names:
                v = s2[n].get(None, 0) if n in s2 else 0
                if v != 0:
                    out.setdefault(n, {})[fk] = v
        desc = ", ".join(f"{n}={out.get(n, {}).get(None, 0)}" + (f" (+{len([k for k in out.get(n, {}) if k is not None])} free dirs)" if any(k is not None for k in out.get(n, {})) else "")
                         for n in names)
        print(f"   {kind}_({t},{r}): {desc}" + ("" if okall else "   [has components outside these five tensors]"), flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else 'sl2'
    if which == 'sl2':
        run(sl(2), full=False)
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        run(sl(3), full=False, sample=n or None, seed=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
