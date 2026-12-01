"""Is the two-loop double pole of J_c[0] J_d[K] just a redefinition of E[K]?

Tree level has  J_c[0](z) J_d[K](0) ~ ... - lam sqrt(hbar) K_cd beta(K) E[K]/z^2 , so

    E'[K] = E[K] + lam hbar^{3/2} sigma_K(k1,k2) K^{d1 d2} :Jt_d1[k1] Jt_d2[k2]:

moves a term  lam^2 hbar^2 beta(K) sigma_K K_cd K^{d1d2} :Jt Jt:/z^2  in or out of that OPE.
Here we work in the ORIGINAL basis (i up to the rho-shift, j as in (B.12)) and allow the
two-loop J[K]J[0] term to be ONLY of that form (unknowns labelled "KK"); the simple pole
of J[0](z) O(0) is kept tree-level.  If this is consistent, then in the E' basis
J[0] is tree-level exact.

    PYTHONPATH=. python3 research/checks/sl3_soft.py
"""
import sys, time
from itertools import product

from assoc.algebra import sl, trace_basis
from assoc.csolve import _poly, solve, zero_label_terms
from assoc.fcoeff import add, compositions, nonneg, sub
from checks.sl3_basis import independent

z = (0, 0)


def kk_basis(g):
    ten = {}
    for a, b in product(range(g.dim), repeat=2):
        if g.Kdn[a][b] == 0:
            continue
        ten[(a, b)] = [((d1, d2), g.Kdn[a][b] * g.Kup[d1][d2])
                       for d1, d2 in product(range(g.dim), repeat=2) if g.Kup[d1][d2] != 0]
    return [("KK", ten)]


def system(g, basis, zbasis, totals, use_rho=True):
    lam2 = -g.lam2 / 3
    eqs = []
    for K in totals:
        kc = list(compositions(sub(K, (2, 2)), 2))
        for t in [(x, y) for x in range(K[0] + 1) for y in range(K[1] + 1)]:
            r = sub(K, t)
            bas = zbasis if (t == z or r == z) else basis
            for a, b, c in product(range(g.dim), repeat=3):
                P = _poly(g, 2, t, r, a, b, c, bas, kc, lam2)
                if zbasis:
                    zero_label_terms(P, g, 2, t, r, a, b, c, zbasis)
                if use_rho:
                    for ks in kc:
                        shifts = [(1, K, ks)]
                        for lab in (r, t):
                            other = t if lab == r else r
                            k2 = sub(ks[1], other)
                            if nonneg(k2) and nonneg(sub(lab, (2, 2))) and add(ks[0], k2) == sub(lab, (2, 2)):
                                shifts.append((-1, lab, (ks[0], k2)))
                        for D, cv in g.chain(1).get((a, b), ()):
                            for sgn, lab, kk in shifts:
                                P.add_d([(0, c, ks[0]), (0, D[0], ks[1])], -lam2 * cv * sgn, ("rho", lab, kk))
                for row in P.terms.values():
                    # simple pole of J[0](z) O(0) tree-level: drop unknowns c_{(0,K)}
                    row = {k: v for k, v in row.items()
                           if not (k is not None and k[0] == z)}
                    if any(v != 0 for v in row.values()):
                        eqs.append(row)
    return eqs


def show(sol, free, tag):
    for k in sorted([k for k in list(sol) + free if k[0] == "rho" or (len(k) > 2 and k[2] == tag)], key=repr):
        if k in sol:
            v = sol[k]
            print("     ", k, "=", " + ".join((str(c) if kk is None else f"({c})*{kk}") for kk, c in v.items() if c != 0) or "0")
        else:
            print("     ", k, "= free")


if __name__ == "__main__":
    g = sl(3)
    basis = independent(g, trace_basis(g, 2))
    levels = [[(2, 2)], [(2, 2), (2, 3)], [(2, 2), (2, 3), (3, 2)]]
    if "--33" in sys.argv:
        levels.append([(2, 2), (2, 3), (3, 2), (3, 3)])
    for name, zb in (("J[0] strictly tree-level", []), ("J[K]J[0] two-loop term = KK only", kk_basis(g))):
        print(name)
        for totals in levels:
            t0 = time.time()
            sol, free, bad = solve(system(g, basis, zb, totals))
            print(f"  totals {totals}: consistent={not bad}  free={len(free)}  [{time.time()-t0:.0f}s]")
            show(sol, free, "KK")
            sys.stdout.flush()
