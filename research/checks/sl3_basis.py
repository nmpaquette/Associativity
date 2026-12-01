"""Two loops for a general algebra in the basis chosen by the user (2026-11-29):

  * J[0] J[K] is tree-level exact (soft factor: no loop corrections of any kind);
  * the dJt Jt sector of J[t]J[r] is a general invariant tensor (so the d, e terms of
    (B.38) are NOT assumed to vanish);
  * consequently the F-term coefficient is allowed to differ from (B.13) by the
    redefinition  J'[K] = J[K] + lam hbar^{3/2} rho_K(k1,k2) :F[k1] Jt[k2]: , i.e.
        i'_(t,r)(k1,k2) = i_(t,r)(k1,k2) + rho_{t+r}(k1,k2) - rho_r(k1,k2-t) - rho_t(k1,k2-r).

Run from the project root:   PYTHONPATH=. python3 research/checks/sl3_basis.py [N]     (N = 2 or 3, default 3)
"""
import sys, time
from fractions import Fraction as Fr
from itertools import product

from assoc.algebra import sl, trace_basis
from assoc.csolve import _poly, solve
from assoc.fcoeff import add, compositions, nonneg, sub

z = (0, 0)


def independent(g, basis):
    """Drop linearly dependent tensors from a list of (label, tensor)."""
    rows = {}
    for i, (lab, ten) in enumerate(basis):
        for ab, lst in ten.items():
            for ds, v in lst:
                rows.setdefault((ab, ds), {})[("x", i)] = v
    sol, free, _ = solve(list(rows.values()))
    dependent = {k[1] for k in free}
    return [b for i, b in enumerate(basis) if i not in dependent]


def system(g, basis, totals):
    lam2 = -g.lam2 / 3
    eqs = []
    for K in totals:
        kc = list(compositions(sub(K, (2, 2)), 2))
        for t in [(x, y) for x in range(K[0] + 1) for y in range(K[1] + 1)]:
            r = sub(K, t)
            bas = [] if (t == z or r == z) else basis            # J[0]J[K], J[K]J[0]: no loop terms
            for a, b, c in product(range(g.dim), repeat=3):
                P = _poly(g, 2, t, r, a, b, c, bas, kc, lam2)
                # the unknown part of T4:  -lam2 d[ (rho-shift) K^{d2}_{ab} Jt_c[k1] Jt_{d2}[k2] ]
                for ks in kc:
                    shifts = [(1, K, ks)]
                    for lab in (r, t):                           # - rho_r(k1, k2 - t) - rho_t(k1, k2 - r)
                        other = t if lab == r else r
                        k2 = sub(ks[1], other)
                        if nonneg(k2) and nonneg(sub(lab, (2, 2))) and add(ks[0], k2) == sub(lab, (2, 2)):
                            shifts.append((-1, lab, (ks[0], k2)))
                    for D, cv in g.chain(1).get((a, b), ()):
                        for sgn, lab, kk in shifts:
                            P.add_d([(0, c, ks[0]), (0, D[0], ks[1])], -lam2 * cv * sgn, ("rho", lab, kk))
                eqs += [row for row in P.terms.values() if any(v != 0 for v in row.values())]
    return eqs


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    g = sl(N)
    full = trace_basis(g, 2)
    basis = independent(g, full)
    print(f"{g.name}: {len(full)} trace tensors, {len(basis)} linearly independent invariants (a,b;d1,d2)")
    for totals in ([(2, 2)], [(2, 2), (2, 3)], [(2, 2), (2, 3), (3, 2), (3, 3)]):
        t0 = time.time()
        sol, free, bad = solve(system(g, basis, totals))
        rho = {k: (sol[k] if k in sol else None) for k in sorted([k for k in list(sol) + free if k[0] == "rho"], key=repr)}
        cfree = [k for k in free if k[0] != "rho"]
        print(f"totals {totals}: consistent={not bad}; c-unknowns free: {len(cfree)} of {len([k for k in list(sol)+free if k[0]!='rho'])}  [{time.time()-t0:.0f}s]")
        for k, v in rho.items():
            if v is None:
                print(f"     rho_{k[1]}{k[2]} = free")
            else:
                print(f"     rho_{k[1]}{k[2]} = " + (" + ".join((str(c) if kk is None else f"({c})*{kk}") for kk, c in v.items() if c != 0) or "0"))
        sys.stdout.flush()
        if N == 3 and totals[-1] == (2, 3):
            break
