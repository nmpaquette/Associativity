"""The two-loop double pole of J_c[0](z) J_d[2,2](0), modulo redefinitions of J[2,2].

Paper basis (i, j, g, h, k, l as printed), b and c on all invariant tensors, nothing else
imposed.  The double pole is   hbar^2 u^2 ( A K_cd K^{d1d2} + B delta_c^{d1} delta_d^{d2} )
:Jt_d1[0] Jt_d2[0]:   (for sl(2) these two structures span everything).  A redefinition
J[2,2] -> J[2,2] + hbar^2 y f :dJt Jt: moves A and B but not A + B.  Redefinitions that touch
i and j:   J'[K] = J[K] + lam hbar^{3/2} rho :F Jt:   shifts B by -lam2*rho,
           E'[K] = E[K] + lam hbar^{3/2} sigma K^{de}:Jt_d Jt_e:   shifts A by +lam2*beta(K)*sigma,
with lam2 = lam-hat^2 hbar/u = -lambda^2/3.  So J[0] J'[2,2] is tree-level iff
A + B = lam2*(rho - 4 sigma); the audit's values rho = -2/3, sigma = 1/12 need A + B = lambda^2/3.

    PYTHONPATH=. python3 research/checks/soft_invariant.py
"""
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl, su2_eps
from assoc.csolve import solve
from assoc.matter import PaperMatter
from assoc.paper import Paper

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


z, K = (0, 0), (2, 2)
labels = [(x, y) for x in range(3) for y in range(3) if x + y <= 2]


def affine(sol, free, key):
    if key in sol:
        return dict(sol[key])
    return {key: Fr(1)} if key in free else {}


def invariant(P, name):
    g = P.g
    J = P.gens('J', labels)
    sol, free, bad = solve(P.equations(product(J, J, J)))
    assert not bad, "inconsistent"
    ks = (z, z)
    # double-pole tensor D[(c,d,d1,d2)] as affine forms, symmetrised in d1 <-> d2
    D = {}
    for lab, ten in P.basis2(2):
        form = affine(sol, free, ('b', 2, z, K, lab, ks))
        for (c, d), lst in ten.items():
            for ds, tv in lst:
                for dd in (ds, ds[::-1]):
                    row = D.setdefault((c, d) + dd, {})
                    for fk, fv in form.items():
                        row[fk] = row.get(fk, 0) + tv * fv / 2
    comps = set(D)
    KK = {(c, d, d1, d2): g.Kdn[c][d] * g.Kup[d1][d2] for c, d, d1, d2 in product(range(g.dim), repeat=4)}
    S = {(c, d, d1, d2): Fr(int(c == d1 and d == d2) + int(c == d2 and d == d1), 2)
         for c, d, d1, d2 in product(range(g.dim), repeat=4)}
    parts = {fk for row in D.values() for fk in row}
    AB = {}
    for fk in parts:
        rows = [{'A': KK[x], 'B': S[x], None: -D.get(x, {}).get(fk, 0)} for x in KK]
        s2, f2, bad2 = solve(rows)
        assert not bad2 and not f2, "double pole not in span{KK, delta delta}"
        AB[fk] = (s2['A'].get(None, 0), s2['B'].get(None, 0))
    A0, B0 = AB.get(None, (0, 0))
    moving = {fk: v for fk, v in AB.items() if fk is not None and v != (0, 0)}
    sums = {v[0] + v[1] for v in moving.values()}
    lam2 = P.lam2
    print(f"{name}: lam2={lam2}  A={A0} B={B0} (+{len(moving)} free directions, each with dA+dB in {sorted(map(str,sums))})"
          f"   A+B={A0+B0}   -lam2={-lam2}   lam2*(rho-4sigma) at rho=-2/3,sigma=1/12: {lam2*(Fr(-2,3)-Fr(1,3))}")
    return A0 + B0


if __name__ == "__main__":
    invariant(Paper(su2_eps(), 2, mode=PRINTED), "su(2) eps basis, axion only (lambda^2=8)")
    g = sl(2)
    invariant(Paper(g, 2, mode=PRINTED), "sl(2) Chevalley basis, axion only (lambda^2=8)")
    for nf in (1, 3, 5, 8):
        invariant(PaperMatter(g, 2, nf, lam2=-Fr(8 - nf) / 3, mode=PRINTED), f"sl(2), N_f={nf} (lambda^2={8-nf})")
