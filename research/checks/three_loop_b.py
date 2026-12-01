"""Three loops, su(2): the solved c against the closed-form b, at tensor level.

The relation tested is (3.11):  c_(t,r)[k]_{ab} d_1(Pi) + c_(r,t)[k]_{ba} d_1(Pi) = d( b_(t,r)[k]_{ab} Pi ),
with b[k]^{d..}_{ab} = 2 h^vee b(k) K^{d..}_{ab}.  (The scalar form (B.49) is ambiguous in su(2)
from m = 3 on: the chain tensors themselves are still independent there, but the associativity
map acting on them has a kernel, so scalar representatives are not unique.)

Run from the project root:   PYTHONPATH=. python3 research/checks/three_loop_b.py
"""
from itertools import product

from assoc.algebra import sl
from assoc.coeffs import b_scalar
from assoc.csolve import Poly, chain_basis, equations, solve
from assoc.fcoeff import add, compositions, sub

g = sl(2)
RR = range(g.dim)


def skew_rows(m, t, r, **bopts):
    basis = chain_basis(g, m)
    ks_all = list(compositions(sub(add(t, r), (m, m)), m))
    rows = []
    for a, b in product(RR, repeat=2):
        P = Poly()
        for T, R, A, B in ((t, r, a, b), (r, t, b, a)):
            for lab, ten in basis:
                for ds, cv in ten.get((A, B), ()):
                    for ks in ks_all:
                        P.add([(1, ds[0], ks[0])] + [(0, ds[i], ks[i]) for i in range(1, m)], cv, (T, R, lab, ks))
        for ks in ks_all:
            bv = b_scalar(m, t, r, ks, **bopts)
            if bv:
                for D, cv in g.chain(m).get((a, b), ()):
                    P.add_d([(0, D[i], ks[i]) for i in range(m)], -2 * g.hvee * bv * cv)
        rows += [row for row in P.terms.values() if any(v != 0 for v in row.values())]
    return rows


if __name__ == "__main__":
    variants = (("b as printed in section 3.2", dict(paper_j_sign=True, alternate_submax=False)),
                ("j-terms flipped (B.44)", dict(paper_j_sign=False, alternate_submax=False)),
                ("j flipped + sub-maximal terms x (-1)^(m-n+1)", dict(paper_j_sign=False, alternate_submax=True)),
                ("j printed + sub-maximal terms x (-1)^(m-n+1)", dict(paper_j_sign=True, alternate_submax=True)))
    for m, pairs in ((2, [((1, 1), (1, 2)), ((1, 2), (2, 1)), ((0, 3), (2, 0)), ((2, 2), (1, 2))]),
                     (3, [((1, 2), (2, 1)), ((0, 3), (3, 0)), ((0, 2), (3, 1)), ((1, 1), (2, 2)), ((2, 2), (2, 2)),
                          ((1, 2), (3, 2)), ((0, 3), (3, 1)), ((1, 3), (3, 1)), ((2, 2), (2, 3)), ((0, 4), (3, 1)), ((1, 3), (4, 1))])):
        print(f"m = {m}: number of label pairs (of {len(pairs)}) where the solved c is INCONSISTENT with each form of b")
        fails = {name: [] for name, _ in variants}
        for t, r in pairs:
            eqs = equations(g, m, t, r) + (equations(g, m, r, t) if t != r else [])
            for name, opts in variants:
                if solve(eqs + skew_rows(m, t, r, **opts))[2]:
                    fails[name].append((t, r))
        for name, _ in variants:
            print(f"   {name:48s}: {len(fails[name])}   {fails[name][:4] if fails[name] else ''}", flush=True)
