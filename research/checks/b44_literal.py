"""Eqs. (B.43) = (B.44) of the paper coded literally in tensor form (sl(2), axion only),
with every tensor built from eq. (3.14) and the section-3.2 formulas, and
lambda-hat^2 = lambda^2 / (12 (2 pi i)^2) = -(8/3) u,  u = 1/(16 pi^2).

Two obvious index misprints are fixed: in (B.43) the second term's upper indices are
(e_1 d_1); in (B.44) the first term is i[k_1,k_2]^{d_2}_{ab} delta^{d_1}_c.

Run from the project root:   PYTHONPATH=. python3 research/checks/b44_literal.py
"""
import sys
from fractions import Fraction as Fr
from itertools import product

import assoc.csolve as cs
from assoc.algebra import sl
from assoc.coeffs import bj_scalar, i_scalar
from assoc.csolve import solve_c
from assoc.fcoeff import add, compositions, f, sub
sys.path.insert(0, "checks")
from two_loop import c1_paper, c2_paper

g = sl(2)
R = range(g.dim)
lam2 = -g.lam2 / 3
hh = 2 * g.hvee
CH = {n: {(a, b): dict(g.chain(n).get((a, b), ())) for a in R for b in R} for n in (1, 2, 3)}
JT = {x: dict(g.jtensor(2).get(x, ())) for x in R}


def K(ds, a, b):
    return CH[len(ds)][(a, b)].get(tuple(ds), 0)


def residuals(t, r, c1, c2, jsign=1):
    p1 = sub(add(t, r), (1, 1))

    def C(T, Rr, k1, k2, d1, d2, a, b):       # c^(2)_{(T,R)}[k1,k2]^{d1 d2}_{ab}
        return hh * (c1(T, Rr, k1, k2) * K((d1, d2), a, b) + c2(T, Rr, k1, k2) * K((d2, d1), a, b))

    def a1(l1, l2, e1, e2, a, b):
        return f(1, t, r, (l1, l2)) * K((e1, e2), a, b) + f(1, t, r, (l2, l1)) * K((e2, e1), a, b)

    def a2(k1, k2, k3, d1, d2, d3, a, b):
        return (f(2, t, r, (k1, k2, k3)) * K((d1, d2, d3), a, b) + f(2, t, r, (k2, k1, k3)) * K((d2, d1, d3), a, b)
                + f(2, t, r, (k2, k3, k1)) * K((d2, d3, d1), a, b))

    bad = tot = 0
    for k1, k2 in compositions(sub(add(t, r), (2, 2)), 2):
        for a, b, c, d1, d2 in product(R, repeat=5):
            lhs = 0
            for e1 in R:
                lhs += C(t, r, k1, k2, d1, e1, a, b) * g.f[c][e1][d2]
                lhs -= C(t, r, k2, k1, e1, d1, a, b) * g.f[c][e1][d2]
                lhs += C(t, r, k1, k2, d1, d2, a, e1) * g.f[b][c][e1]
                lhs -= C(r, t, k1, k2, d1, d2, b, e1) * g.f[a][c][e1]

            def y(k1, k2, d1, d2):
                v = -lam2 * i_scalar(1, t, r, (k1, k2)) * K((d2,), a, b) * (d1 == c)
                v += jsign * lam2 * bj_scalar(1, t, r, (k1, k2)) * g.Kdn[a][c] * JT[b].get((d1, d2), 0)
                v -= jsign * lam2 * bj_scalar(1, r, t, (k1, k2)) * g.Kdn[b][c] * JT[a].get((d1, d2), 0)
                for l1, l2 in compositions(p1, 2):
                    fv = f(1, l2, l1, (k1, k2))
                    if fv:
                        for e1, e2, e3 in product(R, repeat=3):
                            v += a1(l1, l2, e1, e2, a, b) * fv * K((d1, d2), e2, e3) * g.f[e1][c][e3]
                for l1, l2 in compositions(k1, 2):
                    for e1, e2, e3 in product(R, repeat=3):
                        w = g.f[c][e1][e3] * g.f[e3][e2][d1]
                        if w:
                            v += (a2(l1, l2, k2, e1, e2, d2, a, b) + a2(l1, k2, l2, e1, d2, e2, a, b)) * w
                return v
            rhs = y(k1, k2, d1, d2) + y(k2, k1, d2, d1)
            tot += 1
            bad += lhs != rhs
    return bad, tot


if __name__ == "__main__":
    for t, r in [((1, 1), (1, 1)), ((1, 1), (2, 2)), ((1, 1), (1, 2)), ((0, 1), (2, 2)), ((1, 2), (2, 1))]:
        sols = {}
        for sj in (1, -1):
            cs.SJ = sj
            sol, free, bad = solve_c(g, 2, t, r)
            val = {k: v[None] for k, v in sol.items()}
            sols[sj] = (lambda T, Rr, k1, k2, val=val: val[(T, Rr, 1, (k1, k2))],
                        lambda T, Rr, k1, k2, val=val: val[(T, Rr, 2, (k1, k2))])
        cs.SJ = 1
        print(f"t={t} r={r}:")
        for name, (c1, c2) in (("c of (B.41),(B.42)", (c1_paper, c2_paper)), ("c with j-terms of (B.40) flipped", sols[1])):
            b1, tot = residuals(t, r, c1, c2, 1)
            b2, _ = residuals(t, r, c1, c2, -1)
            print(f"    {name:34s} (B.43)=(B.44) as printed: fails {b1}/{tot};  with its j-terms flipped: fails {b2}/{tot}")
