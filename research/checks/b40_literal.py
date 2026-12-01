"""Eqs. (B.39) = (B.40) of the paper coded literally (su(2), f = epsilon, K^{ab} = kappa delta^{ab},
kappa = -2, lambda^2 = 8, adjoint traces), tested against candidate two-loop c_1, c_2.

Run from the project root:   PYTHONPATH=. python3 research/checks/b40_literal.py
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

kap, hv, lam2 = -2, 2, Fr(-8, 3)          # lambda-hat^2 = -lambda^2/(48 pi^2) = -(8/3) u


def eps(a, b, c):
    return (a - b) * (b - c) * (c - a) // 2 if len({a, b, c}) == 3 else 0


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def make_tr(adj_sign):
    T = [[[adj_sign * eps(a, b, c) for c in range(3)] for b in range(3)] for a in range(3)]   # (T_a)_{bc}
    I = [[int(i == j) for j in range(3)] for i in range(3)]
    def comm(A, B): return [[x - y for x, y in zip(r1, r2)] for r1, r2 in zip(mm(A, B), mm(B, A))]
    def acom(A, B): return [[x + y for x, y in zip(r1, r2)] for r1, r2 in zip(mm(A, B), mm(B, A))]
    def tr(*Ms):
        P = I
        for M in Ms:
            P = mm(P, M)
        return sum(P[i][i] for i in range(3))
    return T, comm, acom, tr


def S(fn, tot):
    return sum(fn(l1, l2) for l1, l2 in compositions(tot, 2))


def residuals(t, r, c1, c2, adj_sign=-1, jsign=1):
    """number of (a,b,c,d,e,k1,k2) with lhs != rhs, and the total number checked"""
    T, comm, acom, tr = make_tr(adj_sign)
    F1 = lambda A, B, *ks: f(1, A, B, ks)
    F2 = lambda *ks: f(2, t, r, ks)
    p1 = sub(add(t, r), (1, 1))
    bad = tot = 0
    for k1, k2 in compositions(sub(add(t, r), (2, 2)), 2):
        for a, b, c, d, e in product(range(3), repeat=5):
            def rhs_half(k1, k2, d, e):
                v = lam2 * i_scalar(1, t, r, (k1, k2)) * eps(a, b, e) * (c == d)
                v += jsign * lam2 * bj_scalar(1, t, r, (k1, k2)) * eps(d, b, e) * (a == c)
                v -= jsign * lam2 * bj_scalar(1, r, t, (k1, k2)) * eps(d, a, e) * (b == c)
                v += kap**2 * S(lambda l1, l2: F1(t, r, l1, l2) * F1(l2, l1, k1, k2), p1) * tr(T[a], T[b], T[d], T[e], T[c])
                v -= kap**2 * S(lambda l1, l2: F1(t, r, l2, l1) * F1(l2, l1, k1, k2), p1) * tr(T[a], T[b], T[c], T[e], T[d])
                v += kap**2 * S(lambda l1, l2: F2(l1, l2, k2), k1) * tr(T[a], comm(T[b], T[e]), acom(T[c], T[d]))
                v -= kap**2 * S(lambda l1, l2: F2(l1, k2, l2), k1) * tr(T[a], T[e], T[b], acom(T[c], T[d]))
                v += kap**2 * S(lambda l1, l2: F2(k2, l1, l2), k1) * tr(T[a], acom(T[b], acom(T[c], T[d])), T[e])
                return v
            rhs = rhs_half(k1, k2, d, e) + rhs_half(k2, k1, e, d)
            lhs = 0
            for d1, d2 in product(range(3), repeat=2):
                lhs += 2 * hv * kap * (c1(t, r, k1, k2) - c2(t, r, k2, k1)) * eps(a, d2, d) * eps(b, d2, d1) * eps(c, d1, e)
                lhs += 2 * hv * kap * (c2(t, r, k1, k2) - c1(t, r, k2, k1)) * eps(a, d2, d1) * eps(b, d2, d) * eps(c, d1, e)
                lhs += 2 * hv * kap * c1(t, r, k1, k2) * eps(a, d2, d) * eps(d1, d2, e) * eps(b, c, d1)
                lhs += 2 * hv * kap * c2(t, r, k1, k2) * eps(a, d2, e) * eps(d1, d2, d) * eps(b, c, d1)
                lhs -= 2 * hv * kap * c1(r, t, k1, k2) * eps(b, d2, d) * eps(d1, d2, e) * eps(a, c, d1)
                lhs -= 2 * hv * kap * c2(r, t, k1, k2) * eps(b, d2, e) * eps(d1, d2, d) * eps(a, c, d1)
            tot += 1
            bad += lhs != rhs
    return bad, tot


if __name__ == "__main__":
    g = sl(2)
    for t, r in [((1, 1), (1, 1)), ((1, 1), (2, 2)), ((1, 1), (1, 2)), ((0, 1), (2, 2)), ((1, 2), (2, 1))]:
        sols = {}
        for sj in (1, -1):
            cs.SJ = sj
            sol, free, bad = solve_c(g, 2, t, r)
            val = {k: v[None] for k, v in sol.items()}
            sols[sj] = (lambda T, R, k1, k2, val=val: val[(T, R, 1, (k1, k2))],
                        lambda T, R, k1, k2, val=val: val[(T, R, 2, (k1, k2))])
        cs.SJ = 1
        line = f"t={t} r={r}:"
        for name, (c1, c2) in (("c of (B.41),(B.42)", (c1_paper, c2_paper)), ("my c (j-sign as I derive)", sols[1])):
            for adj in (-1, 1):
                for js in (1, -1):
                    bad, tot = residuals(t, r, c1, c2, adj, js)
                    line += f"\n    {name:28s} adjoint sign {adj:+d}, (B.40) j-terms x{js:+d}: fails {bad}/{tot}"
        print(line)
