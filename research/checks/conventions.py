"""Checks of the K-tensor conventions (eq. (3.14)) and of how the code's tensors reproduce the paper.

Run from the project root:   PYTHONPATH=. python3 research/checks/conventions.py
"""
from fractions import Fraction as Fr
from itertools import product

from assoc.algebra import sl
from assoc.coeffs import alpha, beta, bj_scalar, i_scalar
from assoc.fcoeff import add, compositions, f, nonneg, sub

P3 = [(a, b) for a in range(3) for b in range(3)]

for N in (2, 3):
    g = sl(N); d = g.dim; R = range(d)
    # (3.14) coded literally, independently of algebra.chain()
    def K314(ds, a, b):
        vec = {a: Fr(1)}                       # running lower index
        for n, dd in enumerate(ds):
            new = {}
            for e, v in vec.items():
                for e2 in R:                    # f^{dd}_{e e2}
                    if g.f[e][e2][dd] != 0:
                        new[e2] = new.get(e2, 0) + v * g.f[e][e2][dd]
            if n < len(ds) - 1:                 # contract with K^{e2 e3}
                vec = {}
                for e2, v in new.items():
                    for e3 in R:
                        if g.Kup[e2][e3] != 0:
                            vec[e3] = vec.get(e3, 0) + v * g.Kup[e2][e3]
            else:
                vec = new
        return -vec.get(b, 0)
    for n in (1, 2, 3):
        ch = g.chain(n)
        for a, b in product(R, repeat=2):
            got = dict(ch.get((a, b), ()))
            for ds in product(R, repeat=n):
                assert got.get(ds, 0) == K314(ds, a, b)
    # K^{d}_{ab} = -f_ab^d ; transposition property K^{d_1..d_n}_{ba} = (-1)^n K^{d_n..d_1}_{ab} (below (3.16))
    for a, b, dd in product(R, repeat=3):
        assert K314((dd,), a, b) == -g.f[a][b][dd]
    for n in (2, 3):
        for a, b in product(R, repeat=2):
            for ds in product(R, repeat=n):
                assert K314(ds, b, a) == (-1) ** n * K314(ds[::-1], a, b)
    # (B.27): K^{cd} f^a_{c x} f^x_{d b} = 2 h^vee delta^a_b
    for a, b in product(R, repeat=2):
        v = sum(g.Kup[c][e] * g.f[c][x][a] * g.f[e][b][x] for c in R for e in R for x in R)
        assert v == (2 * g.hvee if a == b else 0)
    # tree level as the m = 0 member: physical coefficient = scalar * tensor
    for t, r in product(P3, repeat=2):
        k = sub(add(t, r), (1, 1))
        if not nonneg(k):
            continue
        X = r[0] * t[1] - r[1] * t[0]
        for a, b in product(R, repeat=2):
            # (2.12): J_a[t] J_b[r] contains  + K_ab (r^1 t^2 - r^2 t^1) F[t+r-1]
            tens = dict(g.chain(0).get((a, b), ())).get((), 0)
            assert i_scalar(0, t, r, (k,)) * tens == g.Kdn[a][b] * X
        if beta(t) > 0:
            for b in R:
                # (2.14): E[t] J_b[r] contains  + (t^1 r^2 - t^2 r^1)/beta(t)  Jt_b[t+r-1]
                tens = dict(g.jtensor(1).get(b, ()))
                for dd in R:
                    assert bj_scalar(0, t, r, (k,)) * tens.get((dd,), 0) == (t[0] * r[1] - t[1] * r[0]) * (dd == b)
    print(g.name, ": chain() == eq.(3.14) literally (n = 1,2,3); K^d_ab = -f_ab^d; transposition; (B.27);"
                  " tree-level F and E terms reproduce (2.12), (2.14)")

# The paper's own m = 1 check of j (the scalar equation at the end of B.3.1), multiplied by beta(t)
def b31(t, r, s, k1, k2, sgn, last=-1):
    """last = -1 is the equation as printed; last = +1 flips the sign of its final term."""
    J = lambda T, Rr, a, b: sgn * bj_scalar(1, T, Rr, (a, b))      # beta(T) j^(1)
    F = lambda T, Rr, a, b: f(1, T, Rr, (a, b))
    t1 = sub(t, (1, 1))
    v = J(t, add(r, s), k2, k1) - J(t, add(r, s), k1, k2) + J(t, s, sub(k1, r), k2) + J(t, r, k1, sub(k2, s))
    v += -J(t, s, k2, sub(k1, r)) - J(t, r, sub(k2, s), k1)
    v += alpha(r, t1) * F(sub(add(t, r), (1, 1)), s, k1, k2) - alpha(s, t1) * F(sub(add(t, s), (1, 1)), r, k2, k1)
    v += alpha(t, k1) * F(r, s, sub(add(k1, (1, 1)), t), k2) + last * alpha(t, k2) * F(r, s, k1, sub(add(k2, (1, 1)), t))
    return v
for last, label in ((-1, "as printed"), (+1, "with the sign of its last term flipped")):
    res = {1: [0, 0], -1: [0, 0]}
    for t, r, s in product(P3, repeat=3):
        if beta(t) == 0:
            continue
        for k1, k2 in compositions(sub(add(add(t, r), s), (2, 2)), 2):
            for sgn in (1, -1):
                res[sgn][1] += 1
                res[sgn][0] += b31(t, r, s, k1, k2, sgn, last) != 0
    print("B.3.1 scalar equation %s: fails %d/%d with j of (B.12); fails %d/%d with j -> -j" % (label, *res[1], *res[-1]))
