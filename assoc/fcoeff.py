"""Exact OPE coefficients f^(m) of arXiv:2412.17168 (Fernandez & Paquette).

Conventions (paper section 2.5, 3.2-3.5)
----------------------------------------
The m-loop correction to the  Jtilde_a[t](z) J_b[r](0)  OPE is

    (1/z) hbar^m  f^(m)_{(t,r)}(k_1,...,k_{m+1})  K^{d_1...d_{m+1}}_{ab}
          : prod_j Jtilde_{d_j}[k_j] :

where every label is a pair of non-negative integers, t = (t^1, t^2), and the
k_j are constrained componentwise by  sum_j k_j = t + r - (m, m).

Here ``f(m, t, r, ks)`` returns f^(m)_{(t,r)}(k_1,...,k_{m+1}) with the FIRST
subscript the label of Jtilde and the SECOND the label of J.

Units
-----
Every f^(m) is a rational number times (16 pi^2)^(-m).  We return only the
rational part as a ``fractions.Fraction``, so all arithmetic is exact:

    f^(m)_paper = f(m, ...) / (16 pi^2)^m
"""

from fractions import Fraction
from functools import lru_cache
from math import factorial

Pair = tuple[int, int]


def add(x: Pair, y: Pair) -> Pair:
    return (x[0] + y[0], x[1] + y[1])


def sub(x: Pair, y: Pair) -> Pair:
    return (x[0] - y[0], x[1] - y[1])


def nonneg(*pairs: Pair) -> bool:
    return all(p[0] >= 0 and p[1] >= 0 for p in pairs)


def _m(R: Pair, k: Pair, l: Pair) -> Fraction:
    """Eq. (3.41) without the 1/(16 pi^2).

    Equals f^(1)_{(R),(1,0)}(k, l) = -f^(1)_{(R),(0,1)}(k, l), eqs. (3.38)-(3.39).
    """
    if not nonneg(R, k, l):
        return Fraction(0)
    num = factorial(R[0]) * factorial(R[1]) * factorial(1 + k[0] + k[1]) * factorial(l[0] + l[1])
    den = (
        factorial(k[0]) * factorial(k[1]) * factorial(l[0]) * factorial(l[1])
        * factorial(1 + R[0] + R[1])
    )
    return Fraction(num, den)


@lru_cache(maxsize=None)
def f1(t: Pair, r: Pair, k: Pair, l: Pair) -> Fraction:
    """One-loop coefficient f^(1)_{(t,r)}(k, l), eq. (3.42), in units 1/(16 pi^2).

    Eq. (3.42) is written in the paper for f_{(r,t)}; the names below are
    (A, B) = (first subscript, second subscript) to avoid any confusion.
    """
    A, B = t, r
    if not nonneg(A, B, k, l):
        return Fraction(0)
    if add(k, l) != sub(add(A, B), (1, 1)):
        return Fraction(0)
    tot = Fraction(0)
    for j in range(1, B[0] + 1):
        tot += _m((A[0] + B[0] - j, A[1] + B[1]), k, (l[0] + 1 - j, l[1]))
        tot -= _m((B[0] - j, B[1]), sub(k, A), (l[0] + 1 - j, l[1]))
    for j in range(1, B[1] + 1):
        tot -= _m((A[0], A[1] + B[1] - j), k, (l[0] - B[0], l[1] + 1 - j))
    return tot


@lru_cache(maxsize=None)
def f(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...], order: str = "1") -> Fraction:
    """m-loop coefficient f^(m)_{(t,r)}(k_1,...,k_{m+1}) in units (16 pi^2)^(-m).

    Uses the one-step recursion displayed above eq. (3.43), which lowers the
    second subscript by a unit vector s.  ``order`` picks which component is
    lowered first ("1": s=(1,0) while possible, as in eq. (3.44); "2": s=(0,1)
    first).  Both must agree; that is a consistency test, not a convention.
    """
    if len(ks) != m + 1:
        raise ValueError("f^(m) takes m+1 arguments")
    A, B = t, r
    if not nonneg(A, B, *ks):
        return Fraction(0)
    if (sum(k[0] for k in ks), sum(k[1] for k in ks)) != (A[0] + B[0] - m, A[1] + B[1] - m):
        return Fraction(0)
    if m == 0:
        # Tree level: Jtilde_a[t] J_b[r] ~ f_ab^d Jtilde_d[t+r] / z, and
        # K^{d}_{ab} = -f_ab^d, so the tree term is the m = 0 member with f^(0) = -1.
        return Fraction(-1)
    if A[0] + A[1] < m or B[0] + B[1] < m:
        return Fraction(0)
    if m == 1:
        return f1(A, B, ks[0], ks[1])

    if order == "1":
        s = (1, 0) if B[0] > 0 else (0, 1)
    else:
        s = (0, 1) if B[1] > 0 else (1, 0)
    Bs = sub(B, s)
    km, kl = ks[-2], ks[-1]

    # f^(m)_{(A,B-s)}(k_1, ..., k_{m+1} - s)
    tot = f(m, A, Bs, ks[:-1] + (sub(kl, s),), order)
    # - f^(m-1)_{(A,B-s)}(k_1..k_{m-1}, l) f^(1)_{(l,s)}(k_m, k_{m+1})
    l = sub(add(add(km, kl), (1, 1)), s)
    tot -= f(m - 1, A, Bs, ks[:-2] + (l,), order) * f1(l, s, km, kl)
    # + f^(m-1)_{(A,l)}(k_1..k_m) f^(1)_{(B-s,s)}(l, k_{m+1})
    l = sub(sub(B, (1, 1)), kl)
    tot += f(m - 1, A, l, ks[:-1], order) * f1(Bs, s, l, kl)
    return tot


def compositions(total: Pair, n: int):
    """All n-tuples of non-negative pairs summing componentwise to ``total``."""
    if total[0] < 0 or total[1] < 0:
        return
    if n == 1:
        yield (total,)
        return
    for a in range(total[0] + 1):
        for b in range(total[1] + 1):
            for rest in compositions((total[0] - a, total[1] - b), n - 1):
                yield ((a, b),) + rest


# --------------------------------------------------------------------------
# Continuation in the Jtilde label.
#
# The coefficient j of the E[t] J[r] OPE is written in the paper, eq. (B.12), in
# terms of f with first label t - (1,1).  For "edge" labels (t^1 = 0 or t^2 = 0,
# which are allowed for E) that label has a component -1.  Setting f to zero there
# breaks the E J J associativity (3.5) from t^1 + t^2 = 3 on; what (3.5) requires
# is eq. (3.42) and the recursion above (3.43) evaluated as they stand, dropping
# only the theta-function on the first label itself (research/checks/edge_labels.py).
# At tree level the same continuation is the statement f^(0) = -1.

@lru_cache(maxsize=None)
def f1c(A: Pair, B: Pair, k: Pair, l: Pair) -> Fraction:
    """Eq. (3.42) continued to first labels A with negative components."""
    if not nonneg(B, k, l) or add(k, l) != sub(add(A, B), (1, 1)):
        return Fraction(0)
    tot = Fraction(0)
    for j in range(1, B[0] + 1):
        tot += _m((A[0] + B[0] - j, A[1] + B[1]), k, (l[0] + 1 - j, l[1]))
        tot -= _m((B[0] - j, B[1]), sub(k, A), (l[0] + 1 - j, l[1]))
    for j in range(1, B[1] + 1):
        tot -= _m((A[0], A[1] + B[1] - j), k, (l[0] - B[0], l[1] + 1 - j))
    return tot


@lru_cache(maxsize=None)
def fc(m: int, A: Pair, B: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """f^(m)_{(A,B)} continued to first labels A with negative components.

    Coincides with ``f`` whenever A is an ordinary label.
    """
    if nonneg(A):
        return f(m, A, B, ks)
    if len(ks) != m + 1:
        raise ValueError("f^(m) takes m+1 arguments")
    if not nonneg(B, *ks):
        return Fraction(0)
    if (sum(k[0] for k in ks), sum(k[1] for k in ks)) != (A[0] + B[0] - m, A[1] + B[1] - m):
        return Fraction(0)
    if m == 0:
        return Fraction(-1)
    if m == 1:
        return f1c(A, B, ks[0], ks[1])
    if B == (0, 0):
        return Fraction(0)
    s = (1, 0) if B[0] > 0 else (0, 1)
    Bs = sub(B, s)
    km, kl = ks[-2], ks[-1]
    tot = fc(m, A, Bs, ks[:-1] + (sub(kl, s),))
    l = sub(add(add(km, kl), (1, 1)), s)
    tot -= fc(m - 1, A, Bs, ks[:-2] + (l,)) * f1(l, s, km, kl)
    l = sub(sub(B, (1, 1)), kl)
    tot += fc(m - 1, A, l, ks[:-1]) * f1(Bs, s, l, kl)
    return tot
