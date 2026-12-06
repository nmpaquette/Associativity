"""The gauge kernel f^(m): exact OPE coefficients of Jtilde J in arXiv:2412.17168.

The m-loop term of the  Jtilde_a[t](z) J_b[r](0)  OPE is

    (1/z) hbar^m  f^(m)_{(t,r)}(k_1,...,k_{m+1})  K^{d_1...d_{m+1}}_{ab}  : prod_j Jtilde_{d_j}[k_j] :

Every label is a pair of non-negative integers, t = (t^1, t^2), and the output labels obey
sum_j k_j = t + r - (m, m).  ``f(m, t, r, ks)`` returns f^(m)_{(t,r)}(k_1,...,k_{m+1}); the FIRST
subscript is the label of Jtilde and the SECOND that of J.  Every other coefficient in this
package is built from f.

Formulas: one loop is the factorial expression (2.4)-(2.5) of the formula reference
(docs/coefficients/); higher loops follow from the one-step recursion that lowers the second
label by a unit vector, which the reference unrolls into the finite sum (2.10).

Units.  f^(m) is a rational number times u^m, u = 1/(16 pi^2).  Only the rational part is
returned, as a ``fractions.Fraction``, so all arithmetic is exact:

    f^(m) in the paper's normalisation = f(m, ...) * u^m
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
    """The one-loop seed m(R; k, l) of reference eq. (2.4), without its factor u.

    It equals f^(1)_{(R),(1,0)}(k, l) = -f^(1)_{(R),(0,1)}(k, l).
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
    """One-loop kernel f^(1)_{(t,r)}(k, l), reference eq. (2.5), in units u.

    Below, (A, B) = (first subscript, second subscript) = (label of Jtilde, label of J).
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
    """m-loop kernel f^(m)_{(t,r)}(k_1,...,k_{m+1}) in units u^m.

    Uses the one-step recursion that lowers the second subscript by a unit vector s (the
    recursion that reference eq. (2.10) unrolls).  ``order`` picks which component is lowered
    first: "1" lowers by s = (1,0) while possible, "2" by s = (0,1).  Both must give the same
    answer; that is a consistency test (tests/test_fcoeff.py), not a convention.
    """
    if len(ks) != m + 1:
        raise ValueError("f^(m) takes m+1 arguments")
    A, B = t, r
    if not nonneg(A, B, *ks):
        return Fraction(0)
    if (sum(k[0] for k in ks), sum(k[1] for k in ks)) != (A[0] + B[0] - m, A[1] + B[1] - m):
        return Fraction(0)
    if m == 0:
        # Tree level: Jtilde_a[t] J_b[r] ~ f_ab^d Jtilde_d[t+r] / z.  Since K^{d}_{ab} = -f_ab^d,
        # the tree term is the m = 0 member of the family, with f^(0) = -1.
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
