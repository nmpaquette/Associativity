"""Checks of f^(m) against identities stated in arXiv:2412.17168.

Run with:  python tests/test_fcoeff.py      (or pytest)
"""

import itertools
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from assoc.fcoeff import add, compositions, f, f1, sub  # noqa: E402


def pairs(n):
    return [(a, b) for a in range(n + 1) for b in range(n + 1)]


def F(m, t, r, ks, order="1"):
    """f^(m) extended by zero to negative labels / arguments."""
    return f(m, t, r, tuple(ks), order)


def test_strong_generators():
    # footnote 24: f_{(0,1)(1,0)}(0,0) = -f_{(1,0)(0,1)}(0,0) = 1/(32 pi^2)
    z = (0, 0)
    assert f1((0, 1), (1, 0), z, z) == Fraction(1, 2)
    assert f1((1, 0), (0, 1), z, z) == Fraction(-1, 2)


def test_special_cases_3_38():
    from math import factorial as fa
    for R in pairs(4):
        for s, sign in (((1, 0), 1), ((0, 1), -1)):
            tot = sub(add(R, s), (1, 1))
            for k, l in compositions(tot, 2):
                want = sign * Fraction(
                    fa(R[0]) * fa(R[1]) * fa(1 + k[0] + k[1]) * fa(l[0] + l[1]),
                    fa(R[0] + R[1] + 1) * fa(k[0]) * fa(k[1]) * fa(l[0]) * fa(l[1]),
                )
                assert f1(R, s, k, l) == want, (R, s, k, l)


def test_reflection_symmetry():
    # f_{(r,t)}(k_{m+1},...,k_1) = (-1)^m f_{(t,r)}(k_1,...,k_{m+1})
    for m, N in ((1, 3), (2, 3), (3, 2)):
        for t, r in itertools.product(pairs(N), repeat=2):
            for ks in compositions(sub(add(t, r), (m, m)), m + 1):
                assert F(m, r, t, ks[::-1]) == (-1) ** m * F(m, t, r, ks), (m, t, r, ks)


def test_recursion_order_independent():
    for m, N in ((2, 3), (3, 2)):
        for t, r in itertools.product(pairs(N), repeat=2):
            for ks in compositions(sub(add(t, r), (m, m)), m + 1):
                assert F(m, t, r, ks, "1") == F(m, t, r, ks, "2"), (m, t, r, ks)


def assoc_3_16(m, r, t, s, ks):
    """lhs - rhs of eq. (3.18) of the paper (associativity of Jt J J), subscripts as written there."""
    ks = tuple(ks)
    val = F(m, r, add(t, s), ks)
    val -= F(m, add(t, r), s, ks)
    val += F(m, t, s, (sub(ks[0], r),) + ks[1:])
    val -= F(m, r, t, ks[:-1] + (sub(ks[-1], s),))
    for n in range(1, m):
        # f^(m-n)_{(r,t)}(k_1..k_{m-n}, l) f^(n)_{(l,s)}(k_{m-n+1}..k_{m+1})
        tail = ks[m - n:]
        l = sub(add((sum(k[0] for k in tail), sum(k[1] for k in tail)), (n, n)), s)
        val += F(m - n, r, t, ks[: m - n] + (l,)) * F(n, l, s, tail)
        # f^(m-n)_{(t,s)}(l, k_{n+2}..k_{m+1}) f^(n)_{(r,l)}(k_1..k_{n+1})
        head = ks[: n + 1]
        l = sub(add((sum(k[0] for k in head), sum(k[1] for k in head)), (n, n)), r)
        val -= F(m - n, t, s, (l,) + ks[n + 1:]) * F(n, r, l, head)
    return val


def test_associativity_3_16():
    count = 0
    for m, N in ((1, 2), (2, 2), (3, 2)):
        for r, t, s in itertools.product(pairs(N), repeat=3):
            for ks in compositions(sub(add(add(r, t), s), (m, m)), m + 1):
                assert assoc_3_16(m, r, t, s, ks) == 0, (m, r, t, s, ks)
                count += 1
    print(f"  eq. (3.18) verified on {count} instances")


def test_one_loop_sum_rule():
    # sum_{l1+l2=t+r-1} f^(1)_{(t,r)}(l1,l2) = (t^2 r^1 - t^1 r^2)/(32 pi^2)
    for t, r in itertools.product(pairs(5), repeat=2):
        tot = sum(f1(t, r, k, l) for k, l in compositions(sub(add(t, r), (1, 1)), 2))
        assert tot == Fraction(t[1] * r[0] - t[0] * r[1], 2), (t, r)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
