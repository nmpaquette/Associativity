"""Fibre-SL(2)-reduced form of the chain scalars b_K, c_K: first closed forms in the degrees.

Covariance makes b_K^(m)_{(t,r)}(k_1..k_m) an SL(2)-invariant tensor in the labels.  When all outputs
but one are Jt[0,0] the invariant is unique: m contractions of t with r,

    Omega_m(t, r) = sum_s (-1)^s C(m,s) [t1]_{m-s} [t2]_s [r2]_{m-s} [r1]_s      ([x]_n falling factorial),

so the scalar is  (reduced coefficient depending only on T = t1+t2, R = r1+r2) x Omega_m(t, r).
This script checks that statement (the ratio is the same for every t, r of given degrees) and the
closed forms found for the reduced coefficients at two loops (units u^2; chain order of outputs):

  outputs (Jt[0], Jt[k]):
    b_K                         = -(TR - T - R + 2) / (6 T (T-1) R (T+R-2))
    gamma_2 (derivative on k)   = -(R^2 - R + 2 + TR) / (12 T R (T+R-2)(T+R-1))
    gamma_1 (derivative on [0]) : NOT rational in T, R: harmonic numbers H_R appear,
        T = 2:  [2 (R+1) H_R - R (R+3)] / (12 R (R-1)(R+1))
        T = 3:  [3 (R+1)(R+2) H_R - (R^3 + 7R^2 + 9R + 1)] / (18 R (R-1)(R+1)(R+2))
  outputs (Jt[k], Jt[0]):
    b_K                         = the same with T <-> R
    gamma_1 (derivative on k)   = (T^2 - T^2 R - T R^2 + 4TR - 5T + 2R^2 - 4R + 2) / (12 T R (R-1)(T+R-2)(T+R-1))

One loop: b_K = -Omega_1/6 for all degrees.  Found by exact fitting on T, R = 2..12 (rational ones)
and R = 2..29 (harmonic ones); conjectural beyond the ranges checked here.

    PYTHONPATH=. python3 research/checks/reduced_coefficients.py [max degree, default 9]
"""
import sys
from fractions import Fraction as Fr
from math import comb

from assoc import kpq


def ff(n, k):
    r = 1
    for i in range(k):
        r *= n - i
    return r


def omega(m, t, r):
    return sum((-1) ** s * comb(m, s) * ff(t[0], m - s) * ff(t[1], s) * ff(r[1], m - s) * ff(r[0], s) for s in range(m + 1))


def reduced(m, T, R, slot, fn):
    """the common ratio fn / Omega_m over all labels of degrees (T, R); output `slot` (0-based) is the
    non-trivial one.  Asserts that the ratio is unique."""
    vals = set()
    for t1 in range(T + 1):
        for r1 in range(R + 1):
            t, r = (t1, T - t1), (r1, R - r1)
            k = (t[0] + r[0] - m, t[1] + r[1] - m)
            if min(k) < 0:
                continue
            v = fn(m, t, r, tuple(k if i == slot else (0, 0) for i in range(m)))
            c = omega(m, t, r)
            if c == 0:
                assert v == 0, (t, r, v)
            else:
                vals.add(v / c)
    assert len(vals) == 1, (m, T, R, slot, vals)
    return vals.pop()


def H(n):
    return sum(Fr(1, i) for i in range(1, n + 1))


if __name__ == '__main__':
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    b = lambda m, t, r, ks: kpq.b_K(m, t, r, ks)
    g = lambda mark: (lambda m, t, r, ks: kpq._chain_marked(m, t, r, ks, mark))
    n = 0
    for T in range(1, top + 1):
        for R in range(1, top + 1):
            assert reduced(1, T, R, 0, b) == Fr(-1, 6)
    for T in range(2, top + 1):
        for R in range(2, top + 1):
            bk = -Fr(T * R - T - R + 2, 6 * T * (T - 1) * R * (T + R - 2))
            assert reduced(2, T, R, 1, b) == bk and reduced(2, R, T, 0, b) == bk
            assert reduced(2, T, R, 1, g(2)) == -Fr(R * R - R + 2 + T * R, 12 * T * R * (T + R - 2) * (T + R - 1))
            assert reduced(2, T, R, 0, g(1)) == Fr(T * T - T * T * R - T * R * R + 4 * T * R - 5 * T + 2 * R * R - 4 * R + 2,
                                                   12 * T * R * (R - 1) * (T + R - 2) * (T + R - 1))
            n += 1
    for R in range(2, 2 * top):
        assert reduced(2, 2, R, 1, g(1)) == (2 * (R + 1) * H(R) - R * (R + 3)) / (12 * R * (R - 1) * (R + 1))
        assert reduced(2, 3, R, 1, g(1)) == (3 * (R + 1) * (R + 2) * H(R) - (R ** 3 + 7 * R * R + 9 * R + 1)) / (18 * R * (R - 1) * (R + 1) * (R + 2))
    for m in (3, 4):                                    # uniqueness of the ratio at higher loops
        for T in range(m, m + 3):
            for R in range(m, m + 3):
                for slot in range(m):
                    reduced(m, T, R, slot, b)
                    for mark in range(1, m + 1):
                        reduced(m, T, R, slot, g(mark))
    print(f"ok: one loop -1/6; two-loop closed forms on {n} degree pairs (T, R <= {top}); harmonic forms for T = 2, 3, "
          f"R < {2 * top}; reduced ratio unique at 3 and 4 loops")
