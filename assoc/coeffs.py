"""The axion coefficients i and j, written in terms of the gauge kernel f.

These are eqs. (4.2) and (4.4)-(4.5) of the formula reference
(docs/coefficients/closed_form_coefficients_reference.pdf).  Both are compatible with the linear
action of the fibre SL(2) on the towers, and both use f only at physical labels: an f with a
negative label is zero.

Units: like f, a coefficient at loop order m is returned as a rational multiple of u^m with
u = 1/(16 pi^2); see fcoeff.py.
"""

from fractions import Fraction
from functools import lru_cache

from .fcoeff import Pair, add, f, nonneg, sub


def alpha(t: Pair, k: Pair) -> int:
    """alpha(t, k) = t^2 (k^1 + 1) - t^1 (k^2 + 1)."""
    return t[1] * (k[0] + 1) - t[0] * (k[1] + 1)


def beta(t: Pair) -> int:
    """beta(t) = t^1 + t^2, the degree of a label."""
    return t[0] + t[1]


def psum(ks) -> Pair:
    """Componentwise sum of a list of labels."""
    return (sum(k[0] for k in ks), sum(k[1] for k in ks))


@lru_cache(maxsize=None)
def i_coefficient(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """i^(m)_{(t,r)}(k_1..k_{m+1}): the F[k_1] Jt^m term of J_a[t] J_b[r], reference eq. (4.2).

    k_1 is the label of F and the labels obey  sum k = t + r - (m+1)(1,1).  m = 0 is tree level.

    Write k^(j)[q] = (k_2..k_j, q, k_{j+1}..k_{m+1}) for the list with q inserted after the first
    j - 1 of the remaining labels, and k^(j,l)[q; w] for the same list with k_l replaced by w.  Then

      i = -1/(beta(k_1)+3) sum_{j=1}^{m+1} {
            (k1^1+1)(k1^2+1) [t^1 - t^2 - sum_{l=2}^{j} (k_l^1 - k_l^2)] f_(t,r)(k^(j)[k_1+(1,1)])
          + (k1^2+1)(k1^2+2) [ t^1 f_(t+(-1,1),r)(k^(j)[k_1+(0,2)])
                               - sum_{l=2}^{j} (k_l^1+1) f_(t,r)(k^(j,l)[k_1+(0,2); k_l+(1,-1)]) ]
          - (k1^1+1)(k1^1+2) [ t^2 f_(t+(1,-1),r)(k^(j)[k_1+(2,0)])
                               - sum_{l=2}^{j} (k_l^2+1) f_(t,r)(k^(j,l)[k_1+(2,0); k_l+(-1,1)]) ] }
    """
    if not nonneg(t, r, *ks) or len(ks) != m + 1:
        return Fraction(0)
    k1, rest = ks[0], ks[1:]
    if add(psum(ks), (m + 1, m + 1)) != add(t, r):
        return Fraction(0)
    A = (k1[0] + 1) * (k1[1] + 1)
    B = (k1[1] + 1) * (k1[1] + 2)
    C = (k1[0] + 1) * (k1[0] + 2)
    q11, q02, q20 = add(k1, (1, 1)), add(k1, (0, 2)), add(k1, (2, 0))
    t_minus, t_plus = add(t, (-1, 1)), add(t, (1, -1))
    tot = Fraction(0)
    run = t[0] - t[1]                         # t^1 - t^2 - sum_{l<=j} (k_l^1 - k_l^2)
    for j in range(1, m + 2):                 # q sits after the first j - 1 of the other labels
        p = j - 1
        if p >= 1:
            kl = rest[p - 1]
            run -= kl[0] - kl[1]
        ins = lambda q, seq=rest: seq[:p] + (q,) + seq[p:]
        tot += A * run * f(m, t, r, ins(q11))
        if t[0]:
            tot += B * t[0] * f(m, t_minus, r, ins(q02))
        if t[1]:
            tot -= C * t[1] * f(m, t_plus, r, ins(q20))
        for l in range(p):                    # the labels k_2..k_j, i.e. rest[0..p-1]
            kl = rest[l]
            w = add(kl, (1, -1))
            if nonneg(w):
                seq = rest[:l] + (w,) + rest[l + 1:]
                tot -= B * (kl[0] + 1) * f(m, t, r, seq[:p] + (q02,) + seq[p:])
            w = add(kl, (-1, 1))
            if nonneg(w):
                seq = rest[:l] + (w,) + rest[l + 1:]
                tot += C * (kl[1] + 1) * f(m, t, r, seq[:p] + (q20,) + seq[p:])
    return -tot / (beta(k1) + 3)


@lru_cache(maxsize=None)
def beta_j_coefficient(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """beta(t) * j^(m)_{(t,r)}(k_1..k_{m+1}): the Jt^(m+1) term of E[t] J_b[r], reference
    eqs. (4.4)-(4.5), times the degree T = beta(t) of the E label.

    (E[t] exists only for T >= 1; returning T * j keeps everything polynomial.)  The labels obey
    sum k = t + r - (m+1)(1,1).  With e = (1,-1), for T >= 2:

        j = 1/(T(T-1)) [  t1 (t1-1) (k1^2+1) f_(t-(2,0),r)(k_1 - e, k_2..)
                        - t1 t2 (k1^1 - k1^2) f_(t-(1,1),r)(k_1, k_2..)
                        - t2 (t2-1) (k1^1+1) f_(t-(0,2),r)(k_1 + e, k_2..) ]

    For T = 1 only the tree term j^(0) = (t2 r1 - t1 r2)/T exists.
    """
    if not nonneg(t, r, *ks) or len(ks) != m + 1 or beta(t) == 0:
        return Fraction(0)
    if add(psum(ks), (m + 1, m + 1)) != add(t, r):
        return Fraction(0)
    T = beta(t)
    if m == 0:
        return Fraction(t[1] * r[0] - t[0] * r[1])
    if T < 2:
        return Fraction(0)
    k1, rest = ks[0], ks[1:]
    tot = Fraction(0)
    c = t[0] * (t[0] - 1) * (k1[1] + 1)
    if c:
        tot += c * f(m, sub(t, (2, 0)), r, (add(k1, (-1, 1)),) + rest)
    c = t[0] * t[1] * (k1[0] - k1[1])
    if c:
        tot -= c * f(m, sub(t, (1, 1)), r, ks)
    c = t[1] * (t[1] - 1) * (k1[0] + 1)
    if c:
        tot -= c * f(m, sub(t, (0, 2)), r, (add(k1, (1, -1)),) + rest)
    return tot / (T - 1)
