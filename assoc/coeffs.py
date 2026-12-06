"""Scalar parts of the OPE coefficients i, j, b in terms of f (paper section 3.2).

Units: a coefficient that multiplies hbar^m (or lambda-hat^2 hbar^(m-1) ...) is
returned as a rational multiple of u^m with u = 1/(16 pi^2); see fcoeff.py.
In particular 1/(96 pi^2) = u/6 and 1/(48 pi^2) = u/3.
"""

from fractions import Fraction
from functools import lru_cache

from .fcoeff import Pair, add, compositions, f, fc, nonneg, sub


def alpha(t: Pair, k: Pair) -> int:
    """Eq. (3.15): alpha(t,k) = t^2 (k^1+1) - t^1 (k^2+1)."""
    return t[1] * (k[0] + 1) - t[0] * (k[1] + 1)


def beta(t: Pair) -> int:
    return t[0] + t[1]


def psum(ks) -> Pair:
    return (sum(k[0] for k in ks), sum(k[1] for k in ks))


@lru_cache(maxsize=None)
def i_scalar(n: int, t: Pair, r: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """i^(n)_{(t,r)}(k_1..k_{n+1}); sum k = t + r - n - 1.  n = 0 is tree level."""
    if not nonneg(t, r, *ks) or len(ks) != n + 1:
        return Fraction(0)
    k1, rest = ks[0], ks[1:]
    k1p = add(k1, (1, 1))
    tot = Fraction(0)
    mom = t
    for p in range(n + 1):
        # k_1 + 1 sits in slot p of f; momentum t - sum_{i<=p}(k_i + 1) flows in
        args = rest[:p] + (k1p,) + rest[p:]
        tot += alpha(mom, k1) * f(n, t, r, args)
        if p < n:
            mom = sub(mom, add(rest[p], (1, 1)))
    return tot


# EDGE_CONTINUATION = True (default): for E[t] with t^1 = 0 or t^2 = 0 the label
# t - 1 in eq. (B.12) is continued (fcoeff.fc) instead of giving zero.  This is what
# the E J J associativity requires; False reproduces "f = 0 for negative labels".
EDGE_CONTINUATION = True


def bj_scalar(n: int, t: Pair, r: Pair, ks: tuple[Pair, ...], edge=None) -> Fraction:
    """beta(t) * j^(n)_{(t,r)}(k_1..k_{n+1}) = -alpha(t,k_1) f^(n)_{(t-1,r)}(k).

    (E[t] only exists for beta(t) >= 1; multiplying by beta avoids 0/0.)
    Tree level, eq. (2.14): j^(0) = (t^1 r^2 - t^2 r^1)/beta(t).
    """
    if not nonneg(t, r, *ks) or len(ks) != n + 1 or beta(t) == 0:
        return Fraction(0)
    t1 = sub(t, (1, 1))
    if n == 0:
        return Fraction(alpha(t, ks[0])) if ks[0] == sub(add(t, r), (1, 1)) else Fraction(0)
    if EDGE_CONTINUATION if edge is None else edge:
        return -alpha(t, ks[0]) * fc(n, t1, r, tuple(ks))
    return -alpha(t, ks[0]) * f(n, t1, r, tuple(ks))


def b_scalar(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...], paper_j_sign: bool = False,
             alternate_submax: bool = True) -> Fraction:
    """Public entry point; see ``_b_scalar``.  The edge-label convention is passed on
    explicitly so that it is part of the cache key (it used to be read from the global
    inside a cached function, which returned stale values after toggling the switch)."""
    return _b_scalar(m, t, r, ks, paper_j_sign, alternate_submax, EDGE_CONTINUATION)


@lru_cache(maxsize=None)
def _b_scalar(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...], paper_j_sign: bool,
              alternate_submax: bool, edge: bool) -> Fraction:
    """b^(m)_{(t,r)}(k_1..k_m): the closed form of section 3.2 / appendix B.6.3, with
    two corrections that are the defaults (baseline chosen by the user, 2026-11-29):

    * ``paper_j_sign=False``: the four j-terms carry the opposite sign to the printed
      formula, i.e. they follow eq. (B.44) rather than (B.40)-(B.42).
    * ``alternate_submax=True``: the sub-maximal f^(n) f^(m-n) terms carry (-1)^(m-n+1)
      (no change at m = 2; confirmed at m = 3 in research/checks/three_loop_b.py; an
      extrapolation for m >= 4).

    ``b_scalar(..., paper_j_sign=True, alternate_submax=False)`` is the formula as printed.
    """
    if not nonneg(t, r, *ks) or len(ks) != m:
        return Fraction(0)
    rev = ks[::-1]                      # (k_m, ..., k_1)
    sg = (-1) ** m
    tot = Fraction(0)
    # i terms
    tot += Fraction(1, 6) * (i_scalar(m - 1, t, r, rev) + i_scalar(m - 1, t, r, (ks[0],) + rev[:-1]))
    # j terms
    js = 1 if paper_j_sign else -1
    tot += js * Fraction(1, 6) * (bj_scalar(m - 1, t, r, rev, edge) - sg * bj_scalar(m - 1, r, t, rev, edge))
    tot -= js * Fraction(1, 6) * (bj_scalar(m - 1, t, r, ks, edge) - sg * bj_scalar(m - 1, r, t, ks, edge))
    # maximal f^(m) terms: split one entry of (k_m..k_1) into (l1, l2)
    for w in range(m):
        for l1, l2 in compositions(rev[w], 2):
            tot += f(m, t, r, rev[:w] + (l1, l2) + rev[w + 1:])
    # sub-maximal f^(n) f^(m-n) terms: collapse a window of (k_m..k_1)
    for n in range(1, m):
        q = m - n
        for w in range(n):
            window = rev[w: w + q + 1]
            for l1, l2 in compositions(add(psum(window), (q, q)), 2):
                g = f(q, l2, l1, window)
                if g == 0:
                    continue
                args = rev[:w] + (l1, l2) + rev[w + q + 1:]
                sub_sign = (-1) ** (q + 1) if alternate_submax else 1
                tot += sub_sign * Fraction(1, 2) * (f(n, t, r, args) + sg * f(n, r, t, args)) * g
    return tot


b_scalar.cache_clear = _b_scalar.cache_clear
b_scalar.cache_info = _b_scalar.cache_info


@lru_cache(maxsize=None)
def i_covariant(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """The fibre-SL(2)-covariant replacement for the coefficient i (all m), transcribed from
    ``i_replacement_paper_notation.tex`` (added to the project 2026-11-30); it supersedes the
    printed (B.13)-(B.15) = ``i_scalar``.  ks = (k_1, ..., k_{m+1}) with k_1 the label of F,
    sum k = t + r - (m+1)(1,1).  Units u^m like f.  m = 0 is the tree term of (2.12).

    With k^(j)[q] = (k_2..k_j, q, k_{j+1}..k_{m+1}) and k^(j,l)[q; w] the same list with k_l -> w:

      i = -1/(beta(k_1)+3) sum_{j=1}^{m+1} {
            (k1^1+1)(k1^2+1) [t^1 - t^2 - sum_{l=2}^{j} (k_l^1 - k_l^2)] f_(t,r)(k^(j)[k_1+(1,1)])
          + (k1^2+1)(k1^2+2) [ t^1 f_(t+(-1,1),r)(k^(j)[k_1+(0,2)])
                               - sum_{l=2}^{j} (k_l^1+1) f_(t,r)(k^(j,l)[k_1+(0,2); k_l+(1,-1)]) ]
          - (k1^1+1)(k1^1+2) [ t^2 f_(t+(1,-1),r)(k^(j)[k_1+(2,0)])
                               - sum_{l=2}^{j} (k_l^2+1) f_(t,r)(k^(j,l)[k_1+(2,0); k_l+(-1,1)]) ] }

    f with a negative physical input or output label is zero (``f`` already does this).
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
    tm, tp = add(t, (-1, 1)), add(t, (1, -1))
    tot = Fraction(0)
    run = t[0] - t[1]
    for j in range(1, m + 2):                 # q sits after the first j-1 spectators
        p = j - 1
        if p >= 1:
            kl = rest[p - 1]
            run -= kl[0] - kl[1]
        ins = lambda q, seq=rest: seq[:p] + (q,) + seq[p:]
        tot += A * run * f(m, t, r, ins(q11))
        if t[0]:
            tot += B * t[0] * f(m, tm, r, ins(q02))
        if t[1]:
            tot -= C * t[1] * f(m, tp, r, ins(q20))
        for l in range(p):                    # spectators k_2..k_j, i.e. rest[0..p-1]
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
def bj_covariant(m: int, t: Pair, r: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """beta(t) * j^(m)_{(t,r)}(k_1..k_{m+1}) for the canonical, fibre-SL(2)-covariant j of
    the formula reference, eqs. (4.4)-(4.5) (docs/coefficients/); it supersedes the
    printed (B.12) = ``bj_scalar``.  With T = beta(t), e = (1,-1), and only PHYSICAL f
    (no continuation to negative labels):

        j = 1/(T(T-1)) [  t1 (t1-1) (k1^2+1) f_(t-(2,0),r)(k_1 - e, k_2..)
                        - t1 t2 (k1^1 - k1^2) f_(t-(1,1),r)(k_1, k_2..)
                        - t2 (t2-1) (k1^1+1) f_(t-(0,2),r)(k_1 + e, k_2..) ]        (T >= 2)

    For T = 1 only the tree term (t2 r1 - t1 r2)/T exists.  Same colour tensor and units as
    ``bj_scalar``; sum k = t + r - (m+1)(1,1).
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


@lru_cache(maxsize=None)
def c_chain(m: int, p: int, t: Pair, r: Pair, ks: tuple[Pair, ...]) -> Fraction:
    """Chain coefficient c_p^(m)_{(t,r)}(k_1..k_m) of the J J simple pole, p = 1..m, in the paper's
    normalisation  c[k] = (2h - T(R)) sum_p c_p(k) K^{d_2..d_p d_1 d_{p+1}..d_m}_{ab}  on
    :dJt_{d_1}[k_1] prod Jt_{d_j}[k_j]:, units u^m.  Available for m = 1, 2.

    m = 1 (paper):  c_1 = (t2 r1 - t1 r2)/12.

    Superseded by the all-order formula, reference eq. (5.14) (assoc.kpq.c_K), which it equals.

    m = 2: a closed form FOUND BY FITTING the engine's exact solution (covariant scheme) and
    confirmed on label totals not used in the fit (research/checks/fit_c_two_loop.py; 1084 points):

      6 c_1 = sum_{l1+l2=k1} [ f2_(r,t)(k2,l1,l2) + f2_(r,t)(l1,k2,l2) ] + 2 sum_{l1+l2=k2} f2_(t,r)(k1,l1,l2)
              + S
      6 c_2 = sum_{l1+l2=k1} f2_(t,r)(k2,l1,l2) + sum_{l1+l2=k2} f2_(r,t)(l1,k1,l2) - S
      S     = sum_{l1+l2=k1+k2+(1,1)} f1_(r,t)(l1,l2) f1_(l1,l2)(k1,k2)

    It is not derived, and the representation is not unique (the terms obey linear identities).
    c vanishes when a label is (0,0) (J[0] J[K] is tree-level).
    """
    if not nonneg(t, r, *ks) or len(ks) != m or t == (0, 0) or r == (0, 0):
        return Fraction(0)
    if add(psum(ks), (m, m)) != add(t, r):
        return Fraction(0)
    if m == 1:
        return Fraction(t[1] * r[0] - t[0] * r[1], 12)
    if m != 2:
        raise NotImplementedError("c_p is known in closed form only for m = 1, 2")
    k1, k2 = ks
    S = Fraction(0)
    for l1, l2 in compositions(add(add(k1, k2), (1, 1)), 2):
        x = f(1, r, t, (l1, l2))
        if x:
            S += x * f(1, l1, l2, (k1, k2))
    tot = Fraction(0)
    if p == 1:
        for l1, l2 in compositions(k1, 2):
            tot += f(2, r, t, (k2, l1, l2)) + f(2, r, t, (l1, k2, l2))
        for l1, l2 in compositions(k2, 2):
            tot += 2 * f(2, t, r, (k1, l1, l2))
        tot += S
    elif p == 2:
        for l1, l2 in compositions(k1, 2):
            tot += f(2, t, r, (k2, l1, l2))
        for l1, l2 in compositions(k2, 2):
            tot += f(2, r, t, (l1, k1, l2))
        tot -= S
    else:
        raise ValueError("p must be 1 or 2 at two loops")
    return tot / 6
