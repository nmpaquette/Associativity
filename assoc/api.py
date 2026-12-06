"""Public interface: the scalar OPE coefficients of arXiv:2412.17168 (Fernandez & Paquette).

Everything returned here is an exact ``fractions.Fraction`` in units of u^m, u = 1/(16 pi^2):

    coefficient_in_the_paper = value * (16 pi^2)^(-m)

Labels are pairs t = (t1, t2) of non-negative integers; ``ks`` is a tuple of such pairs.
The colour tensor and the operator each scalar multiplies are listed below (paper section 2.5,
3.2).  K^{d_1..d_n}_{ab} is the chain of eq. (3.14); J^{d_1..d_n}_b = K^{d_1 e} K^{d_2..d_n}_{e b}.

OPE              scalar          colour tensor                 operator                         prefactor
---------------  --------------  ----------------------------  -------------------------------  ---------------------
Jt_a[t] J_b[r]   f(m,t,r,ks)     K^{d_1..d_{m+1}}_{ab}         :prod_j Jt_{d_j}[k_j]: / z       hbar^m
J_a[t] J_b[r]    a(m,t,r,ks)[p]  K^{d_2..d_p d_1 d_{p+1}..}    :J_{d_1}[k_1] prod Jt: / z       hbar^m
J_a[t] J_b[r]    c(m,t,r,ks)[p]  (2h-T(R)) K^{d_2..d_p d_1..}   :dJt_{d_1}[k_1] prod Jt: / z     hbar^m   (m <= 2)
J_a[t] J_b[r]    i(m,t,r,ks)     K^{d_2..d_{m+1}}_{ab}         :F[k_1] prod Jt: / z             lam-hat hbar^(m+1/2)
J_a[t] J_b[r]    g(m,t,r,ks)     K^{d_2..d_{m+1}}_{ab}         :E[k_1] prod Jt: / z^2           lam-hat hbar^(m+1/2)
J_a[t] J_b[r]    h1(m,t,r,ks)    K^{d_2..d_{m+1}}_{ab}         :dE[k_1] prod Jt: / z            lam-hat hbar^(m+1/2)
J_a[t] J_b[r]    h2(m,t,r,ks)[q] K^{..}_{ab}, d_2 moved to     :E[k_1] dJt_{d_2}[k_2] prod Jt:  lam-hat hbar^(m+1/2)
                                 position q+1 of the chain       / z
E[t] J_b[r]      j(m,t,r,ks)     J^{d_1..d_{m+1}}_b            :prod Jt: / z                    lam-hat hbar^(m+1/2)
F[t] J_b[r]      k(m,t,r,ks)     J^{d_1..d_{m+1}}_b            :prod Jt: / z^2                  lam-hat hbar^(m+1/2)
F[t] J_b[r]      l(m,t,r,ks)     J^{d_1..d_{m+1}}_b            :dJt_{d_1}[k_1] prod Jt: / z     lam-hat hbar^(m+1/2)

J_a[t] J_b[r]    kpq(m,t,r,ks)   nu K, lam^2 P_p, lam^2 Q_p    :prod Jt: / z^2, :dJt prod Jt: / z  hbar^m   (all m >= 1;
                                 (see assoc/kpq.py)                                                the complete b, c, d, e)

m = 0 is tree level, eqs. (2.12)-(2.15), in every case.  Support: sum(ks) = t + r - m for
f, a, g, h, k, l;  t + r - (m+1) for i and j.

The formulas themselves are written out in the paper's notation in the formula reference,
docs/coefficients/closed_form_coefficients_reference.pdf ("ref." below; its coefficients contain
u^m, and its product scalars multiply lam-hat^2: ref. b_{1,p}, b_{2,p}, c_{1,p;s}, c_{2,p;s} in
units u^(m-1) are -3 times the P, Q scalars of kpq).

STATUS says how far each formula has been checked; read it before relying on a coefficient.
"""

from fractions import Fraction
from math import pi

from .coeffs import alpha, b_scalar, beta, bj_covariant, bj_scalar, c_chain, i_covariant, i_scalar
from .fcoeff import Pair, compositions, f as _f, nonneg
from .paper import Paper

__all__ = ["f", "a", "i", "g", "h1", "h2", "j", "k", "l", "b", "c", "b_lambda_minimal2", "kpq", "poles", "support", "nonzero", "to_float", "STATUS"]

STATUS = {
    "f": "ref. (2.5), (2.10).  Validated: eq. (3.16) on 24,786 instances; Jt J J associativity to two loops (general engine)",
    "a": "ref. (3.2).  Validated: J J J and Jt J J associativity to two loops (general engine)",
    "i": "corrected: the fibre-SL(2)-covariant expression, ref. (4.2), checked for "
         "covariance and F-sector associativity at m = 1, 2, 3.  The printed (B.13)-(B.15) is i(..., printed=True) "
         "and breaks the covariance",
    "g": "validated at one loop (associativity, covariance); higher m as printed, unchecked",
    "h1": "validated at one loop (associativity, covariance); higher m as printed, unchecked",
    "h2": "validated at one loop (associativity, covariance); higher m as printed, unchecked",
    "k": "validated at m = 0, 1 (F J J associativity, covariance)",
    "l": "validated at m = 0, 1 (F J J associativity, covariance)",
    "j": "corrected: the canonical fibre-SL(2)-covariant expression, ref. (4.4)-(4.5), "
         "which uses only physical f (no negative-label continuation).  Checked at one loop for covariance, "
         "E J J associativity and against an independent kernel; it equals the j that associativity plus "
         "covariance select.  The printed (B.12) is j(..., printed=True): same operator for E labels of "
         "degree <= 3, non-covariant from degree 4",
    "b": "full double pole b_lambda = b + lam-hat^2 d at any loop order, any algebra and matter: api.poles "
         "(assoc.determine), a direct recursion from associativity; it equals the engine's solution of the "
         "complete J J J + covariance system at 2, 3, 4 loops in su(2), with matter in sl(2) and in sl(3), and "
         "the analytic transfer formula of 'research/analytic work/'.  The analytic form is api.kpq (ref. section 5); "
         "for what is proved and what is checked see STATUS['kpq'].  api.b is only the chain scalar of section 3.2 "
         "(right at one loop); api.b_lambda_minimal2 is the universal minimal two-loop tensor",
    "c": "full simple pole c_lambda = c + lam-hat^2 e at any loop order: api.poles, same status as b.  "
         "The analytic form at every loop order is api.kpq (ref. (5.14)-(5.23)).  api.c is an older closed "
         "form of the chain part for m = 1, 2 (m = 2 found by fitting); it equals the K scalars of api.kpq "
         "and is kept for comparison; data/c_table.json tabulates m = 2, 3",
    "kpq": "all-order scalars of the complete J J poles on named tensors: nu x single chain K, lambda^2 x the "
           "chain products P_p, Q_p (assoc/kpq.py; the formulas of ref. section 5: (5.2), (5.4), (5.8), (5.10), "
           "(5.13), (5.14)-(5.23)).  Finite sums of f (and the corrected j) with rational weights, no Lie algebra.  Equal to the "
           "direct recursion (api.poles) on every operator coefficient in 101 of 101 cases: sl(2) with N_f = 0, 2, "
           "3, 8 at 2 and 3 loops and N_f = 0, 3 at 4 loops, non-minimal labels and resonant P included; sl(3) "
           "with N_f = 0, 3 at 2 loops, at 3 loops and at the minimal 4-loop level; Sp(2) + 12 fundamentals, "
           "SU(4) + 4 flavours and SO(8) at 2 loops (sampled colours).  Ref. section 7 states a conditional "
           "theorem (given the known-sector identities of f, matter and the corrected i, j, the collected "
           "b_lambda, c_lambda satisfy associativity for every third-current label); its derivation is not in "
           "this repository.  Independent engine check (research/checks/sufficiency.py): with these values the complete J J J Jacobi identity "
           "holds, every component and every order, in sl(2) with N_f = 0 through 5 loops, sl(2) with "
           "N_f = 3, 8 and sl(3) with N_f = 0, 3 through 4 loops, Sp(2) + 12, SU(4) + 4 and SO(8) through "
           "3 loops (sl(3) and the last three with sampled colours; label totals in HANDOFF 5f).  The chain (K) scalars use closed "
           "factorial weights and are cheap (eight loops at the minimal level in seconds); the P and Q scalars "
           "use the closed weights omega, rho of ref. (5.6), (5.7) in integer tables built once per loop order "
           "(0.4 s at 5 loops, ~9 s at 6) and then take tenths of a second per label set at 5 loops, "
           "0.6-1.5 s at 6",
}


def _ins(seq, p, x):
    return seq[:p] + (x,) + seq[p:]


def f(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """f^(m)_{(t,r)}(k_1..k_{m+1}): first subscript = label of Jt, second = label of J."""
    return _f(m, tuple(t), tuple(r), tuple(map(tuple, ks)))


def a(m: int, t: Pair, r: Pair, ks) -> list:
    """a^(m)_{(t,r)}[k_1..k_{m+1}] as the list of its m+1 scalar parts: entry p (0-based) multiplies
    the chain in which d_1 (the index of J) sits in position p+1, and equals f with k_1 in slot p+1."""
    ks = tuple(map(tuple, ks))
    return [f(m, t, r, _ins(ks[1:], p, ks[0])) for p in range(m + 1)]


def i(m: int, t: Pair, r: Pair, ks, printed: bool = False) -> Fraction:
    """i^(m)_{(t,r)}(k_1..k_{m+1}); k_1 is the label of F.  Corrected (covariant) by default."""
    fn = i_scalar if printed else i_covariant
    return fn(m, tuple(t), tuple(r), tuple(map(tuple, ks)))


def g(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """g^(m): -beta(k_1) sum_p f(k_2.., k_1 in slot p, ..); k_1 is the label of E."""
    ks = tuple(map(tuple, ks))
    k1, rest = ks[0], ks[1:]
    return -beta(k1) * sum(f(m, t, r, _ins(rest, p, k1)) for p in range(m + 1))


def h1(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """h_1^(m): sum_p [beta(sum_{i=2}^{p+1}(k_i + 1)) - beta(t)] f(k_2.., k_1 in slot p, ..)."""
    ks = tuple(map(tuple, ks))
    k1, rest = ks[0], ks[1:]
    tot, part = Fraction(0), 0
    for p in range(m + 1):
        tot += (part - beta(t)) * f(m, t, r, _ins(rest, p, k1))
        if p < m:
            part += beta(rest[p]) + 2
    return tot


def h2(m: int, t: Pair, r: Pair, ks) -> list:
    """h_2^(m) as the list of its m scalar parts: entry q multiplies K^{..}_{ab} with d_2 (the
    index of the derived Jt) moved to position q+1 among d_2..d_{m+1}; it equals
    -beta(k_1) sum_{p > q} f(that ordering of k_2.., with k_1 inserted in slot p)."""
    ks = tuple(map(tuple, ks))
    k1, rest = ks[0], ks[1:]
    out = []
    for q in range(m):
        seq = rest[1:q + 1] + (rest[0],) + rest[q + 1:]
        out.append(sum(-beta(k1) * f(m, t, r, _ins(seq, p, k1)) for p in range(q + 1, m + 1)))
    return out


def j(m: int, t: Pair, r: Pair, ks, printed: bool = False) -> Fraction:
    """j^(m)_{(t,r)}(k_1..k_{m+1}); t = label of E (beta(t) >= 1).  Canonical (covariant) by
    default; printed=True gives eq. (B.12) with the edge-label continuation."""
    t = tuple(t)
    if beta(t) == 0:
        raise ValueError("E[0,0] does not exist")
    fn = bj_scalar if printed else bj_covariant
    return fn(m, t, tuple(r), tuple(map(tuple, ks))) / beta(t)


def k(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """k^(m)_{(t,r)} = -(beta(k_1) + 2)/(beta(t) + 2) f^(m)_{(t,r)}(ks)   (t = label of F)."""
    ks = tuple(map(tuple, ks))
    return -Fraction(beta(ks[0]) + 2, beta(t) + 2) * f(m, t, r, ks)


def l(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """l^(m)_{(t,r)} = -f^(m)_{(t,r)}(ks)   (t = label of F)."""
    return -f(m, t, r, ks)


def b(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """b^(m)_{(t,r)}(k_1..k_m), multiplying (2h - T(R)) K^{d_1..d_m}_{ab}.  See STATUS['b']."""
    return b_scalar(m, tuple(t), tuple(r), tuple(map(tuple, ks)))


def b_lambda_minimal2(t: Pair, r: Pair, nu, lam_sq) -> dict:
    """The full two-loop double pole at the minimal level t + r = (2,2), outputs Jt[0] Jt[0], for a
    simple gauge factor:  b_lambda^(2)_{(t,r)}[0,0]^{de}_{ab} =

        x_chain (K^{de}_{ab} + K^{ed}_{ab}) + x_delta (delta_a^d delta_b^e + delta_a^e delta_b^d)
        + x_metric K_ab K^{de}

    in units u^2 (array symmetric in the two outputs), with nu = 2h - T(R) and lam_sq = lambda_{g,R}^2.
    Returns {'chain': x_chain, 'delta': x_delta, 'metric': x_metric}.  From
    'full_b_double_pole_paper_notation.tex' (eq. full-b-front-minimal); confirmed by the engine for
    sl(2) with N_f = 0, 1, 2, 3, 8 and for sl(3) (research/checks/universal_b2.py)."""
    t, r = tuple(t), tuple(r)
    if (t[0] + r[0], t[1] + r[1]) != (2, 2) or t[0] + t[1] != 2:
        return {'chain': Fraction(0), 'delta': Fraction(0), 'metric': Fraction(0)}
    fac = {(1, 1): Fraction(1), (2, 0): Fraction(-2), (0, 2): Fraction(-2)}[t]
    return {'chain': fac * Fraction(nu) / 24, 'delta': -fac * Fraction(lam_sq) / 12, 'metric': -fac * Fraction(lam_sq) / 36}


def c(m: int, t: Pair, r: Pair, ks) -> list:
    """The chain coefficients [c_1, ..., c_m] of the J J simple pole at (m, t, r, k_1..k_m):
    c[k] = (2h - T(R)) sum_p c_p K^{d_2..d_p d_1 d_{p+1}..d_m}_{ab} on :dJt_{d_1}[k_1] prod Jt:.
    Older closed form for m = 1, 2 only (m = 2 found by fitting; equal to the all-order K scalars
    of kpq, which is the formula to use; see STATUS['c'])."""
    ks = tuple(map(tuple, ks))
    return [c_chain(m, p, tuple(t), tuple(r), ks) for p in range(1, m + 1)]


_DET = {}


def kpq(m: int, t: Pair, r: Pair, ks, lower_first: int = 0) -> dict:
    """Every scalar of the complete J J poles at (m, t, r, k_1..k_m) on the named tensors K, P_p, Q_p:

        {'B': {'K': b_K, 'P': {p: p_p}, 'Q': {p: q_p}},                     double pole
         'C': {'K': {i: ..}, 'P': {p: {i: ..}}, 'Q': {p: {i: ..}}}}         simple pole, k_1 = label of dJt

    The K entries multiply nu = C_A - T(R), the P and Q entries lambda_{g,R}^2; tensors, index
    conventions and status are in assoc/kpq.py and STATUS['kpq'].  Valid for any simple gauge algebra
    and matter content satisfying eq. (2.10); assoc.theory.Theory assembles the operators."""
    from .kpq import coefficients
    return coefficients(m, t, r, ks, lower_first)


def poles(algebra, m: int, t: Pair, r: Pair, a: int, e: int, nf: int = 0, lam_sq=None) -> dict:
    """The complete Jt-only poles of J_a[t](z) J_e[r](0) at loop order m >= 1 (units u^m):

        {1: simple pole, 2: double pole},  each  {monomial: Fraction},
        monomial = tuple of (colour index d, label k, number of z-derivatives) for each Jt_d[k].

    algebra: 'su2' (f = epsilon), 'sl2', 'sl3', ... or an assoc.algebra.LieAlgebra; a, e index its
    basis.  nf > 0 adds N_f flavours of (fundamental + anti-fundamental) matter (sl(N) only); lam_sq
    = lambda_{g,R}^2 is then required unless the algebra is sl(2) (8 - N_f) or sl(3) (9 - N_f).
    These are the full colour tensors (b + lam-hat^2 d, c + lam-hat^2 e); see STATUS['b']."""
    from .algebra import LieAlgebra, sl, su2_eps
    from .determine import Determiner
    key = (algebra if isinstance(algebra, str) else id(algebra), nf, lam_sq)
    if key not in _DET:
        if isinstance(algebra, LieAlgebra):
            g = algebra
        elif algebra == 'su2':
            g = su2_eps()
        elif algebra.startswith('sl'):
            g = sl(int(algebra[2:]))
        else:
            raise ValueError("algebra must be 'su2', 'slN' or a LieAlgebra")
        if nf:
            from .matter import PaperMatter
            if lam_sq is None:
                N = len(g.gens[0])
                if N > 3:
                    raise ValueError("pass lam_sq for this matter content")
                lam_sq = {2: 8, 3: 9}[N] - nf
            lam2 = -Fraction(lam_sq) / 3
            make = lambda gg, n, **kw: PaperMatter(gg, n, nf, lam2=lam2, **kw)
        elif lam_sq is not None:
            lam2 = -Fraction(lam_sq) / 3
            make = lambda gg, n, **kw: Paper(gg, n, lam2=lam2, **kw)
        else:
            make = None
        _DET[key] = Determiner(g, make=make)
    res = _DET[key].poles(m, tuple(t), tuple(r), a, e)
    return {pole: {tuple((l[0][1], l[0][2], l[1]) for l in mono): v for (mono, _), v in el.items()}
            for pole, el in res.items()}


_NARGS = {"f": 1, "a": 1, "g": 1, "h1": 1, "h2": 1, "k": 1, "l": 1, "i": 1, "j": 1, "b": 0, "c": 0}
_SHIFT = {"f": 0, "a": 0, "g": 0, "h1": 0, "h2": 0, "k": 0, "l": 0, "i": 1, "j": 1, "b": 0, "c": 0}


def support(name: str, m: int, t: Pair, r: Pair):
    """All argument tuples ks allowed by the label constraints for coefficient ``name``."""
    n = m + _NARGS[name]
    s = m + _SHIFT[name]
    total = (t[0] + r[0] - s, t[1] + r[1] - s)
    if n == 0 or not nonneg(total):
        return []
    out = list(compositions(total, n))
    if name in ("g", "h1", "h2"):
        out = [ks for ks in out if beta(ks[0]) >= 1]          # E[0,0] does not exist
    return out


def nonzero(name: str, m: int, t: Pair, r: Pair) -> dict:
    """{ks: value} for every non-vanishing entry of coefficient ``name`` at (m, t, r)."""
    fn = globals()[name]
    out = {}
    for ks in support(name, m, tuple(t), tuple(r)):
        v = fn(m, tuple(t), tuple(r), ks)
        if (any(v) if isinstance(v, list) else v != 0):
            out[ks] = v
    return out


def to_float(value, m: int):
    """Numerical value in the paper's normalisation: value * (16 pi^2)^(-m)."""
    scale = (16 * pi ** 2) ** (-m)
    if isinstance(value, list):
        return [float(v) * scale for v in value]
    return float(value) * scale
