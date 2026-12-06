"""Public interface: the OPE coefficients of arXiv:2412.17168 (Fernandez & Paquette).

Everything returned here is an exact ``fractions.Fraction`` in units of u^m, u = 1/(16 pi^2):

    coefficient in the paper's normalisation = value * u^m

Labels are pairs t = (t1, t2) of non-negative integers; ``ks`` is a tuple of such pairs, one per
output field.  The formulas are written out in the paper's notation in the formula reference,
docs/coefficients/closed_form_coefficients_reference.pdf ("ref." below).

What each scalar multiplies.  K^{d_1..d_n}_{ab} is the chain of structure constants of the paper
(ref. section 1) and J^{d_1..d_n}_b = K^{d_1 e} K^{d_2..d_n}_{e b}.

OPE              scalar          colour tensor                 operator                         prefactor
---------------  --------------  ----------------------------  -------------------------------  ---------------------
Jt_a[t] J_b[r]   f(m,t,r,ks)     K^{d_1..d_{m+1}}_{ab}         :prod_j Jt_{d_j}[k_j]: / z       hbar^m
J_a[t] J_b[r]    a(m,t,r,ks)[p]  K^{d_2..d_p d_1 d_{p+1}..}    :J_{d_1}[k_1] prod Jt: / z       hbar^m
J_a[t] J_b[r]    i(m,t,r,ks)     K^{d_2..d_{m+1}}_{ab}         :F[k_1] prod Jt: / z             lam-hat hbar^(m+1/2)
J_a[t] J_b[r]    g(m,t,r,ks)     K^{d_2..d_{m+1}}_{ab}         :E[k_1] prod Jt: / z^2           lam-hat hbar^(m+1/2)
J_a[t] J_b[r]    h1(m,t,r,ks)    K^{d_2..d_{m+1}}_{ab}         :dE[k_1] prod Jt: / z            lam-hat hbar^(m+1/2)
J_a[t] J_b[r]    h2(m,t,r,ks)[q] K^{..}_{ab}, d_2 moved to     :E[k_1] dJt_{d_2}[k_2] prod Jt:  lam-hat hbar^(m+1/2)
                                 position q+1 of the chain       / z
E[t] J_b[r]      j(m,t,r,ks)     J^{d_1..d_{m+1}}_b            :prod Jt: / z                    lam-hat hbar^(m+1/2)
F[t] J_b[r]      k(m,t,r,ks)     J^{d_1..d_{m+1}}_b            :prod Jt: / z^2                  lam-hat hbar^(m+1/2)
F[t] J_b[r]      l(m,t,r,ks)     J^{d_1..d_{m+1}}_b            :dJt_{d_1}[k_1] prod Jt: / z     lam-hat hbar^(m+1/2)

J_a[t] J_b[r]    kpq(m,t,r,ks)   nu K, lam^2 P_p, lam^2 Q_p    :prod Jt: / z^2  (double pole b)  hbar^m   (m >= 1)
                                 (defined in assoc/kpq.py)     :dJt prod Jt: / z (simple pole c)

``kpq`` gives the complete double and simple poles of J J (the paper's b + lam-hat^2 d and
c + lam-hat^2 e) as scalars on three families of tensors; ``poles`` gives the same poles for a
chosen gauge algebra, component by component, by a different route.

m = 0 is tree level in every case.  The output labels sum to t + r - m(1,1) for f, a, g, h, k, l
and kpq, and to t + r - (m+1)(1,1) for i and j.

Two conventions differ from the reference: its coefficients contain the factor u^m, and its
product scalars multiply lam-hat^2 = -lambda^2 u/3 rather than lambda^2.  So a product scalar X
of the reference (b_{1,p}, b_{2,p}, c_{1,p;s}, c_{2,p;s}, in units u^(m-1)) is -3 times the P or Q
scalar returned by ``kpq``.

STATUS says, for each coefficient, where its formula is and how it has been checked.
"""

from fractions import Fraction
from math import pi

from .coeffs import beta, beta_j_coefficient, i_coefficient
from .fcoeff import Pair, compositions, f as _f, nonneg
from .paper import Paper

__all__ = ["f", "a", "i", "g", "h1", "h2", "j", "k", "l", "kpq", "poles", "support", "nonzero", "to_float", "STATUS"]

_ENGINE = ("the general engine (assoc/ope.py), which evaluates the Jacobi identities of the full algebra "
           "term by term")

STATUS = {
    "f": "ref. (2.5), (2.10).  Both lowering orders of the recursion agree; Jt J J associativity holds "
         "through two loops in " + _ENGINE,
    "a": "ref. (3.2).  J J J and Jt J J associativity through two loops (engine)",
    "i": "ref. (4.2).  Compatible with the fibre SL(2).  It enters every J J J identity checked for kpq "
         "(through five loops in sl(2), see 'kpq'), including all terms that contain F",
    "g": "ref. (3.3).  Associativity and fibre-SL(2) covariance at one loop (engine); at higher loops it "
         "enters the J J J identities checked for kpq",
    "h1": "ref. (3.4).  Same status as g",
    "h2": "ref. (3.5).  Same status as g",
    "j": "ref. (4.4)-(4.5).  Compatible with the fibre SL(2); built from f at physical labels only.  "
         "E J J associativity and covariance at one loop (engine); at higher loops it enters the J J J "
         "identities checked for kpq",
    "k": "ref. (3.6).  F J J associativity and covariance at tree level and one loop (engine)",
    "l": "ref. (3.7).  Same status as k",
    "kpq": "ref. section 5: the complete double pole b and simple pole c of J J at any loop order, for any "
           "simple gauge algebra and anomaly-free matter content, as scalars multiplying nu = C_A - T(R) on "
           "the chain K and lambda^2 on the chain products P_p, Q_p.  Finite sums of f with rational weights; "
           "no Lie algebra enters.  The reference (section 7) states a conditional theorem: given the "
           "identities of f, of the matter coefficients and of i, j, these poles satisfy associativity for "
           "every label of the third current; its derivation is not in this repository.  Checked here in "
           "three ways.  (1) research/checks/reference_formulas.py and reference_products.py transcribe the "
           "reference's formulas independently and agree with this code through four loops.  (2) The values "
           "equal the direct recursion 'poles' on every operator coefficient compared (tests/test_kpq.py; "
           "sl(2) with and without matter at five loops, research/checks/consistency_scan.py).  (3) With these values the "
           "complete J J J Jacobi identity holds in the engine, every component and every order: sl(2) "
           "through 5 loops, sl(2) with N_f = 3, 8 and sl(3) with N_f = 0, 3 through 4 loops, Sp(2) + 12, "
           "SU(4) + 4 and SO(8) through 3 loops (sampled colours outside sl(2); label totals in "
           "docs/status.md).  Cost: the chain scalars are cheap at any practical loop order; the product "
           "scalars build integer weight tables once per loop order (0.4 s at 5 loops, about 9 s at 6) and "
           "then take tenths of a second per label set at 5 loops, about a second at 6",
    "poles": "the same complete poles for a chosen gauge algebra, component by component, from a direct "
             "recursion: the Jacobi identity of J[t], J[v], J[eps] with eps a unit label, evaluated by the "
             "engine (assoc/determine.py).  Independent of the kpq formulas and equal to them wherever "
             "compared; it uses a subset of the Jacobi identities, so on its own it is a necessary condition",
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


def i(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """i^(m)_{(t,r)}(k_1..k_{m+1}); k_1 is the label of F.  Reference eq. (4.2)."""
    return i_coefficient(m, tuple(t), tuple(r), tuple(map(tuple, ks)))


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


def j(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """j^(m)_{(t,r)}(k_1..k_{m+1}); t is the label of E (beta(t) >= 1).  Reference eqs. (4.4)-(4.5)."""
    t = tuple(t)
    if beta(t) == 0:
        raise ValueError("E[0,0] does not exist")
    return beta_j_coefficient(m, t, tuple(r), tuple(map(tuple, ks))) / beta(t)


def k(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """k^(m)_{(t,r)} = -(beta(k_1) + 2)/(beta(t) + 2) f^(m)_{(t,r)}(ks)   (t = label of F)."""
    ks = tuple(map(tuple, ks))
    return -Fraction(beta(ks[0]) + 2, beta(t) + 2) * f(m, t, r, ks)


def l(m: int, t: Pair, r: Pair, ks) -> Fraction:
    """l^(m)_{(t,r)} = -f^(m)_{(t,r)}(ks)   (t = label of F)."""
    return -f(m, t, r, ks)


_DET = {}


def kpq(m: int, t: Pair, r: Pair, ks, lower_first: int = 0) -> dict:
    """Every scalar of the complete J J poles at (m, t, r, k_1..k_m) on the named tensors K, P_p, Q_p:

        {'B': {'K': b_K, 'P': {p: p_p}, 'Q': {p: q_p}},                     double pole
         'C': {'K': {i: ..}, 'P': {p: {i: ..}}, 'Q': {p: {i: ..}}}}         simple pole, k_1 = label of dJt

    The K entries multiply nu = C_A - T(R), the P and Q entries lambda_{g,R}^2; tensors, index
    conventions are in assoc/kpq.py, the status in STATUS['kpq'].  Valid for any simple gauge algebra
    and anomaly-free matter content; assoc.theory.Theory assembles the operators."""
    from .kpq import coefficients
    return coefficients(m, t, r, ks, lower_first)


def poles(algebra, m: int, t: Pair, r: Pair, a: int, e: int, nf: int = 0, lam_sq=None) -> dict:
    """The complete Jt-only poles of J_a[t](z) J_e[r](0) at loop order m >= 1 (units u^m):

        {1: simple pole, 2: double pole},  each  {monomial: Fraction},
        monomial = tuple of (colour index d, label k, number of z-derivatives) for each Jt_d[k].

    algebra: 'su2' (f = epsilon), 'sl2', 'sl3', ... or an assoc.algebra.LieAlgebra; a, e index its
    basis.  nf > 0 adds N_f flavours of (fundamental + anti-fundamental) matter (sl(N) only); lam_sq
    = lambda_{g,R}^2 is then required unless the algebra is sl(2) (8 - N_f) or sl(3) (9 - N_f).
    These are the complete colour tensors of both poles; see STATUS['poles']."""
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


# number of output labels beyond m, and the extra shift of the label sum, for each coefficient
_NARGS = {"f": 1, "a": 1, "g": 1, "h1": 1, "h2": 1, "k": 1, "l": 1, "i": 1, "j": 1, "kpq": 0}
_SHIFT = {"f": 0, "a": 0, "g": 0, "h1": 0, "h2": 0, "k": 0, "l": 0, "i": 1, "j": 1, "kpq": 0}


def support(name: str, m: int, t: Pair, r: Pair):
    """All tuples of output labels ks allowed by the label constraints for coefficient ``name``
    ("f", "a", "i", "j", "g", "h1", "h2", "k", "l" or "kpq")."""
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
        if _nonzero(v):
            out[ks] = v
    return out


def _nonzero(v):
    if isinstance(v, dict):
        return any(_nonzero(x) for x in v.values())
    return any(v) if isinstance(v, list) else v != 0


def to_float(value, m: int):
    """Numerical value in the paper's normalisation: value * u^m = value * (16 pi^2)^(-m)."""
    scale = (16 * pi ** 2) ** (-m)
    if isinstance(value, list):
        return [float(v) * scale for v in value]
    return float(value) * scale
