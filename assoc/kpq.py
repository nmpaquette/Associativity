"""The complete J J poles at any loop order, as scalars on three families of colour tensors.

The Jt-only part of  J_a[t](z) J_b[r](0)  at m loops is, in units u^m (u = 1/(16 pi^2)),

  double pole   sum_{k_1..k_m}  [ nu b_K K^D_ab + lam^2 sum_{p=1}^{m-1} p_p P_p^D + lam^2 sum_{p=0}^{m-2} q_p Q_p^D ]
                : Jt_{d_1}[k_1] ... Jt_{d_m}[k_m] :
  simple pole   sum_{k_1..k_m}  sum_{i=1}^m [ nu c_K[i] K^{D[i]} + lam^2 c_P[p][i] P_p^{D[i]} + lam^2 c_Q[p][i] Q_p^{D[i]} ]
                : dJt_{d_1}[k_1] Jt_{d_2}[k_2] ... Jt_{d_m}[k_m] :

Here D = (d_1..d_m) and D[i] = (d_2..d_i, d_1, d_{i+1}..d_m); the sums run over ORDERED output
labels (there is no 1/m!); nu = C_A - T(R); lam^2 = lambda_{g,R}^2 is the anomaly coefficient
(lam-hat^2 = -lam^2 u / 3); and

  K^D_ab  = the chain of structure constants, with K^{empty}_ab = -K_ab
  P_p     = K^{d_1 e} K_{ea}^{d_2..d_p}  K^{d_{p+1} f} K_{fb}^{d_{p+2}..d_m}
  Q_p     = K_ab^{d_1..d_p}  K^{d_{p+1} e} K^{d_m f} K_{ef}^{d_{p+2}..d_{m-1}}.

These are the paper's b + lam-hat^2 d and c + lam-hat^2 e.  Every scalar is a finite sum of
products of the kernel f with rational weights; no Lie algebra enters.  The scalars are ordered
representatives: only the operators, after the commuting outputs are collected, are unique.

    coefficients(m, t, r, ks)  ->  {'B': {'K', 'P': {p}, 'Q': {p}}, 'C': {'K': {i}, 'P': {p: {i}}, 'Q': {p: {i}}}}

The formulas are Section 5 of the formula reference (docs/coefficients/):

    tensor decomposition (5.2)            single chain: b (5.4), c (5.10)-(5.11)
    b_{1,p} (5.9): a product of two j's   b_{2,p} (5.8), with the weights omega, rho (5.6)-(5.7)
    product c (5.12)-(5.17)               moving the derivative to the first output (5.18)-(5.19)

They are the formulas of Appendix B.6 of the paper, where they are derived.

Units.  The reference's scalars contain u^m (chain) or u^(m-1) (products, which there multiply
lam-hat^2).  Here everything is in units u^m and the products multiply lam^2, so

    b_K = u^-m b,    p_p = -(1/3) u^-(m-1) b_{1,p},    q_p = -(1/3) u^-(m-1) b_{2,p},

and likewise for c: c_K[i], c_P[p][i], c_Q[p][i] are the reference's c_i, c_{1,p;i}, c_{2,p;i}
evaluated at the relocated labels k^[i], i.e. the terms of (5.19).

How it is organised.  A "contraction" is one term f^(n) f^(m-n) with two labels of the outer f
summed over.  Its weight in each scalar depends only on the order of the labels, not on their
values, so the weights are computed once per loop order (integer tables, _tables) and each
scalar is then a dot product with the values of the contractions at the given labels.

Checks: research/checks/reference_formulas.py and reference_products.py transcribe the
reference independently of this module; research/checks/sufficiency.py tests the complete
J J J Jacobi identity with these values; api.STATUS['kpq'] has the summary.

Internal labels: A = 0 and B = 1 are the two external currents, Z = 2 an inserted third current,
and 3..m+2 the outputs.  A "forest" is a pair of chains, each written as
(left endpoint, right endpoint, ordered internal labels); it names one of the tensors P_p, Q_p.
"""
from array import array
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import comb, factorial, lcm
from operator import mul

from .coeffs import beta_j_coefficient
from .fcoeff import f as _f

A, B, Z = 0, 1, 2
ONE = (1, 1)
ZERO = Fraction(0)


def _add(x, y):
    return x[0] + y[0], x[1] + y[1]


def _sub(x, y):
    return x[0] - y[0], x[1] - y[1]


def _msum(modes):
    return sum(k[0] for k in modes), sum(k[1] for k in modes)


def _pairs(total):
    if min(total) < 0:
        return ()
    return tuple(((a, b), (total[0] - a, total[1] - b)) for a in range(total[0] + 1) for b in range(total[1] + 1))


def supported(m, t, r, ks):
    """True when (m, t, r, k_1..k_m) can carry a non-zero pole: m outputs, non-negative labels,
    both input degrees at least m, and labels adding up to t + r - m(1,1)."""
    return (m >= 1 and len(ks) == m and all(min(k) >= 0 for k in (t, r) + tuple(ks))
            and min(sum(t), sum(r)) >= m and _msum(ks) == (t[0] + r[0] - m, t[1] + r[1] - m))


def _j(m, t, r, ks):
    """j^(m)_{(t,r)}(ks), t the label of E"""
    if min(t) < 0 or sum(t) == 0:
        return ZERO
    return beta_j_coefficient(m, t, r, ks) / sum(t)


# ---------------------------------------------------------------- single chain K
# The chain scalars are sums over "windows": a run of L consecutive outputs of the chain that is
# fed, in some order, partly into the outer f (d - 1 of them) and partly into the inner f.  The
# weight of each ordering is a closed factorial expression, reference eqs. (5.4) and (5.11).
# b_K and all m derivative marks are accumulated in one pass, and orderings that give the same
# lists of labels are merged before any f is evaluated.
@lru_cache(None)
def _closed_weights(L, middle_mask, descent_mask):
    """(w, (v^(1), .., v^(L))): the weight of one ordering of a window in b_K, and in the scalar with
    the h-th output of the window differentiated.  The ordering enters through two bit masks over
    its labels 0..L-1:
    bit j of middle_mask: label j lies in the middle list M;  bit j of descent_mask: label j + 1
    stands before label j.  With N = #descents + [label L-1 not in M] and A = (-1)^N N! (L-N)!/(L+2)!,
        w = 2 (L + 1 - N) A,
        v^(h) = A { 2 (L - h + 1)(N + 1) - (L + 2) [1 + [h in M] - 2 [L in M] + 2 #descents at or after h] }."""
    last_mid = (middle_mask >> (L - 1)) & 1
    N = bin(descent_mask).count('1') + 1 - last_mid
    A = Fraction((-1) ** N * factorial(N) * factorial(L - N), factorial(L + 2))
    tails = [0] * L
    for j in range(L - 2, -1, -1):
        tails[j] = tails[j + 1] + ((descent_mask >> j) & 1)
    vs = tuple(A * (2 * (L - j) * (N + 1) - (L + 2) * (1 + ((middle_mask >> j) & 1) - 2 * last_mid + 2 * tails[j]))
               for j in range(L))
    return 2 * (L + 1 - N) * A, vs


@lru_cache(None)
def _perm_weights(d, perm):
    """_closed_weights for the ordering `perm` of a window whose first d - 1 entries go to the outer f"""
    L = len(perm)
    pos = [0] * L
    for i, lab in enumerate(perm):
        pos[lab] = i
    return _closed_weights(L, sum(1 << j for j in range(L) if pos[j] < d - 1),
                           sum(1 << j for j in range(L - 1) if pos[j] > pos[j + 1]))


@lru_cache(None)
def _convolution(n, q, t, r, prefix, middle, inner, suffix):
    """sum over x + y of  f^(n)_{(t,r)}(prefix, x, middle, y, suffix)  f^(q)_{(y,x)}(inner)"""
    val = ZERO
    for x, y in _pairs(_add(_msum(inner), (q, q))):
        fi = _f(q, y, x, inner)
        if fi:
            val += _f(n, t, r, prefix + (x,) + middle + (y,) + suffix) * fi
    return val


@lru_cache(None)
def _chain_core(m, t, r, ks):
    """(b_K, (gamma_1, .., gamma_m)): the double-pole scalar and every marked scalar of the chain
    K^{d_1..d_m} at labels ks in chain order."""
    if not supported(m, t, r, ks):
        return ZERO, (ZERO,) * m
    b = ZERO
    c = [ZERO] * m
    before = [ZERO] * (m + 1)                 # marks in front of a window receive its b weight
    for n in range(1, m + 1):
        q = m - n
        for d in range(1, n + 1):
            L = q + d
            for a in range(n - d + 1):
                prefix, window, suffix = ks[:a], ks[a:a + L], ks[a + L:]
                grouped = {}
                for perm in permutations(range(L)):
                    key = (tuple(window[j] for j in perm[:d - 1]), tuple(window[j] for j in perm[d - 1:]))
                    w, vs = _perm_weights(d, perm)
                    acc = grouped.get(key)
                    if acc is None:
                        grouped[key] = [w] + list(vs)
                    else:
                        acc[0] += w
                        for h in range(L):
                            acc[h + 1] += vs[h]
                for (middle, inner), acc in grouped.items():
                    if not any(acc):
                        continue
                    val = _convolution(n, q, t, r, prefix, middle, inner, suffix)
                    if not val:
                        continue
                    bt = acc[0] * val
                    b += bt
                    if a:
                        before[0] += bt
                        before[a] -= bt
                    for h in range(L):
                        c[a + h] += acc[h + 1] * val
    run = ZERO
    for i in range(m):
        run += before[i]
        c[i] += run
    return b, tuple(c)


def b_K(m, t, r, ks):
    """b_K^(m)_{(t,r)}(k_1..k_m): the double-pole scalar of nu K^{d_1..d_m}_ab."""
    return _chain_core(m, tuple(t), tuple(r), tuple(ks))[0]


def _chain_marked(m, t, r, ks, mark):
    """scalar of K^{d_1..d_m} with output number `mark` (1-based, in chain order) differentiated"""
    return _chain_core(m, t, r, ks)[1][mark - 1]


def _relocate(ks, i):
    """derivative-first labels -> chain order with the first label at position i"""
    return ks[1:i] + ks[:1] + ks[i:]


def c_K(m, t, r, ks, i):
    """c_K^(m)[i]: simple-pole scalar of nu K^{d_2..d_i d_1 d_{i+1}..d_m}_ab; k_1 is the dJt label."""
    return _chain_marked(m, t, r, _relocate(tuple(ks), i), i)


# ------------------------------------------------- products P, Q: helpers
@lru_cache(None)
def _cyclic(word, target):
    """Weight of a cyclic word of labels on one chain `target`: restrict the word to the chain's
    labels, rotate until the chain's first label leads, and count the descents n among the rest;
    the weight is (-1)^n / ((L-1) binom(L-2, n)) for a chain of L labels."""
    allowed = set(target)
    word = tuple(x for x in word if x in allowed)
    at = word.index(target[0])
    word = word[at:] + word[:at]
    pos = {x: i for i, x in enumerate(word)}
    order = tuple(pos[x] for x in target[1:])
    n = sum(order[i] > order[i + 1] for i in range(len(order) - 1))
    return Fraction((-1) ** n, (len(word) - 1) * comb(len(word) - 2, n))


def _labels(chain):
    return (chain[0],) + tuple(chain[2]) + (chain[1],)


# ------------------------------------------------- products P, Q: weight tables
#
# Reference section 5.3.  The two orientations of a contraction are taken together, and the sum
# over the positions at which a third current Z can be inserted along a chain
# U = (u_0, .., u_{|U|-1}) is done in closed form.  For a word W_0 of labels, with D_U and D_V
# its descent counts on the two chains of a forest,
#
#   omega = (-1)^(D_U + D_V) D_U! (|U|-2-D_U)! D_V! (|V|-2-D_V)! / ((|U|-1)! (|V|-1)!)           (5.6)
#   rho_U(alpha) = 2 D_{U,alpha} + [Z before u_alpha in W_+] + [Z before u_alpha in W_-]
#                  - 2 alpha (D_U + 1)/|U|                                                        (5.7)
#
# Two kinds of numbers are built from them, and every P and Q scalar is a combination of these:
#
#   "prefix"   (-1)^m/3 * sum of  sign * omega * rho_U(alpha) * (sum_{x,y} f f)   over contractions
#              and words: the first alpha insertion positions of Z along the chain U, summed;
#   "contact"  the same with rho replaced by 1 and f f weighted by beta(y) - beta(x): the
#              conformal contact term.
def _p_forest(m, p):
    return ((A, 3, tuple(reversed(range(4, p + 3)))), (B, p + 3, tuple(reversed(range(p + 4, m + 3)))))


def _q_forest(m, p):
    return ((A, B, tuple(range(3, p + 3))), (p + 3, m + 2, tuple(range(p + 4, m + 2))))


def _gap_forest(forest, comp, g):
    left, right, middle = forest[comp]
    return forest[:comp] + ((left, right, middle[:g] + (Z,) + middle[g:]),) + forest[comp + 1:]


@lru_cache(None)
def _descent_ints(L):
    """(-1)^D D! (L-2-D)! for D = 0..L-2: the numerators of (5.6) for a chain of L labels, over (L-1)!"""
    return tuple((-1) ** D * factorial(D) * factorial(L - 2 - D) for D in range(L - 1))


@lru_cache(None)
def _diagrams(m):
    """every paired f^(n) f^(m-n) contraction: (n, a, d, assignment, outer label indices, inner label
    indices); the contracted labels x, y are in slots a and a + d of the outer f (index -1 there)"""
    out = []
    for n in range(1, m + 1):
        for d in range(1, n + 1):
            for a in range(n - d + 1):
                free = [s for s in range(n + 1) if s != a and s != a + d]
                for assignment in permutations(range(3, m + 3)):
                    outer = [-1] * (n + 1)
                    for slot, lab in zip(free, assignment):
                        outer[slot] = lab - 3
                    out.append((n, a, d, assignment, tuple(outer), tuple(x - 3 for x in assignment[n - 1:])))
    return tuple(out)


@lru_cache(None)
def _tables(m):
    """Weights of all paired contractions in everything the P and Q scalars of loop order m use.

    Returns ({key: (denominator, diagram ids, integer weights)}, ids of all diagrams used), with
    key = (forest, None, 0) for the contact and (forest, comp, alpha) for the sum of the first alpha
    insertion gaps of chain comp of the forest, 1 <= alpha <= number of gaps.  The weight of diagram
    i in a key is weights[.] / denominator.  Nothing here depends on the mode labels."""
    members = [_p_forest(m, p) for p in range(1, m)] + [_q_forest(m, p) for p in range(m - 1)]
    keys, plan = [], []
    for forest in members:
        c0, c1 = (_labels(c) for c in forest)
        L0, L1 = len(c0), len(c1)
        den = 3 * factorial(L0 - 1) * factorial(L1 - 1)
        plan.append((len(keys), c0, c1, _descent_ints(L0), _descent_ints(L1)))
        keys.append(((forest, None, 0), den))
        keys += [((forest, 0, al), den * L0) for al in range(1, L0)]
        keys += [((forest, 1, al), den * L1) for al in range(1, L1)]
    nk = len(keys)
    ids = [array('l') for _ in range(nk)]
    ws = [array('q') for _ in range(nk)]
    W2 = 2 * (m + 2)                                    # positions are doubled: Z sits between labels
    pos = [0] * (m + 3)
    glob = (-1) ** m
    for di, (n, a, d, assignment, _, _) in enumerate(_diagrams(m)):
        left = list(assignment[:a])
        middle = list(assignment[a:a + d - 1])[::-1]
        right = list(assignment[a + d - 1:n - 1])
        inner = list(assignment[n - 1:])[::-1]
        zp, zm = 2 * (a + 1) - 1, 2 * (a + len(inner)) + 1          # Z in W_+ and in W_-
        s0 = glob * (-1) ** (a + 1)
        acc = [0] * nk
        nl, nr = len(left), len(right)
        for lm in range(1 << nl):
            ls = [x for i, x in enumerate(left) if lm >> i & 1]
            lc = [x for i, x in enumerate(left) if not lm >> i & 1]
            head = ls[::-1] + [A] + lc + inner
            for rm in range(1 << nr):
                rs = [x for i, x in enumerate(right) if rm >> i & 1]
                rc = [x for i, x in enumerate(right) if not rm >> i & 1]
                for i, x in enumerate(head + rs + [B] + rc[::-1] + middle):
                    pos[x] = 2 * i
                s = s0 * (-1) ** (len(ls) + len(rs))
                for base, c0, c1, N0, N1 in plan:
                    o = pos[c0[0]]
                    rp0 = [(pos[x] - o) % W2 for x in c0[1:]]
                    zp0, zm0 = (zp - o) % W2, (zm - o) % W2
                    o = pos[c1[0]]
                    rp1 = [(pos[x] - o) % W2 for x in c1[1:]]
                    zp1, zm1 = (zp - o) % W2, (zm - o) % W2
                    D0 = sum(rp0[i] > rp0[i + 1] for i in range(len(rp0) - 1))
                    D1 = sum(rp1[i] > rp1[i + 1] for i in range(len(rp1) - 1))
                    wt = s * N0[D0] * N1[D1]
                    acc[base] += wt
                    k = base + 1
                    L, part, shift = len(rp0) + 1, 0, 2 * (D0 + 1)
                    for al in range(1, L):
                        u = rp0[al - 1]
                        if al > 1 and rp0[al - 2] > u:
                            part += 1
                        acc[k] += wt * ((2 * part + (zp0 < u) + (zm0 < u)) * L - al * shift)
                        k += 1
                    L, part, shift = len(rp1) + 1, 0, 2 * (D1 + 1)
                    for al in range(1, L):
                        u = rp1[al - 1]
                        if al > 1 and rp1[al - 2] > u:
                            part += 1
                        acc[k] += wt * ((2 * part + (zp1 < u) + (zm1 < u)) * L - al * shift)
                        k += 1
        for ki, v in enumerate(acc):
            if v:
                ids[ki].append(di)
                ws[ki].append(v)
    table = {key: (den, ids[ki], ws[ki]) for ki, (key, den) in enumerate(keys)}
    return table, tuple(sorted(set().union(*ids)))


@lru_cache(None)
def _diagram_value(n, q, a, d, t, r, outer, inner):
    """(sum over the contracted labels x, y of f^(n)_{(t,r)}(outer) f^(q)_{(y,x)}(inner), the same sum
    weighted by beta(y) - beta(x)); x and y fill slots a and a + d of outer"""
    outer = list(outer)
    g0 = g1 = ZERO
    for x, y in _pairs(_add(_msum(inner), (q, q))):
        outer[a], outer[a + d] = x, y
        fo = _f(n, t, r, tuple(outer))
        if fo:
            v = fo * _f(q, y, x, inner)
            g0 += v
            g1 += (sum(y) - sum(x)) * v
    return g0, g1


@lru_cache(maxsize=64)
def _diagram_vector(m, t, r, ks):
    """(denominator, integer values, integer beta-weighted values) of every diagram, at these labels"""
    diagrams = _diagrams(m)
    vals = {}
    for i in _tables(m)[1]:
        n, a, d, _, outer, inner = diagrams[i]
        v = _diagram_value(n, m - n, a, d, t, r, tuple(ks[x] if x >= 0 else None for x in outer),
                           tuple(ks[x] for x in inner))
        if v[0] or v[1]:
            vals[i] = v
    den = lcm(*(x.denominator for v in vals.values() for x in v)) if vals else 1
    vec0, vec1 = [0] * len(diagrams), [0] * len(diagrams)
    for i, (g0, g1) in vals.items():
        vec0[i] = g0.numerator * (den // g0.denominator)
        vec1[i] = g1.numerator * (den // g1.denominator)
    return den, vec0, vec1


def _weighted(m, t, r, ks, key):
    den_w, ids, ws = _tables(m)[0][key]
    den, vec0, vec1 = _diagram_vector(m, t, r, ks)
    vec = vec1 if key[1] is None else vec0
    return Fraction(sum(map(mul, ws, map(vec.__getitem__, ids))), den_w * den)


def _contact(m, t, r, ks, forest):
    """the conformal contact term of a forest"""
    return _weighted(m, t, r, ks, (forest, None, 0))


def _gaps(m, t, r, ks, forest, comp):
    """the contribution of each insertion position of Z along chain `comp` of the forest, position
    by position: differences of the closed prefix sums"""
    out, last = [], ZERO
    for al in range(1, len(forest[comp][2]) + 2):
        cur = _weighted(m, t, r, ks, (forest, comp, al))
        out.append(cur - last)
        last = cur
    return tuple(out)


# ------------------------------------------------------------- products: public
def p_P(m, p, t, r, ks):
    """p_p^(m)_{(t,r)}(k_1..k_m): double-pole scalar of lam^2 P_p, 1 <= p < m.

    Reference eq. (5.9): a product of two j's, one for each chain of P_p, summed over the ways
    l + v = k_1 + .. + k_p + p(1,1) of sharing the labels of the two currents between them,

        b_{1,p} = u sum_{l <= t, v <= r}  C(t1,l1) C(t2,l2)/C(|t|,|l|)  C(r1,v1) C(r2,v2)/C(|r|,|v|)
                    j^(p-1)_{(v,l)}(k_1..k_p)  j^(m-p-1)_{(t-l,r-v)}(k_{p+1}..k_m),

    and p_p = -b_{1,p}/3 in the units of this module."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    head, tail = ks[:p], ks[p:]
    T, R = sum(t), sum(r)
    ans = ZERO
    for l, v in _pairs(_add(_msum(head), (p, p))):
        if l[0] > t[0] or l[1] > t[1] or v[0] > r[0] or v[1] > r[1]:
            continue
        first = _j(p - 1, v, l, head)
        if not first:
            continue
        second = _j(m - p - 1, _sub(t, l), _sub(r, v), tail)
        if second:
            ans += Fraction(comb(t[0], l[0]) * comb(t[1], l[1]) * comb(r[0], v[0]) * comb(r[1], v[1]),
                            comb(T, sum(l)) * comb(R, sum(v))) * first * second
    return -ans / 3


def q_Q(m, p, t, r, ks):
    """q_p^(m)_{(t,r)}(k_1..k_m): double-pole scalar of lam^2 Q_p, 0 <= p <= m - 2."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    return sum(_gaps(m, t, r, ks, _q_forest(m, p), 0), ZERO) / ((m - p) * (m - p - 1))


def _p_marked(m, p, t, r, ks, mark):
    """c_{1,p;mark} of reference eq. (5.13): the double-pole scalar when the derivative is on the
    chain of the first current, plus the insertion sums along that chain up to the marked output"""
    forest = _p_forest(m, p)
    regular = (-1) ** m * p * (m - p) * p_P(m, p, t, r, ks)
    for comp, (left, right, middle) in enumerate(forest):
        val = regular if comp == 0 else ZERO
        for lab, rho in zip(middle + (right,), _gaps(m, t, r, ks, forest, comp)):
            val -= rho
            if lab == mark + 2:
                return Fraction((-1) ** m, p * (m - p)) * val
    raise AssertionError


def _q_marked(m, p, t, r, ks, mark):
    forest = _q_forest(m, p)
    g0 = _gaps(m, t, r, ks, forest, 0)
    regular = sum(g0, ZERO)
    ans = {}
    val = regular
    for lab, rho in zip(forest[0][2], g0):
        val -= rho
        ans[lab] = val
    left, right, middle = forest[1]
    rel = {left: ZERO}
    val = ZERO
    for lab, rho in zip(middle + (right,), _gaps(m, t, r, ks, forest, 1)):
        val -= rho
        rel[lab] = val
    w = lambda lab: sum(ks[lab - 3]) + 2
    num = (sum(t) * regular + _contact(m, t, r, ks, forest)
           - sum((w(l) * v for l, v in ans.items()), ZERO) - sum((w(l) * v for l, v in rel.items()), ZERO))
    const = num / sum(w(l) for l in rel)
    ans.update({l: const + v for l, v in rel.items()})
    return ans[mark + 2] / ((m - p) * (m - p - 1))


def c_P(m, p, t, r, ks, i):
    """c_P^(m)[p][i]: simple-pole scalar of lam^2 P_p^{D[i]}; k_1 is the dJt label."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    return _p_marked(m, p, t, r, _relocate(ks, i), i)


def c_Q(m, p, t, r, ks, i):
    """c_Q^(m)[p][i]: simple-pole scalar of lam^2 Q_p^{D[i]}; k_1 is the dJt label."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    return _q_marked(m, p, t, r, _relocate(ks, i), i)


def coefficients(m, t, r, ks):
    """All scalars of both poles at (m, t, r, k_1..k_m); see the module docstring.

    For 'C', k_1 is the label of the differentiated Jt."""
    t, r, ks = tuple(t), tuple(r), tuple(tuple(k) for k in ks)
    if m < 1 or len(ks) != m:
        raise ValueError("m >= 1 and exactly m output labels are required")
    return _coefficients(m, t, r, ks)


@lru_cache(None)
def _coefficients(m, t, r, ks):
    R = range(1, m + 1)
    return {
        'B': {'K': b_K(m, t, r, ks),
              'P': {p: p_P(m, p, t, r, ks) for p in range(1, m)},
              'Q': {p: q_Q(m, p, t, r, ks) for p in range(m - 1)}},
        'C': {'K': {i: c_K(m, t, r, ks, i) for i in R},
              'P': {p: {i: c_P(m, p, t, r, ks, i) for i in R} for p in range(1, m)},
              'Q': {p: {i: c_Q(m, p, t, r, ks, i) for i in R} for p in range(m - 1)}},
    }


# ------------------------------------------------------- assembly for a given algebra
def operators(g, nu, lam_sq, m, t, r, a, b):
    """The Jt-only poles of J_a[t] J_b[r] at m loops as operators, from the scalars above and the
    K, P, Q tensors of the LieAlgebra g:  {1: simple pole, 2: double pole}, each
    {monomial: Fraction} with monomial = sorted tuple of (('Jt', d, k), number of derivatives)
    (the element format of assoc/ope.py without the unknown slot).  Units u^m."""
    from .fcoeff import compositions
    t, r = tuple(t), tuple(r)
    nu, lam = Fraction(nu), Fraction(lam_sq)
    out = {1: {}, 2: {}}
    if m < 1 or min(sum(t), sum(r)) < m:
        return out
    ab = (a, b)
    fam = [(nu, 'K', None, dict(g.chain(m).get(ab, ())))]
    if lam:
        fam += [(lam, 'P', p, g.ptensor(m, p).get(ab, {})) for p in range(1, m)]
        fam += [(lam, 'Q', p, g.qtensor(m, p).get(ab, {})) for p in range(m - 1)]
    fam = [x for x in fam if x[0] and x[3]]
    if not fam:
        return out
    Bo, Co = out[2], out[1]
    for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):
        s = _coefficients(m, t, r, ks)
        letters = [[(('Jt', d, ks[i]), 0) for d in range(g.dim)] for i in range(m)]
        dletters = [(('Jt', d, ks[0]), 1) for d in range(g.dim)]
        for pref, name, p, ten in fam:
            sb = s['B'][name] if p is None else s['B'][name][p]
            if sb:
                sb *= pref
                for D, v in ten.items():
                    mono = tuple(sorted(letters[i][D[i]] for i in range(m)))
                    Bo[mono] = Bo.get(mono, 0) + sb * v
            sc = s['C'][name] if p is None else s['C'][name][p]
            for i in range(1, m + 1):
                if not sc[i]:
                    continue
                c = pref * sc[i]
                for Di, v in ten.items():                 # Di = (d_2..d_i, d_1, d_{i+1}..d_m)
                    mono = tuple(sorted([dletters[Di[i - 1]]] + [letters[j + 1][Di[j]] for j in range(i - 1)]
                                        + [letters[j][Di[j]] for j in range(i, m)]))
                    Co[mono] = Co.get(mono, 0) + c * v
    return {pole: {k: v for k, v in el.items() if v != 0} for pole, el in out.items()}
