"""Named-tensor ("Option 2") scalar coefficients of the full J J poles at any loop order.

The Jt-only part of  J_a[t](z) J_b[r](0)  at m loops is, in units u^m (u = 1/(16 pi^2)),

  double pole   sum_{k_1..k_m}  [ nu b_K K^D_ab + lam^2 sum_{p=1}^{m-1} p_p P_p^D + lam^2 sum_{p=0}^{m-2} q_p Q_p^D ]
                : Jt_{d_1}[k_1] ... Jt_{d_m}[k_m] :
  simple pole   sum_{k_1..k_m}  sum_{i=1}^m [ nu c_K[i] K^{D[i]} + lam^2 c_P[p][i] P_p^{D[i]} + lam^2 c_Q[p][i] Q_p^{D[i]} ]
                : dJt_{d_1}[k_1] Jt_{d_2}[k_2] ... Jt_{d_m}[k_m] :

with D = (d_1..d_m), D[i] = (d_2..d_i, d_1, d_{i+1}..d_m), the sums over ORDERED output labels
(no 1/m!), nu = C_A - T(R), lam^2 = lambda_{g,R}^2 of eq. (2.10) (lam-hat^2 = -lam^2 u / 3), and

  K^D_ab  = the chain of eq. (3.14)
  P_p     = K^{d_1 e} K_{ea}^{d_2..d_p}  K^{d_{p+1} f} K_{fb}^{d_{p+2}..d_m}
  Q_p     = K_ab^{d_1..d_p}  K^{d_{p+1} e} K^{d_m f} K_{ef}^{d_{p+2}..d_{m-1}}      (K^{empty}_ab = -K_ab).

This is the complete b + lam-hat^2 d and c + lam-hat^2 e.  Every scalar is a finite sum of the
known f (and, at one place, the corrected j) with rational weights; no Lie algebra enters.

    coefficients(m, t, r, ks)  ->  {'B': {'K', 'P': {p}, 'Q': {p}}, 'C': {'K': {i}, 'P': {p: {i}}, 'Q': {p: {i}}}}

The formulas are Section 5 of the formula reference (docs/coefficients/): tensor decomposition
(5.2), single chain b (5.4), b_{2,p} (5.8), b_{1,p} (5.10) and, on resonance Delta_p = 0,
(5.11)-(5.13), chain c (5.14)-(5.15), product c (5.16)-(5.21), relocation (5.22)-(5.23) (numbers
of reference revision 2).  The regular products are evaluated in the revision-2 form: paired
contractions with the closed weights omega (5.6) and rho (5.7) (_tables), from which the
insertion-gap sources and the contact beta(y) - beta(x) follow.  The resonant b_{1,p} is the same
finite sum as (5.11)-(5.13), organised level by level with equal states merged (_p_word); its
unit-weight translations are kept as steps rather than summed.  The earlier term-by-term
definitions are kept as _source_reference and _contact_reference, and
research/checks/reference_products.py transcribes the revision-2 formulas independently of this
module.  Units: the reference's scalars contain u^m (chain) or u^(m-1) (products, which
multiply lam-hat^2); here everything is in units u^m and the products multiply lam^2, so

    b_K = u^-m b,   p_p = -(1/3) u^-(m-1) b_{1,p},   q_p = -(1/3) u^-(m-1) b_{2,p},

likewise for c; c_K[i], c_P[p][i], c_Q[p][i] are the reference's c_i, c_{1,p;i}, c_{2,p;i} evaluated
at the relocated labels k^[i], i.e. the terms of (5.23).  (Original source:
'research/analytic work/bc_all_orders_scalar_solution_source.zip', re-implemented here on
assoc.fcoeff.f and assoc.coeffs.bj_covariant.)
Status: equals the direct recursion of assoc/determine.py on every operator coefficient at the
levels listed in api.STATUS['kpq']; the reference states a conditional all-order theorem (its
Section 7), and research/checks/sufficiency.py checks the complete J J J Jacobi identity.

Internal labels: A = 0, B = 1 (the external currents), Z = 2 (an inserted current), outputs 3..m+2.
A forest is a pair of chains (left endpoint, right endpoint, ordered internal labels).
"""
from array import array
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from math import comb, factorial, lcm
from operator import mul

from .coeffs import bj_covariant
from .fcoeff import f as _f

A, B, Z, SOFT = 0, 1, 2, -1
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
    return (m >= 1 and len(ks) == m and all(min(k) >= 0 for k in (t, r) + tuple(ks))
            and min(sum(t), sum(r)) >= m and _msum(ks) == (t[0] + r[0] - m, t[1] + r[1] - m))


def _j(m, t, r, ks):
    """corrected j^(m)_{(t,r)}(ks), t the label of E"""
    if min(t) < 0 or sum(t) == 0:
        return ZERO
    return bj_covariant(m, t, r, ks) / sum(t)


# ---------------------------------------------------------------- single chain K
@lru_cache(None)
def _window_weight(d, perm):
    L = len(perm)
    inv = tuple(perm.index(i) for i in range(L))
    n = sum(inv[i] > inv[i + 1] for i in range(L - 1)) + (inv[-1] >= d - 1)
    return Fraction(2 * (-1) ** n, (L + 2) * comb(L + 1, n))


@lru_cache(None)
def _window_sum(m, n, d, a, perm, t, r, ks):
    """sum_{x+y} f^(n)_{(t,r)}(k_1..k_a, x, M, y, ..) f^(q)_{(y,x)}(Y): M, Y = the permuted window"""
    q = m - n
    L = q + d
    window = ks[a:a + L]
    middle = tuple(window[i] for i in perm[:d - 1])
    inner = tuple(window[i] for i in perm[d - 1:])
    val = ZERO
    for x, y in _pairs(_add(_msum(inner), (q, q))):
        fo = _f(n, t, r, ks[:a] + (x,) + middle + (y,) + ks[a + L:])
        if fo:
            val += fo * _f(q, y, x, inner)
    return val


@lru_cache(None)
def _b_K_reference(m, t, r, ks):
    """b_K by the window formula as first ported (one term per permutation); kept as a cross-check
    of the faster _chain_core."""
    if not supported(m, t, r, ks):
        return ZERO
    ans = ZERO
    for n in range(1, m + 1):
        for d in range(1, n + 1):
            for perm in permutations(range(m - n + d)):
                w = _window_weight(d, perm)
                for a in range(n - d + 1):
                    ans += w * _window_sum(m, n, d, a, perm, t, r, ks)
    return ans


def _descent_weight(word, target):
    pos = {x: i for i, x in enumerate(word)}
    ranks = tuple(pos[x] for x in target)
    n = sum(ranks[i] > ranks[i + 1] for i in range(len(ranks) - 1))
    return Fraction((-1) ** n, len(word) * comb(len(word) - 1, n))


@lru_cache(None)
def _marked_weight(d, perm, rel):
    L = len(perm)
    if rel > L:
        return ZERO
    middle, inner = perm[:d - 1], perm[d - 1:]
    b, z = L, L + 1
    tails = ((z,) + tuple(reversed(inner)) + (b,) + tuple(reversed(middle)),
             tuple(reversed(inner)) + (z, b) + tuple(reversed(middle)))
    val = ZERO
    for gap in range(max(rel, 0), L + 1):
        target = tuple(range(gap)) + (z,) + tuple(range(gap, L)) + (b,)
        val += _descent_weight(tails[0], target) + _descent_weight(tails[1], target)
    return (-1) ** L * val


@lru_cache(None)
def _chain_marked_reference(m, t, r, ks, mark):
    """marked chain scalar with the gap-sum weights of _marked_weight (cross-check of _chain_core)"""
    if not supported(m, t, r, ks):
        return ZERO
    ans = ZERO
    for n in range(1, m + 1):
        for d in range(1, n + 1):
            for perm in permutations(range(m - n + d)):
                for a in range(n - d + 1):
                    w = _marked_weight(d, perm, mark - a)
                    if w:
                        ans += w * _window_sum(m, n, d, a, perm, t, r, ks)
    return ans


# Fast evaluation of the same chain scalars ('analytic work/C_CLOSED_FORM_AGENT_PACKAGE.zip'): the marked
# weight in closed form instead of a gap sum, b_K and all m marks in one pass, and permutations
# that give the same ordered label lists merged after their (distinct) weights have been added.
@lru_cache(None)
def _closed_weights(L, middle_mask, descent_mask):
    """(w, (v^(1), .., v^(L))) for a local permutation, from two bit masks over its labels 0..L-1:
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
    L = len(perm)
    pos = [0] * L
    for i, lab in enumerate(perm):
        pos[lab] = i
    return _closed_weights(L, sum(1 << j for j in range(L) if pos[j] < d - 1),
                           sum(1 << j for j in range(L - 1) if pos[j] > pos[j + 1]))


@lru_cache(None)
def _convolution(n, q, t, r, prefix, middle, inner, suffix):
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


# ------------------------------------------------- products P, Q: source weights
@lru_cache(None)
def _cyclic(word, target):
    """coefficient of an anchored quadratic trace word"""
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


@lru_cache(None)
def _forest_weight(word, forest):
    """coefficient of the K x K comb pair in the quartic part of Tr(word), lam^2 removed"""
    targets = tuple(_labels(c) for c in forest)
    if set(word) != set(targets[0]) | set(targets[1]):
        return ZERO
    val = Fraction((-1) ** (len(word) - 2), 3)
    for tg in targets:
        val *= _cyclic(word, tg)
    return val


@lru_cache(None)
def _wheel_words(m, n, p, j, assignment):
    """signed cyclic colour words of one f^(n) f^(m-n) contraction with a current Z inserted"""
    q = m - n
    low, high = sorted((p, j))
    outer = [None] * (n + 1)
    for slot, lab in zip((s for s in range(n + 1) if s not in (p, j)), assignment[:n - 1]):
        outer[slot] = lab
    left, right = tuple(outer[:low]), tuple(outer[high + 1:])
    middle = tuple(reversed(outer[low + 1:high]))
    inner = tuple(assignment[n - 1:])
    out = []
    for lm in range(1 << len(left)):
        ls = tuple(x for i, x in enumerate(left) if lm >> i & 1)
        lc = tuple(x for i, x in enumerate(left) if not lm >> i & 1)
        aw = tuple(reversed(ls)) + (A,) + lc
        for rm in range(1 << len(right)):
            rs = tuple(x for i, x in enumerate(right) if rm >> i & 1)
            rc = tuple(x for i, x in enumerate(right) if not rm >> i & 1)
            bw = rs + (B,) + tuple(reversed(rc))
            if p < j:
                word = aw + (Z,) + tuple(reversed(inner)) + bw + middle
            else:
                word = aw + inner + (Z,) + bw + middle
            out.append((word, (-1) ** (low + 1 + len(ls) + len(rs) + q * (p > j))))
    return tuple(out)


@lru_cache(None)
def _source_weight(m, n, p, j, assignment, forest):
    return -sum((s * _forest_weight(w, forest) for w, s in _wheel_words(m, n, p, j, assignment)), ZERO)


@lru_cache(None)
def _contact_weight(m, n, p, j, assignment, forest):
    o = 1 if p > j else -1
    return sum((o * s * _forest_weight(tuple(x for x in w if x != Z), forest)
                for w, s in _wheel_words(m, n, p, j, assignment)), ZERO)


@lru_cache(None)
def _diagram_sum(m, n, p, j, assignment, t, r, ks, beta_weight=False):
    q = m - n
    outer = [None] * (n + 1)
    for slot, lab in zip((s for s in range(n + 1) if s not in (p, j)), assignment[:n - 1]):
        outer[slot] = ks[lab - 3]
    inner = tuple(ks[x - 3] for x in assignment[n - 1:])
    ans = ZERO
    for x, y in _pairs(_add(_msum(inner), (q, q))):
        outer[p], outer[j] = x, y
        fo = _f(n, t, r, tuple(outer))
        if fo:
            ans += (sum(x) if beta_weight else 1) * fo * _f(q, y, x, inner)
    return ans


def _coordinate(weight, beta_weight):
    @lru_cache(None)
    def coord(m, t, r, ks, forest):
        ans = ZERO
        for n in range(1, m + 1):
            for p, j in permutations(range(n + 1), 2):
                for assignment in permutations(range(3, m + 3)):
                    w = weight(m, n, p, j, assignment, forest)
                    if w:
                        ans += w * _diagram_sum(m, n, p, j, assignment, t, r, ks, beta_weight)
        return ans
    return coord


# The two functions below are the term-by-term definitions (one inserted current Z, one contraction
# orientation at a time); _gaps and _contact further down compute the same numbers from the closed
# weights of the formula reference and precomputed integer tables, and are what the module uses.
_source_reference = _coordinate(_source_weight, False)      # insertion-gap source of a forest containing Z
_contact_reference = _coordinate(_contact_weight, True)     # complete gauge + matter conformal contact


# ------------------------------------------------- products P, Q: weight tables
#
# Reference (revision 2), section 5.3: the two orientations of a contraction are paired and the sum
# over the positions of Z along a chain U = (u_0, .., u_{|U|-1}) is done in closed form.  For a word
# W_0 (without Z) of a paired contraction, with D_U, D_V its descent counts on the two chains,
#
#   omega = (-1)^(D_U + D_V) D_U! (|U|-2-D_U)! D_V! (|V|-2-D_V)! / ((|U|-1)! (|V|-1)!)           (5.6)
#   rho_U(alpha) = 2 D_{U,alpha} + [Z before u_alpha in W_+] + [Z before u_alpha in W_-]
#                  - 2 alpha (D_U + 1)/|U|                                                        (5.7)
#
# and  (-1)^m/3 * sum over contractions and words of  sign * omega * rho_U(alpha) * (sum_{x,y} f f)
# is the sum of the first alpha insertion-gap sources of the chain U (the term-by-term definition
# _source_reference above); the same with rho replaced by 1 and f f weighted by beta(y) - beta(x)
# is the conformal contact (_contact_reference).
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
    """complete gauge + matter conformal contact of a forest (equals _contact_reference)"""
    return _weighted(m, t, r, ks, (forest, None, 0))


def _gaps(m, t, r, ks, forest, comp):
    """insertion-gap sources of chain comp of the forest, gap by gap (each equals _source_reference
    of the forest with Z in that gap); computed as differences of the closed prefix sums"""
    out, last = [], ZERO
    for al in range(1, len(forest[comp][2]) + 2):
        cur = _weighted(m, t, r, ks, (forest, comp, al))
        out.append(cur - last)
        last = cur
    return tuple(out)


def _p_direct(m, t, r, ks, forest):
    """P scalar in left-external-endpoint chains from the conformal equation; None on resonance"""
    den = sum(t)
    num = -_contact(m, t, r, ks, forest)
    for comp, (left, right, middle) in enumerate(forest):
        prefix = ZERO
        for lab, rho in zip(middle + (right,), _gaps(m, t, r, ks, forest, comp)):
            prefix += rho
            w = sum(ks[lab - 3]) + 2
            num -= w * prefix
            if comp == 0:
                den -= w
    if den:
        return num / den
    if num:
        raise ValueError(f"non-zero resonant numerator at {(m, t, r, ks)}: the formulas are inconsistent here")
    return None


# ------------------------------------------------- resonant P: soft-current paths
@lru_cache(None)
def _comb_word(order, word):
    if len(order) != len(word) or set(order) != set(word):
        return 0
    sign, cur = 1, tuple(word)
    for x in reversed(order[1:]):
        if cur[0] == x:
            cur = cur[1:]
        elif cur[-1] == x:
            sign, cur = -sign, cur[:-1]
        else:
            return 0
    return sign if cur == order[:1] else 0


@lru_cache(None)
def _j_word(emode, cur, imodes):
    p = len(imodes)
    if p < 1 or min(emode + cur) < 0 or emode == (0, 0):
        return ZERO
    target = tuple(reversed(range(p)))
    ans = ZERO
    for order in permutations(range(p)):
        w = _comb_word(order, target)
        if w:
            ans += w * _j(p - 1, emode, cur, tuple(imodes[i] for i in order))
    return ans


@lru_cache(None)
def _soft_word_weight(m, n, marked, assignment, placement, side, p):
    ti = (A,) + tuple(reversed(range(3, p + 3)))
    tj = (B, Z) + tuple(reversed(range(p + 3, m + 3)))
    outer = [None] * (n + 1)
    for slot, tag in zip((i for i in range(n + 1) if i != marked), assignment[:n]):
        outer[slot] = tag
    left, right = tuple(outer[:marked]), tuple(outer[marked + 1:])
    inner = assignment[n:]
    hard, other = (B, A) if placement == 0 else (A, B)
    ans = ZERO
    for mask in range(1 << len(left)):
        sel = tuple(x for i, x in enumerate(left) if mask >> i & 1)
        rest = tuple(x for i, x in enumerate(left) if not mask >> i & 1)
        pair = (other, Z) if side == 0 else (Z, other)
        word = tuple(reversed(sel)) + (hard,) + rest + tuple(reversed(inner)) + pair + tuple(reversed(right))
        ans += (-1) ** (marked + len(sel)) * _cyclic(word, ti) * _cyclic(word, tj) / 3
    return ans


@lru_cache(None)
def _soft_weights(m, q, marked, placement, p):
    """the output-label assignments with a non-zero soft word weight, with both weights (label independent)"""
    out = []
    for assignment in permutations(range(3, m + 3)):
        wl = _soft_word_weight(m, q, marked, assignment, placement, 0, p)
        wr = _soft_word_weight(m, q, marked, assignment, placement, 1, p)
        if wl or wr:
            out.append((assignment, wl, wr))
    return tuple(out)


@lru_cache(None)
def _forcing(t, r, eps, imodes, jmodes):
    m, p = len(imodes) + len(jmodes), len(imodes)
    modes = imodes + jmodes
    v = _sub(r, eps)
    ans = ZERO
    for placement, hard, inner in ((0, v, t), (1, t, v)):          # gauge - matter wheel: triple-f sum
        split_total = _sub(_add(eps, inner), ONE)
        if min(split_total) < 0:
            continue
        for q in range(m):
            s = m - 1 - q
            for marked in range(q + 1):
                for assignment, wl, wr in _soft_weights(m, q, marked, placement, p):
                    g = [None] * (q + 1)
                    for slot, tag in zip((i for i in range(q + 1) if i != marked), assignment[:q]):
                        g[slot] = modes[tag - 3]
                    inner_modes = tuple(modes[tag - 3] for tag in assignment[q:])
                    inner_total = _add(_msum(inner_modes), (s, s))
                    for ell, k in _pairs(split_total):
                        gm = _sub(inner_total, k)
                        if min(gm) < 0:
                            continue
                        g[marked] = gm
                        fq = _f(q, hard, ell, tuple(g))
                        if not fq:
                            continue
                        fs = _f(s, k, gm, inner_modes)
                        if not fs:
                            continue
                        ans -= fq * fs * (_f(1, eps, inner, (ell, k)) * wl + _f(1, eps, inner, (k, ell)) * wr)
    if len(jmodes) == 1:                                            # axion: the h_1 j insertion
        k = jmodes[0]
        ell = _sub(_sub(r, ONE), k)
        if min(ell) >= 0:
            fac = -_f(1, eps, v, (ell, k)) + (sum(k) + 1) * _f(1, eps, v, (k, ell))
            ans += -fac * _j_word(ell, t, imodes) / 3
    return ans


def _soft_supported(t, r, imodes, jmodes):
    m = len(imodes) + len(jmodes)
    return (bool(imodes) and bool(jmodes) and min(t + r) >= 0 and min(sum(t), sum(r)) >= m
            and all(min(k) >= 0 for k in imodes + jmodes) and _msum(imodes + jmodes) == _sub(_add(t, r), (m, m)))


def _lowering(r, first):
    return (1, 0) if (first if r[first] else 1 - first) == 0 else (0, 1)


def _transitions(t, r, imodes, jmodes, first):
    eps = _lowering(r, first)
    v = _sub(r, eps)
    head = jmodes[-1]
    edges = [(v, jmodes[:-1] + (_sub(head, eps),), Fraction(1))]
    if len(jmodes) >= 2:
        anchor = jmodes[0]
        la, lh = _sub(_sub(r, ONE), anchor), _sub(_sub(r, ONE), head)
        if min(la) >= 0:
            edges.append((la, jmodes[1:], -_f(1, eps, v, (la, anchor))))
        if min(lh) >= 0:
            edges.append((lh, jmodes[:-1], -_f(1, eps, v, (head, lh))))
        pen = jmodes[-2]
        merged = _add(_sub(_add(pen, head), eps), ONE)
        if min(merged) >= 0:
            edges.append((v, jmodes[:-2] + (merged,), -_f(1, merged, eps, (pen, head))))
    return tuple((rr, jj, w) for rr, jj, w in edges if w and _soft_supported(t, rr, imodes, jj))


@lru_cache(None)
def _p_word(t, r, imodes, jmodes, first=0):
    """P scalar from the finite soft-current path sum (valid on and off resonance).  On resonance
    this is (5.13) of the reference: _forcing is the source (5.11) (its axion term vanishes there),
    _transitions are the steps (5.12) with the unit-weight translation as a step of its own."""
    if not _soft_supported(t, r, imodes, jmodes):
        return ZERO
    level = {(r, jmodes): Fraction(1)}
    ans = ZERO
    for _ in range(sum(r) - len(imodes)):
        nxt = {}
        for (rr, jj), c in level.items():
            ans += c * _forcing(t, rr, _lowering(rr, first), imodes, jj)
            for r2, j2, w in _transitions(t, rr, imodes, jj, first):
                nxt[(r2, j2)] = nxt.get((r2, j2), ZERO) + c * w
        level = {k: v for k, v in nxt.items() if v}
        if not level:
            break
    assert not level, "soft path did not terminate within the stated bound"
    return ans


# ------------------------------------------------------------- products: public
def p_P(m, p, t, r, ks, lower_first=0):
    """p_p^(m)_{(t,r)}(k_1..k_m): double-pole scalar of lam^2 P_p, 1 <= p < m."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    val = _p_direct(m, t, r, ks, _p_forest(m, p))
    if val is not None:
        return Fraction((-1) ** m, p * (m - p)) * val
    return _p_word(t, r, ks[:p], ks[p:], lower_first) / (p * (m - p))


def q_Q(m, p, t, r, ks):
    """q_p^(m)_{(t,r)}(k_1..k_m): double-pole scalar of lam^2 Q_p, 0 <= p <= m - 2."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    return sum(_gaps(m, t, r, ks, _q_forest(m, p), 0), ZERO) / ((m - p) * (m - p - 1))


def _p_marked(m, p, t, r, ks, mark, first):
    forest = _p_forest(m, p)
    regular = _p_direct(m, t, r, ks, forest)
    if regular is None:
        comps = [tuple(ks[tag - 3] for tag in (right,) + tuple(reversed(middle))) for _, right, middle in forest]
        regular = (-1) ** m * _p_word(t, r, comps[0], comps[1], first)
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


def c_P(m, p, t, r, ks, i, lower_first=0):
    """c_P^(m)[p][i]: simple-pole scalar of lam^2 P_p^{D[i]}; k_1 is the dJt label."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    return _p_marked(m, p, t, r, _relocate(ks, i), i, lower_first)


def c_Q(m, p, t, r, ks, i):
    """c_Q^(m)[p][i]: simple-pole scalar of lam^2 Q_p^{D[i]}; k_1 is the dJt label."""
    ks = tuple(ks)
    if not supported(m, t, r, ks):
        return ZERO
    return _q_marked(m, p, t, r, _relocate(ks, i), i)


def coefficients(m, t, r, ks, lower_first=0):
    """All scalars of both poles at (m, t, r, k_1..k_m); see the module docstring.

    For 'C', k_1 is the label of the differentiated Jt.  lower_first (0 or 1) selects the soft
    lowering direction used at resonant P; the result does not depend on it if the theory is
    consistent."""
    t, r, ks = tuple(t), tuple(r), tuple(tuple(k) for k in ks)
    if m < 1 or len(ks) != m:
        raise ValueError("m >= 1 and exactly m output labels are required")
    if lower_first not in (0, 1):
        raise ValueError("lower_first must be 0 or 1")
    return _coefficients(m, t, r, ks, lower_first)


@lru_cache(None)
def _coefficients(m, t, r, ks, lower_first):
    R = range(1, m + 1)
    return {
        'B': {'K': b_K(m, t, r, ks),
              'P': {p: p_P(m, p, t, r, ks, lower_first) for p in range(1, m)},
              'Q': {p: q_Q(m, p, t, r, ks) for p in range(m - 1)}},
        'C': {'K': {i: c_K(m, t, r, ks, i) for i in R},
              'P': {p: {i: c_P(m, p, t, r, ks, i, lower_first) for i in R} for p in range(1, m)},
              'Q': {p: {i: c_Q(m, p, t, r, ks, i) for i in R} for p in range(m - 1)}},
    }


# ------------------------------------------------------- assembly for a given algebra
def operators(g, nu, lam_sq, m, t, r, a, b, lower_first=0):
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
        s = _coefficients(m, t, r, ks, lower_first)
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
