"""Sections 5.3 and 5.5 of the formula reference against the package.

The product scalars b_{1,p}, b_{2,p}, c_{1,p;s}, c_{2,p;s} are transcribed here from the reference
(docs/coefficients/closed_form_coefficients_reference.pdf), independently of assoc/kpq.py, and
compared with api.kpq:

    b_{2,p} (5.8)          from f f sums with the two weights omega (5.6) and rho (5.7)
    b_{1,p} (5.9)          a product of two j's
    c_{1,p;s} (5.13)       c_{2,p;s} (5.15), (5.16)

Units: a reference product scalar X (order u^(m-1), multiplying lam-hat^2) is -3 times the
package's scalar; the package's C entries are the reference's c at the relocated labels k^[s].

    PYTHONPATH=. python3 research/checks/reference_products.py [MAX_M]      (default 4)
"""
import sys
import time
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations, permutations
from math import comb, factorial

from assoc import api
from assoc.fcoeff import f as _f
from reference_formulas import j_ref

E1, E2, ONE = (1, 0), (0, 1), (1, 1)
add = lambda x, y: (x[0] + y[0], x[1] + y[1])
sub = lambda x, y: (x[0] - y[0], x[1] - y[1])
mul = lambda n, x: (n * x[0], n * x[1])
beta = lambda k: k[0] + k[1]
ok = lambda *ks: all(min(k) >= 0 for k in ks)
msum = lambda ks: (sum(k[0] for k in ks), sum(k[1] for k in ks))
A, B, Z = 'A', 'B', 'Z'


def f(n, t, r, ks):
    """physical f^(n)_{(t,r)}(ks) in units u^n: zero off support"""
    if not ok(t, r, *ks) or len(ks) != n + 1:
        return Fr(0)
    return _f(n, t, r, tuple(ks))


def pairs(total):
    return [((a, b), (total[0] - a, total[1] - b)) for a in range(total[0] + 1) for b in range(total[1] + 1)]


def subsets(seq):
    idx = range(len(seq))
    for n in range(len(seq) + 1):
        for S in combinations(idx, n):
            yield [seq[i] for i in S], [seq[i] for i in idx if i not in S]


# ------------------------------------------------------------------ the two weights
def rotated(W, U, extra=()):
    w = [x for x in W if x in U or x in extra]
    i = w.index(U[0])
    return w[i:] + w[:i]


def descents(W, U, alpha=None):
    """D_{U,alpha}(W): how often u_{j+1} occurs before u_j, 1 <= j < alpha (default alpha = |U| - 1)"""
    w = rotated(W, U)
    pos = {x: i for i, x in enumerate(w)}
    alpha = len(U) - 1 if alpha is None else alpha
    return sum(1 for j in range(1, alpha) if pos[U[j + 1]] < pos[U[j]])


def omega(W, U, V):                                             # (5.6)
    DU, DV = descents(W, U), descents(W, V)
    return Fr((-1) ** (DU + DV) * factorial(DU) * factorial(len(U) - 2 - DU) * factorial(DV) * factorial(len(V) - 2 - DV),
              factorial(len(U) - 1) * factorial(len(V) - 1))


def rho(W0, Wp, Wm, U, alpha):                                  # (5.7)
    if alpha == 0:
        return Fr(0)
    tot = Fr(2 * descents(W0, U, alpha))
    for W in (Wp, Wm):
        w = rotated(W, U, (Z,))
        tot += w.index(Z) < w.index(U[alpha])
    return tot - Fr(2 * alpha * (descents(W0, U) + 1), len(U))


@lru_cache(None)
def weights(m, U, V):
    """For every contraction (n, d, a, pi): the signed sums over S, T of omega, omega rho_U(alpha)
    and omega rho_V(alpha).  Label independent."""
    out = []
    for n in range(1, m + 1):
        for d in range(1, n + 1):
            for a in range(n - d + 1):
                for pi in permutations(range(1, m + 1)):
                    L, M, H, Y = list(pi[:a]), list(pi[a:a + d - 1]), list(pi[a + d - 1:n - 1]), list(pi[n - 1:])
                    w0 = Fr(0)
                    wU = [Fr(0)] * len(U)
                    wV = [Fr(0)] * len(V)
                    for LS, LSc in subsets(L):
                        for HT, HTc in subsets(H):
                            head = LS[::-1] + [A] + LSc
                            tail = HT + [B] + HTc[::-1] + M[::-1]
                            W0 = head + Y[::-1] + tail
                            Wp = head + [Z] + Y[::-1] + tail
                            Wm = head + Y[::-1] + [Z] + tail
                            sg = (-1) ** (a + 1 + len(LS) + len(HT))
                            om = sg * omega(W0, U, V)
                            w0 += om
                            for al in range(1, len(U)):
                                wU[al] += om * rho(W0, Wp, Wm, U, al)
                            for al in range(1, len(V)):
                                wV[al] += om * rho(W0, Wp, Wm, V, al)
                    if w0 or any(wU) or any(wV):
                        out.append((n, d, a, pi, w0, tuple(wU), tuple(wV)))
    return out


@lru_cache(None)
def ff(m, n, d, a, pi, t, r, ks):
    """(sum over x, y of f f,  the same with beta(y) - beta(x)) for one contraction"""
    kk = lambda seq: tuple(ks[i - 1] for i in seq)
    inner = kk(pi[n - 1:])
    g0 = g1 = Fr(0)
    for x, y in pairs(add(mul(m - n, ONE), msum(inner))):
        v = f(n, t, r, kk(pi[:a]) + (x,) + kk(pi[a:a + d - 1]) + (y,) + kk(pi[a + d - 1:n - 1]))
        if v:
            v *= f(m - n, y, x, inner)
            g0 += v
            g1 += (beta(y) - beta(x)) * v
    return g0, g1


def lists1(m, p):
    return (A,) + tuple(range(p, 0, -1)), (B,) + tuple(range(m, p, -1))


def lists2(m, p):
    return (A,) + tuple(range(1, p + 1)) + (B,), tuple(range(p + 1, m + 1))


def regular(m, t, r, ks, U, V, bracket):
    """sum over contractions of [bracket(w0, wU, wV) G0 + contact coefficient * G1]"""
    tot = Fr(0)
    for n, d, a, pi, w0, wU, wV in weights(m, U, V):
        g0, g1 = ff(m, n, d, a, pi, t, r, ks)
        if g0 or g1:
            c0, c1 = bracket(w0, wU, wV)
            tot += c0 * g0 + c1 * g1
    return tot


def b2(m, p, t, r, ks):                                         # (5.8)
    U, V = lists2(m, p)
    return -Fr((-1) ** m, (m - p) * (m - p - 1)) * regular(m, t, r, ks, U, V, lambda w0, wU, wV: (wU[p + 1], 0))


def b1(m, p, t, r, ks):                                         # (5.9)
    head, tail = ks[:p], ks[p:]
    total = add(msum(head), mul(p, ONE))                        # l + v
    tot = Fr(0)
    for l0 in range(min(t[0], total[0]) + 1):
        for l1 in range(min(t[1], total[1]) + 1):
            l = (l0, l1)
            v = sub(total, l)
            tl, rv = sub(t, l), sub(r, v)
            if not ok(rv) or beta(v) == 0 or beta(tl) == 0:      # there is no E[0,0]
                continue
            w = Fr(comb(t[0], l[0]) * comb(t[1], l[1]), comb(beta(t), beta(l))) \
                * Fr(comb(r[0], v[0]) * comb(r[1], v[1]), comb(beta(r), beta(v)))
            tot += w * j_ref(p - 1, v, l, head) * j_ref(m - p - 1, tl, rv, tail)
    return tot


def c1(m, p, s, t, r, ks):                                      # (5.13)
    U, V = lists1(m, p)
    pick = (lambda w0, wU, wV: (wU[p - s + 1], 0)) if s <= p else (lambda w0, wU, wV: (wV[m - s + 1], 0))
    return (b1(m, p, t, r, ks) if s <= p else 0) + regular(m, t, r, ks, U, V, pick) / (p * (m - p))


def c2(m, p, s, t, r, ks):
    U, V = lists2(m, p)
    pre = Fr((-1) ** m, (m - p) * (m - p - 1))
    if s <= p:                                                  # (5.15)
        return pre * regular(m, t, r, ks, U, V, lambda w0, wU, wV: (wU[s] - wU[p + 1], 0))
    w = [beta(k) + 2 for k in ks]                               # (5.16)
    Wp = sum(w[p:])
    def bracket(w0, wU, wV):
        c0 = Wp * (wV[s - p - 1] if s - p - 1 else 0)
        c0 -= sum(w[al - 1] * wU[al] for al in range(1, p + 1))
        c0 -= sum(w[al - 1] * wV[al - p - 1] for al in range(p + 2, m + 1))
        c0 -= (beta(t) - sum(w[:p])) * wU[p + 1]
        return c0, -w0
    return pre / Wp * regular(m, t, r, ks, U, V, bracket)


# ------------------------------------------------------------------ comparison
def relocate(ks, s):
    return ks[1:s] + (ks[0],) + ks[s:]


def main():
    max_m = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    levels = {2: [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)], 3: [(3, 3), (3, 4), (4, 4), (4, 5)], 4: [(4, 4), (4, 5)], 5: [(5, 5)]}
    bad = 0
    for m in range(2, max_m + 1):
        count = {'b2': 0, 'b1': 0, 'c1': 0, 'c2': 0}
        wrong = dict.fromkeys(count, 0)
        for T in levels[m]:
            for t, r in api.compositions(T, 2):
                if beta(t) < m or beta(r) < m:
                    continue
                for ks in api.support('kpq', m, t, r):
                    got = api.kpq(m, t, r, ks)
                    for p in range(m - 1):
                        count['b2'] += 1
                        wrong['b2'] += b2(m, p, t, r, ks) != -3 * got['B']['Q'][p]
                    for p in range(1, m):
                        count['b1'] += 1
                        wrong['b1'] += b1(m, p, t, r, ks) != -3 * got['B']['P'][p]
                    for s in range(1, m + 1):
                        rel = relocate(ks, s)
                        for p in range(1, m):
                            count['c1'] += 1
                            wrong['c1'] += c1(m, p, s, t, r, rel) != -3 * got['C']['P'][p][s]
                        for p in range(m - 1):
                            count['c2'] += 1
                            wrong['c2'] += c2(m, p, s, t, r, rel) != -3 * got['C']['Q'][p][s]
            print(f"  m = {m}, total {T} done  [{time.time()-t0:.0f}s]", flush=True)
        for key in count:
            print(f"m = {m}  {key}: {count[key]} comparisons, "
                  f"{'all equal' if not wrong[key] else str(wrong[key]) + ' DIFFER'}", flush=True)
            bad += wrong[key]
    Zr = (0, 0)
    v = b1(3, 1, (4, 0), (0, 4), (Zr, E1, E2)) - b1(3, 1, (4, 0), (0, 4), (Zr, E2, E1))
    print(f"b_(1,1)^(3)_((4,0),(0,4)): (0,(1,0),(0,1)) minus (0,(0,1),(1,0)) = {v} u^2 (reference: -1/2)")
    bad += v != Fr(-1, 2)
    wex = weights(3, (A, 1, B), (2, 3))
    ex = [(w0, wU) for n, d, a, pi, w0, wU, wV in wex if (n, d, a, pi) == (2, 1, 1, (1, 3, 2))]
    print(f"three-loop example: omega = {omega([A,1,2,3,B], (A,1,B), (2,3))}, rho_U(1), rho_U(2), rho_V(1) = "
          f"{rho([A,1,2,3,B],[A,1,Z,2,3,B],[A,1,2,3,Z,B],(A,1,B),1)}, {rho([A,1,2,3,B],[A,1,Z,2,3,B],[A,1,2,3,Z,B],(A,1,B),2)}, "
          f"{rho([A,1,2,3,B],[A,1,Z,2,3,B],[A,1,2,3,Z,B],(2,3),1)}   (reference: 1/2, -2/3, 2/3, -1)")
    print(("PASS" if not bad else f"FAIL ({bad})") + f"  [{time.time()-t0:.0f}s]")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
