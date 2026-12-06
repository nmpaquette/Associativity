"""Higher-loop scan of compatibility identities behind the K, P, Q formulas.

The K, P, Q scalars of assoc/kpq.py are determined by a subset of the associativity equations.
Their derivation relies on identities that are not all proved at every loop order (see
docs/status.md).  This script tests them, and two operator-level necessary conditions, exactly, at
chosen loop orders and labels:

  ward    chain conformal (Ward) identity at general labels:
              sum_i (beta(k_i) + 2) gamma_i - beta(t) b_K = a_K^conf
          a_K^conf is built here as the quadratic-trace analogue of the product contact; the same
          construction's sources reproduce b_K and every gamma_i (checked first), which fixes its
          normalisation.
  soft    P sector: the resonant Ward numerator vanishes; off resonance the soft-path value equals
          the Ward quotient; both soft lowering choices agree.
  skew    operator skew-symmetry of the assembled poles:  B_ba(r,t) = B_ab(t,r),
          C_ba(r,t) = -C_ab(t,r) + d B_ab(t,r)          (all three tensor families together)
  cov     fibre-SL(2) covariance of the assembled poles under D+ and D-.
  rec     formula = direct recursion (assoc/determine.py) at the given level.

    PYTHONPATH=. python3 research/checks/consistency_scan.py ward:3:3,1:1,3 soft:4:4,1:0,4 skew:sl:2:3:3:3,1:1,3 ...
    (theory fields for skew/cov/rec:  family:N:nf:m:t:r[:pairs])
"""
import random
import sys
import time
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import permutations

from assoc import kpq
from assoc.fcoeff import compositions

A, B, Z = kpq.A, kpq.B, kpq.Z
_f = kpq._f


# ----------------------------------------------------------------- term-by-term contractions
# One f^(n) f^(m-n) contraction with an extra current Z inserted, written out diagram by diagram.
# The package sums these in closed form (the weights omega, rho of the reference); the identities
# below are statements about the individual diagrams, so they are rebuilt here.
@lru_cache(None)
def _wheel_words(m, n, p, j, assignment):
    """Signed cyclic colour words of the contraction of slots p, j of f^(n) with f^(m-n)."""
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
def _diagram_sum(m, n, p, j, assignment, t, r, ks, beta_weight=False):
    """sum over the contracted labels x + y of f^(n)(.., x, .., y, ..) f^(m-n)_{(y,x)}(inner),
    optionally weighted with beta(x)."""
    q = m - n
    outer = [None] * (n + 1)
    for slot, lab in zip((s for s in range(n + 1) if s not in (p, j)), assignment[:n - 1]):
        outer[slot] = ks[lab - 3]
    inner = tuple(ks[x - 3] for x in assignment[n - 1:])
    ans = Fr(0)
    for x, y in kpq._pairs(kpq._add(kpq._msum(inner), (q, q))):
        outer[p], outer[j] = x, y
        fo = _f(n, t, r, tuple(outer))
        if fo:
            ans += (sum(x) if beta_weight else 1) * fo * _f(q, y, x, inner)
    return ans


# ----------------------------------------------------------------- chain Ward identity
@lru_cache(None)
def _kweight(word, target):
    """coefficient of nu x (chain with labels `target`) in the quadratic part of Tr(word)"""
    if set(word) != set(target):
        return Fr(0)
    return (-1) ** (len(word) + 1) * kpq._cyclic(word, target)


@lru_cache(None)
def _ksource_weight(m, n, p, j, asg, s):
    outs = tuple(range(3, m + 3))
    target = (A,) + outs[:s] + (Z,) + outs[s:] + (B,)
    return -sum((sg * _kweight(w, target) for w, sg in _wheel_words(m, n, p, j, asg)), Fr(0))


@lru_cache(None)
def _kcontact_weight(m, n, p, j, asg):
    target = (A,) + tuple(range(3, m + 3)) + (B,)
    o = 1 if p > j else -1
    return sum((o * sg * _kweight(tuple(x for x in w if x != Z), target)
                for w, sg in _wheel_words(m, n, p, j, asg)), Fr(0))


def _coord(m, t, r, ks, wfun, beta):
    ans = Fr(0)
    for n in range(1, m + 1):
        for p, j in permutations(range(n + 1), 2):
            for asg in permutations(range(3, m + 3)):
                w = wfun(m, n, p, j, asg)
                if w:
                    ans += w * _diagram_sum(m, n, p, j, asg, t, r, ks, beta)
    return ans


def ward(m, t, r, check_sources=True):
    n = nz = 0
    for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):
        b = kpq.b_K(m, t, r, ks)
        g = [kpq._chain_marked(m, t, r, ks, i) for i in range(1, m + 1)]
        if check_sources:
            rho = [_coord(m, t, r, ks, lambda *a, s=s: _ksource_weight(*a, s), False) for s in range(m + 1)]
            assert sum(rho, Fr(0)) == b and [sum(rho[i:], Fr(0)) for i in range(1, m + 1)] == g, ("source", ks)
        lhs = sum(((sum(k) + 2) * gi for k, gi in zip(ks, g)), Fr(0)) - sum(t) * b
        a = _coord(m, t, r, ks, _kcontact_weight, True)
        assert lhs == a, ("Ward identity fails", m, t, r, ks, lhs, a)
        n += 1
        nz += a != 0
    return f"{n} label sets, contact non-zero in {nz}"


# --------------------------------------------------------------------- P sector
def soft(m, t, r):
    tot = res = 0
    for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):
        for p in range(1, m):
            direct = kpq._p_direct(m, t, r, ks, kpq._p_forest(m, p))      # raises if a resonant numerator is non-zero
            paths = [kpq._p_word(t, r, ks[:p], ks[p:], first) / (p * (m - p)) for first in (0, 1)]
            assert paths[0] == paths[1], ("soft choices differ", m, p, t, r, ks, paths)
            tot += 1
            if direct is None:
                res += 1
            else:
                assert Fr((-1) ** m, p * (m - p)) * direct == paths[0], ("soft path != Ward quotient", m, p, t, r, ks)
        assert kpq.coefficients(m, t, r, ks, 0) == kpq.coefficients(m, t, r, ks, 1)
    return f"{tot} P scalars, {res} resonant"


# ------------------------------------------------------------- operator level
def _theory(fam, N, nf):
    from assoc.theory import Theory
    return Theory(int(N), nf=int(nf), family=fam)


def _pairs(T, k):
    d = T.g.dim
    ps = [(a, b) for a in range(d) for b in range(d)]
    return ps if not k or int(k) >= len(ps) else random.Random(11).sample(ps, int(k))


def _poles(T, m, t, r, a, b):
    return kpq.operators(T.g, T.nu, T.lam_sq, m, t, r, a, b)


def _deriv(el):
    out = {}
    for mono, v in el.items():
        for i, (g, n) in enumerate(mono):
            k = tuple(sorted(mono[:i] + ((g, n + 1),) + mono[i + 1:]))
            out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v}


def _comb(*terms):
    out = {}
    for c, el in terms:
        for k, v in el.items():
            out[k] = out.get(k, 0) + c * v
    return {k: v for k, v in out.items() if v}


def skew(T, m, t, r, pairs):
    n = 0
    for a, b in pairs:
        X, Y = _poles(T, m, t, r, a, b), _poles(T, m, r, t, b, a)
        assert Y[2] == X[2], ("double-pole skew", a, b)
        assert Y[1] == _comb((-1, X[1]), (1, _deriv(X[2]))), ("simple-pole skew", a, b)
        n += len(X[1]) + len(X[2])
    return f"{n} operator coefficients"


def _D(el, up):
    """D+ (up=True): X[k1,k2] -> k2 X[k1+1,k2-1];  D-: k1 X[k1-1,k2+1]; a derivation."""
    out = {}
    for mono, v in el.items():
        for i, ((typ, d, k), n) in enumerate(mono):
            c = k[1] if up else k[0]
            if not c:
                continue
            k2 = (k[0] + 1, k[1] - 1) if up else (k[0] - 1, k[1] + 1)
            key = tuple(sorted(mono[:i] + (((typ, d, k2), n),) + mono[i + 1:]))
            out[key] = out.get(key, 0) + c * v
    return {k: v for k, v in out.items() if v}


def cov(T, m, t, r, pairs):
    n = 0
    for up in (True, False):
        c_t, t2 = (t[1], (t[0] + 1, t[1] - 1)) if up else (t[0], (t[0] - 1, t[1] + 1))
        c_r, r2 = (r[1], (r[0] + 1, r[1] - 1)) if up else (r[0], (r[0] - 1, r[1] + 1))
        for a, b in pairs:
            X = _poles(T, m, t, r, a, b)
            X1 = _poles(T, m, t2, r, a, b) if c_t else {1: {}, 2: {}}
            X2 = _poles(T, m, t, r2, a, b) if c_r else {1: {}, 2: {}}
            for pole in (1, 2):
                assert _D(X[pole], up) == _comb((c_t, X1[pole]), (c_r, X2[pole])), ("covariance", up, pole, a, b)
                n += len(X[pole])
    return f"{n} operator coefficients, D+ and D-"


def rec(T, m, t, r, pairs):
    n = 0
    for a, b in pairs:
        F, R = T.poles(m, t, r, a, b, route='formula'), T.poles(m, t, r, a, b, route='recursion')
        assert F == R, ("formula != recursion", a, b)
        n += len(F[1]) + len(F[2])
    return f"{n} operator coefficients"


def _lab(s):
    return tuple(int(x) for x in s.split(','))


def run(case):
    f = case.split(':')
    t0 = time.time()
    try:
        if f[0] in ('ward', 'soft'):
            msg = {'ward': ward, 'soft': soft}[f[0]](int(f[1]), _lab(f[2]), _lab(f[3]))
        else:
            T = _theory(f[1], f[2], f[3])
            msg = {'skew': skew, 'cov': cov, 'rec': rec}[f[0]](T, int(f[4]), _lab(f[5]), _lab(f[6]),
                                                             _pairs(T, f[7] if len(f) > 7 else None))
        ok = True
    except (AssertionError, ValueError) as e:
        ok, msg = False, repr(e)[:300]
    print(f"{'ok  ' if ok else 'FAIL'} {case:28s} {msg}; {time.time() - t0:.0f}s", flush=True)
    return ok


if __name__ == '__main__':
    results = [run(c) for c in sys.argv[1:]]
    print(f"{sum(results)} of {len(results)} checks pass")
    sys.exit(0 if all(results) else 1)
