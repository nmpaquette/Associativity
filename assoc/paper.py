"""The chiral algebra of arXiv:2412.17168 as input for the general engine (assoc/ope.py).

``Paper(g, N)`` is the algebra for the gauge algebra g through order hbar^N: it hands the engine
the OPE of any two generators, and the engine can then test or solve the Jacobi identities.

Generators (gauge sector):  ('J', a, t), ('Jt', a, t), ('E', t), ('F', t),  t = (t1, t2).
(assoc/matter.py adds the matter fields.)

Rescaling.  We use  E := lam-hat sqrt(hbar) E_paper,  F := lam-hat sqrt(hbar) F_paper  and
measure hbar in units of u = 1/(16 pi^2).  Then every OPE coefficient is rational, with
    lam2 := lam-hat^2 hbar / u = -lambda^2/3 ,
and every term has a definite integer order n (power of hbar):

    J J  : tree level at n = 0;  a, b, c, i, g, h at n = m
    Jt J : f^(m) at n = m  (tree level is m = 0)
    E J  : lam2 * j^(m) at n = m + 1   (tree level is m = 0)
    F J  : tree level at n = 1;  lam2 * (k, l)^(m) at n = m + 1

Here b and c are the complete double and simple poles (the paper's b + lam-hat^2 d and
c + lam-hat^2 e).  Engine weights are twice the hbar weight: J, E, F -> 0, Jt -> 2, so order
n corresponds to weight 2n.

Each loop coefficient is either taken from its formula ("formula") or left unknown ("free") on
a basis of invariant tensors, so that associativity can be solved for it; see ``mode``.
"""

from fractions import Fraction
from itertools import product

from .algebra import trace_basis
from .coeffs import beta, beta_j_coefficient, i_coefficient
from .linsolve import solve
from .fcoeff import add, compositions, f, nonneg, sub
from .ope import ONE, OPEAlgebra

RANK = {'J': 0, 'F': 1, 'E': 2, 'Jt': 9}
WEIGHT = {'J': 0, 'F': 0, 'E': 0, 'Jt': 2}


def independent(tensors):
    """Drop linearly dependent members of a list of (label, {idx: [(ds, val)]})."""
    rows = {}
    for i, (_, ten) in enumerate(tensors):
        for ab, lst in ten.items():
            for ds, v in lst:
                rows.setdefault((ab, ds), {})[("x", i)] = v
    _, free, _ = solve(list(rows.values()))
    dep = {k[1] for k in free}
    return [b for i, b in enumerate(tensors) if i not in dep]


# How each coefficient enters: 'formula' = its formula (assoc/fcoeff.py, assoc/coeffs.py, and
# the f-linear expressions written out below); 'free' = unknown at the top order N, on a basis
# of invariant tensors.  b and c at order N are always unknown here (or left out, with a
# bc_provider); 'i' also accepts 'freeall' = unknown at every order.
DEFAULT_MODE = {'f': 'formula', 'a': 'formula', 'i': 'formula', 'j': 'formula',
                'g': 'formula', 'h': 'formula', 'k': 'formula', 'l': 'formula'}


def slot_insert(seq, p, x):
    return seq[:p] + (x,) + seq[p:]


class Paper:
    def __init__(self, g, order, mode=None, known=None, lam2=None, bc_provider=None):
        """order: highest hbar order included.  Coefficients in mode 'free' are unknown at
        exactly that order and must be supplied through ``known`` (a dict ukey -> value)
        at lower orders (missing entries are taken to be zero)."""
        self.g = g
        self.N = order
        self.mode = dict(DEFAULT_MODE, **(mode or {}))
        for name, how in self.mode.items():
            if name not in DEFAULT_MODE or how not in ('formula', 'free') + (('freeall',) if name == 'i' else ()):
                raise ValueError(f"mode[{name!r}] = {how!r}: use 'formula' or 'free'")
        self.known = known or {}
        if lam2 is None and g.lam2 is None:
            raise ValueError(f"{g.name} has no axion-only anomaly cancellation; pass lam2 "
                             "(= lam-hat^2 hbar/u = -lambda_{g,R}^2/3) for the matter content used")
        self.lam2 = -g.lam2 / 3 if lam2 is None else Fraction(lam2)
        self.colour = g.CA    # = 2 h^vee for sl(N); in general C_A as defined in algebra.py for the chosen K;
        self._colour_doc = 2 * g.hvee      # one-loop colour factor of b, c; 2 h^vee - T(R) with matter
        # bc_provider(n, t, r, a, b) -> {1: element, 2: element}: the order-n Jt-only simple and
        # double poles of J_a[t] J_b[r] for 2 <= n < N; with a provider the order-N b, c are left out
        # altogether (assoc/determine.py adds them by hand).
        self.bc_provider = bc_provider
        self._b2, self._b1 = {}, {}
        self.alg = OPEAlgebra(self.table, weight=lambda x: WEIGHT[x[0]], rank=lambda x: RANK[x[0]])

    # ------------------------------------------------------------ tensor bases
    def basis2(self, n):
        """Invariant tensors T^{d_1..d_n}_{ab}: list of (label, {(a,b): [(ds, val)]})."""
        if n not in self._b2:
            if n == 0:
                self._b2[n] = [("K", {ab: lst for ab, lst in self.g.chain(0).items()})]
            else:
                self._b2[n] = independent(trace_basis(self.g, n))
        return self._b2[n]

    def basis1(self, n):
        """Invariant tensors T^{d_1..d_n}_{b} (n >= 1): index a of basis2(n-1) raised."""
        if n not in self._b1:
            out = []
            for lab, ten in self.basis2(n - 1):
                acc = {}
                for (a, b), lst in ten.items():
                    for ds, v in lst:
                        for d1 in range(self.g.dim):
                            kv = self.g.Kup[d1][a]
                            if kv != 0:
                                key = (b, (d1,) + ds)
                                acc[key] = acc.get(key, 0) + kv * v
                t1 = {}
                for (b, ds), v in acc.items():
                    if v != 0:
                        t1.setdefault(b, []).append((ds, v))
                out.append((lab, t1))
            self._b1[n] = independent(out)
        return self._b1[n]

    # ----------------------------------------------------------------- helpers
    def _put(self, el, letters, coef, ukey=None):
        if coef == 0:
            return
        key = (self.alg.sort(letters), ukey)
        nv = el.get(key, 0) + coef
        if nv == 0:
            el.pop(key, None)
        else:
            el[key] = nv

    def _free(self, el, n, ukey, letters, tv):
        """An unknown coefficient: free at order N, looked up in ``known`` below."""
        if n == self.N:
            self._put(el, letters, tv, ukey)
        else:
            val = self.known.get(ukey, 0)
            if val != 0:
                self._put(el, letters, tv * val)

    @staticmethod
    def Jt(d, k, n=0):
        return (('Jt', d, k), n)

    # ------------------------------------------------------------------ tables
    def table(self, g1, g2):
        pair = (g1[0], g2[0])
        if pair == ('J', 'J'):
            return self._JJ(g1[1], g1[2], g2[1], g2[2])
        if pair == ('Jt', 'J'):
            return self._JtJ(g1[1], g1[2], g2[1], g2[2])
        if pair == ('E', 'J'):
            return self._EJ(g1[1], g2[1], g2[2])
        if pair == ('F', 'J'):
            return self._FJ(g1[1], g2[1], g2[2])
        return None

    def _JJ(self, a, t, b, r):
        g, Jt = self.g, self.Jt
        p1, p2 = {}, {}
        K = add(t, r)
        Kab = g.Kdn[a][b]
        # ---- tree level
        for d, fv in g.fnz[a][b]:
            self._put(p1, [(('J', d, K), 0)], fv)
        if Kab != 0:
            k1 = sub(K, (1, 1))
            if nonneg(k1):
                self._put(p1, [(('F', k1), 0)], Kab * (r[0] * t[1] - r[1] * t[0]))
            if beta(K) >= 1:
                self._put(p1, [(('E', K), 1)], -Kab * beta(t))
                self._put(p2, [(('E', K), 0)], -Kab * beta(K))
        # ---- loops
        for n in range(1, self.N + 1):
            pn = sub(K, (n, n))
            if not nonneg(pn):
                break
            # a^(n): f with the J output in each slot of the chain
            for Kt in compositions(pn, n + 1):
                fv = f(n, t, r, Kt)
                if fv == 0:
                    continue
                for D, cv in g.chain(n + 1).get((a, b), ()):
                    for p in range(n + 1):
                        letters = [(('J', D[p], Kt[p]), 0)] + [Jt(D[i], Kt[i]) for i in range(n + 1) if i != p]
                        self._put(p1, letters, fv * cv)
            # b^(n) (pole 2) and c^(n) (pole 1, derivative on the first Jt): the complete poles
            if n == 1 and self.N > 1:
                # one loop: b = (t2 r1 - t1 r2)/6 and c = b/2 on the chain K (checked by
                # research/checks/engine_one_loop.py); zero if a label is 0
                if t != (0, 0) and r != (0, 0):
                    b1 = Fraction(t[1] * r[0] - t[0] * r[1], 6)
                    c1 = b1 / 2
                    for D, cv in g.chain(1).get((a, b), ()):
                        self._put(p1, [Jt(D[0], pn, 1)], self.colour * c1 * cv)
                        self._put(p2, [Jt(D[0], pn)], self.colour * b1 * cv)
            elif self.bc_provider is not None:
                if n < self.N:
                    poles = self.bc_provider(n, t, r, a, b)
                    for pole, dst in ((1, p1), (2, p2)):
                        for key, v in poles.get(pole, {}).items():
                            nv = dst.get(key, 0) + v
                            if nv == 0:
                                dst.pop(key, None)
                            else:
                                dst[key] = nv
            else:
                for lab, ten in self.basis2(n):
                    for ds, tv in ten.get((a, b), ()):
                        for ks in compositions(pn, n):
                            self._free(p2, n, ('b', n, t, r, lab, ks), [Jt(ds[i], ks[i]) for i in range(n)], tv)
                            letters = [Jt(ds[0], ks[0], 1)] + [Jt(ds[i], ks[i]) for i in range(1, n)]
                            self._free(p1, n, ('c', n, t, r, lab, ks), letters, tv)
            # i^(n): F[k1] Jt^n, sum k = t + r - n - 1
            pn1 = sub(pn, (1, 1))
            if nonneg(pn1):
                if self.mode['i'] == 'formula':
                    for ks in compositions(pn1, n + 1):
                        iv = i_coefficient(n, t, r, ks)
                        if iv == 0:
                            continue
                        for D, cv in g.chain(n).get((a, b), ()):
                            self._put(p1, [(('F', ks[0]), 0)] + [Jt(D[i], ks[i + 1]) for i in range(n)], iv * cv)
                else:
                    for lab, ten in self.basis2(n):
                        for ds, tv in ten.get((a, b), ()):
                            for ks in compositions(pn1, n + 1):
                                letters = [(('F', ks[0]), 0)] + [Jt(ds[i], ks[i + 1]) for i in range(n)]
                                if self.mode['i'] == 'freeall':     # unknown at every order (it enters
                                    self._put(p1, letters, tv, ('i', n, t, r, lab, ks))   # J J J linearly)
                                else:
                                    self._free(p1, n, ('i', n, t, r, lab, ks), letters, tv)
            # g^(n) (pole 2), h_1, h_2 (pole 1): E[k1] Jt^n, sum k = t + r - n
            if self.mode['g'] == 'formula' and self.mode['h'] == 'formula':
                for ks in compositions(pn, n + 1):
                    k1, rest = ks[0], ks[1:]
                    if beta(k1) == 0:
                        continue
                    # g and h_1: tensor K^{d_2..d_{n+1}}_{ab}, k1 inserted in every slot of f
                    gv = h1v = Fraction(0)
                    part = 0                      # beta(sum_{i<=p}(k_i + 1))
                    for p in range(n + 1):
                        fv = f(n, t, r, slot_insert(rest, p, k1))
                        gv += -beta(k1) * fv
                        h1v += (part - beta(t)) * fv
                        if p < n:
                            part += beta(rest[p]) + 2
                    # h_2: the derived Jt (d_2, k_2) moved to slot q; k1 inserted after it
                    for D, cv in g.chain(n).get((a, b), ()):
                        Jts = [Jt(D[i], rest[i]) for i in range(n)]
                        self._put(p2, [(('E', k1), 0)] + Jts, gv * cv)
                        self._put(p1, [(('E', k1), 1)] + Jts, h1v * cv)
                    for q in range(n):
                        seq = rest[1:q + 1] + (rest[0],) + rest[q + 1:]
                        h2v = sum(-beta(k1) * f(n, t, r, slot_insert(seq, p, k1)) for p in range(q + 1, n + 1))
                        if h2v == 0:
                            continue
                        for D, cv in g.chain(n).get((a, b), ()):
                            # D labels the ordered sequence; the derived letter sits at position q
                            letters = [(('E', k1), 0)] + [Jt(D[i], seq[i], 1 if i == q else 0) for i in range(n)]
                            self._put(p1, letters, h2v * cv)
            else:
                for lab, ten in self.basis2(n):
                    for ds, tv in ten.get((a, b), ()):
                        for ks in compositions(pn, n + 1):
                            if beta(ks[0]) == 0:
                                continue
                            rest = [Jt(ds[i], ks[i + 1]) for i in range(n)]
                            self._free(p2, n, ('g', n, t, r, lab, ks), [(('E', ks[0]), 0)] + rest, tv)
                            self._free(p1, n, ('h1', n, t, r, lab, ks), [(('E', ks[0]), 1)] + rest, tv)
                            rest2 = [Jt(ds[0], ks[1], 1)] + rest[1:]
                            self._free(p1, n, ('h2', n, t, r, lab, ks), [(('E', ks[0]), 0)] + rest2, tv)
        return {1: p1, 2: p2}

    def _JtJ(self, a, t, b, r):
        g, Jt = self.g, self.Jt
        p1 = {}
        K = add(t, r)
        for n in range(0, self.N + 1):
            pn = sub(K, (n, n))
            if not nonneg(pn):
                break
            if self.mode['f'] == 'formula' or n == 0:
                for ks in compositions(pn, n + 1):
                    fv = f(n, t, r, ks)
                    if fv == 0:
                        continue
                    for D, cv in g.chain(n + 1).get((a, b), ()):
                        self._put(p1, [Jt(D[i], ks[i]) for i in range(n + 1)], fv * cv)
            else:
                for lab, ten in self.basis2(n + 1):
                    for ds, tv in ten.get((a, b), ()):
                        for ks in compositions(pn, n + 1):
                            self._free(p1, n, ('f', n, t, r, lab, ks), [Jt(ds[i], ks[i]) for i in range(n + 1)], tv)
        return {1: p1}

    def _EJ(self, t, b, r):
        g, Jt = self.g, self.Jt
        p1 = {}
        if beta(t) == 0:
            return {}
        K = add(t, r)
        for n in range(1, self.N + 1):          # order n  <->  j^(n-1)
            pn = sub(K, (n, n))
            if not nonneg(pn):
                break
            if self.mode['j'] == 'formula' or n == 1:
                for ks in compositions(pn, n):
                    bj = beta_j_coefficient(n - 1, t, r, ks)
                    if bj == 0:
                        continue
                    for D, tv in g.jtensor(n).get(b, ()):
                        self._put(p1, [Jt(D[i], ks[i]) for i in range(n)], self.lam2 * bj * tv / beta(t))
            else:
                for lab, ten in self.basis1(n):
                    for ds, tv in ten.get(b, ()):
                        for ks in compositions(pn, n):
                            self._free(p1, n, ('j', n - 1, t, r, lab, ks),
                                       [Jt(ds[i], ks[i]) for i in range(n)], self.lam2 * tv)
        return {1: p1}

    def _FJ(self, t, b, r):
        Jt = self.Jt
        p1, p2 = {}, {}
        K = add(t, r)
        if self.N >= 1:
            # tree level
            self._put(p1, [Jt(b, K, 1)], -self.lam2)
            self._put(p2, [Jt(b, K)], -self.lam2 * (1 + Fraction(beta(r), beta(t) + 2)))
        for n in range(2, self.N + 1):          # order n  <->  k^(n-1), l^(n-1)
            m = n - 1
            pn = sub(K, (m, m))
            if not nonneg(pn):
                break
            if self.mode['k'] == 'formula' and self.mode['l'] == 'formula':
                for ks in compositions(pn, n):
                    fv = f(m, t, r, ks)
                    if fv == 0:
                        continue
                    kv = -Fraction(beta(ks[0]) + 2, beta(t) + 2) * fv
                    for D, tv in self.g.jtensor(n).get(b, ()):
                        self._put(p2, [Jt(D[i], ks[i]) for i in range(n)], self.lam2 * kv * tv)
                        letters = [Jt(D[0], ks[0], 1)] + [Jt(D[i], ks[i]) for i in range(1, n)]
                        self._put(p1, letters, -self.lam2 * fv * tv)
            else:
                for lab, ten in self.basis1(n):
                    for ds, tv in ten.get(b, ()):
                        for ks in compositions(pn, n):
                            self._free(p2, n, ('k', m, t, r, lab, ks), [Jt(ds[i], ks[i]) for i in range(n)], self.lam2 * tv)
                            letters = [Jt(ds[0], ks[0], 1)] + [Jt(ds[i], ks[i]) for i in range(1, n)]
                            self._free(p1, n, ('l', m, t, r, lab, ks), letters, self.lam2 * tv)
        return {1: p1, 2: p2}

    # ------------------------------------------------------------------ Jacobi
    def gens(self, typ, labels):
        d = range(self.g.dim)
        if typ in ('J', 'Jt'):
            return [(typ, a, t) for t in labels for a in d]
        return [(typ, t) for t in labels if not (typ == 'E' and beta(t) == 0)]

    def equations(self, triples):
        """Jacobi identities at orders <= N for an iterable of generator triples.
        Returns a list of rows {ukey: coef, None: const} (each must vanish)."""
        rows = []
        for A, B, C in triples:
            for pq, el in self.alg.jacobi(A, B, C, 2 * self.N).items():
                by = {}
                for (mono, u), v in el.items():
                    by.setdefault(mono, {})[u] = v
                rows.extend(by.values())
        return rows


# ---------------------------------------------------------------------------------------
# Fibre SL(2) ("Lorentz") covariance.
#
# This is the sl(2)_+ flavour symmetry of paper section 2.5: every tower X[t1,t2], the axion
# towers E and F included, is a representation of highest weight (t1 + t2)/2.  With X[t1,t2] the
# coefficient of v1^t1 v2^t2 (no factorials, as fixed by the tree OPEs (2.12)-(2.15)), the
# raising and lowering generators act by
#     D+ X[t1,t2] = t2 X[t1+1,t2-1],      D- X[t1,t2] = t1 X[t1-1,t2+1]
# on every tower, as derivations of normal-ordered products commuting with d/dz.
# Covariance of the OPE means   D [g h]_q = [Dg h]_q + [g Dh]_q   for all generators g, h.

def sl2_shift(gen, sign):
    t = gen[-1]
    if sign > 0:
        if t[1] == 0:
            return None, 0
        return gen[:-1] + ((t[0] + 1, t[1] - 1),), t[1]
    if t[0] == 0:
        return None, 0
    return gen[:-1] + ((t[0] - 1, t[1] + 1),), t[0]


def sl2_on_element(P, el, sign):
    out = {}
    for (mono, u), v in el.items():
        for i, (gen, n) in enumerate(mono):
            g2, c = sl2_shift(gen, sign)
            if c == 0:
                continue
            key = (P.alg.sort(mono[:i] + ((g2, n),) + mono[i + 1:]), u)
            nv = out.get(key, 0) + v * c
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def covariance_rows(P, g1, g2):
    """Rows {ukey: coef, None: const} (each must vanish) expressing SL(2) covariance of the
    OPE of generators g1, g2 through order P.N; each row is tagged with its output monomial."""
    cap = WEIGHT[g1[0]] + WEIGHT[g2[0]] + 2 * P.N
    a, b = (g1, 0), (g2, 0)
    rows = []
    for sign in (+1, -1):
        res = {}
        for q, el in P.alg.lope(a, b, cap).items():
            for k, v in sl2_on_element(P, el, sign).items():
                res[(q,) + k] = res.get((q,) + k, 0) + v
        for (x, y) in ((sl2_shift(g1, sign), (g2, 1)), ((g1, 1), sl2_shift(g2, sign))):
            (ga, ca), (gb, cb) = x, y
            if ca == 0 or cb == 0:
                continue
            for q, el in P.alg.lope((ga, 0), (gb, 0), cap).items():
                for k, v in el.items():
                    res[(q,) + k] = res.get((q,) + k, 0) - ca * cb * v
        by = {}
        for (q, mono, u), v in res.items():
            if v != 0:
                by.setdefault((q, mono), {})[u] = v
        rows += [(key, row) for key, row in by.items()]
    return rows
