"""A general OPE engine: normal-ordered products, poles and the Jacobi identity for a
chiral algebra given by the OPEs of its generators.  Nothing here is specific to the paper.

Notation.  [A B]_q is the coefficient of z^{-q} in A(z) B(0) (q >= 1), (A B) the
normal-ordered product.  With A_(n) B = [A B]_{n+1} (n >= 0), A_(-1-j) B = (d^j A  B)/j!,
everything follows from the Borcherds identities

    A_(m) (B_(n) C) - s B_(n) (A_(m) C) = sum_{j>=0} C(m,j) (A_(j) B)_(m+n-j) C          (commutator)
    (A_(-1) B)_(n) C = sum_{j>=0} A_(-1-j) (B_(n+j) C) + s sum_{j>=0} B_(n-1-j) (A_(j) C)  (associator)

with s = (-1)^{|A||B|}, together with skew-symmetry
    [B A]_q = s sum_{l>=q} (-1)^l/(l-q)! d^{l-q} [A B]_l .

Data model
----------
letter   = (gen, n): the n-th derivative of a generator; gen is any hashable, sortable tuple.
monomial = tuple of letters, sorted by ``lkey``, meaning the right-nested product
           (l_1 (l_2 (... l_k))).  () is the identity.
element  = dict {(monomial, ukey): Fraction}.  ukey = None for a known term; otherwise the
           name of an unknown coefficient, in which the element is linear.

Truncation.  Every generator has an integer ``weight``; a term of an OPE has
order = weight(output) - weight(inputs) >= 0 (in the paper: twice the power of hbar).
All routines take ``cap``, the largest output weight to keep.  Since orders only add,
dropping heavier terms early never affects the terms that are kept.  A product of two
unknowns is always dropped (unknowns may only sit at the highest order kept).
"""

from fractions import Fraction
from math import comb, factorial

ONE = Fraction(1)


def _acc(dst, src, fac=ONE):
    if fac == 0:
        return
    for k, v in src.items():
        nv = dst.get(k, 0) + v * fac
        if nv == 0:
            dst.pop(k, None)
        else:
            dst[k] = nv


def _ukey(u1, u2):
    """Combine unknown labels; returns False if the product is quadratic."""
    if u1 is None:
        return u2
    if u2 is None:
        return u1
    return False


class OPEAlgebra:
    def __init__(self, table, parity=lambda g: 0, weight=lambda g: 0, rank=lambda g: 0):
        """table(g, h) -> {q: element} for generators g, h, or None if that ordered pair is
        not tabulated (then the reversed pair is used through skew-symmetry; if neither is
        tabulated the OPE is regular)."""
        self.table = table
        self.parity = parity
        self.weight = weight
        self.rank = rank
        self._tab = {}
        self._lope = {}
        self._ope = {}
        self._ins = {}
        self._dmono = {}
        self._w = {}

    # ------------------------------------------------------------------ basics
    def lkey(self, a):
        return (self.rank(a[0]), a[0], a[1])

    def w(self, mono):
        r = self._w.get(mono)
        if r is None:
            r = self._w[mono] = sum(self.weight(l[0]) for l in mono)
        return r

    def par(self, mono):
        return sum(self.parity(l[0]) for l in mono) & 1

    def sort(self, letters):
        """Canonical monomial from letters that mutually commute (caller's responsibility)."""
        return tuple(sorted(letters, key=self.lkey))

    def trunc(self, el, cap):
        return {k: v for k, v in el.items() if self.w(k[0]) <= cap}

    # ------------------------------------------------------------- derivatives
    def dmono(self, mono, cap):
        key = (mono, cap - self.w(mono))
        r = self._dmono.get(key)
        if r is None:
            r = {}
            if mono:
                a, R = mono[0], mono[1:]
                _acc(r, self.lprod((a[0], a[1] + 1), {(R, None): ONE}, cap))
                _acc(r, self.lprod(a, self.dmono(R, cap - self.w((a,))), cap))
            self._dmono[key] = r
        return r

    def deriv(self, el, cap, times=1):
        for _ in range(times):
            out = {}
            for (mono, u), c in el.items():
                for (m2, _), c2 in self.dmono(mono, cap).items():
                    k = (m2, u)
                    nv = out.get(k, 0) + c * c2
                    if nv == 0:
                        out.pop(k, None)
                    else:
                        out[k] = nv
            el = out
        return el

    # ---------------------------------------------------------------- products
    def insert(self, a, mono, cap):
        """(a mono) in canonical form."""
        wa = self.w((a,))
        if wa + self.w(mono) > cap:
            return {}
        key = (a, mono, cap - wa - self.w(mono))
        r = self._ins.get(key)
        if r is not None:
            return r
        if not mono or self.lkey(a) < self.lkey(mono[0]) or (a == mono[0] and not self.parity(a[0])):
            r = {((a,) + mono, None): ONE}
        else:
            b, R = mono[0], mono[1:]
            s = -1 if (self.parity(a[0]) and self.parity(b[0])) else 1
            r = {}
            ab = self.lope(a, b, cap - self.w(R))
            if ab:
                C = {}
                for l, el in ab.items():
                    _acc(C, self.deriv(el, cap - self.w(R), l), Fraction((-1) ** (l + 1), factorial(l)))
                _acc(r, self.eprod(C, {(R, None): ONE}, cap))
            if a == b:                      # odd letter squared: (a(aR)) = 1/2 ([a,a] R)
                r = {k: v / 2 for k, v in r.items()}
            else:
                inner = self.insert(a, R, cap - self.w((b,)))
                _acc(r, self.lprod(b, inner, cap), s)
        self._ins[key] = r
        return r

    def lprod(self, a, Y, cap):
        out = {}
        for (mono, u), c in Y.items():
            for (m2, u2), c2 in self.insert(a, mono, cap).items():
                uu = _ukey(u, u2)
                if uu is False:
                    continue
                k = (m2, uu)
                nv = out.get(k, 0) + c * c2
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
        return out

    def mprod(self, mono, Y, cap):
        """(mono Y) for a canonical monomial and an element."""
        if not Y:
            return {}
        if not mono:
            return self.trunc(Y, cap)
        if len(mono) == 1:
            return self.lprod(mono[0], Y, cap)
        A, Z = mono[0], mono[1:]
        wA, wZ = self.w((A,)), self.w(Z)
        s = -1 if (self.parity(A[0]) and self.par(Z)) else 1
        res = self.lprod(A, self.mprod(Z, Y, cap - wA), cap)
        for j, el in self.bracket({(Z, None): ONE}, Y, cap - wA).items():
            _acc(res, self.lprod((A[0], A[1] + j), el, cap), Fraction(1, factorial(j)))
        for p, el in self.bracket({((A,), None): ONE}, Y, cap - wZ).items():
            dZ = self.deriv({(Z, None): ONE}, cap, p)
            _acc(res, self.eprod(dZ, el, cap), Fraction(s, factorial(p)))
        return res

    def eprod(self, X, Y, cap):
        out = {}
        for (mx, ux), cx in X.items():
            Yr = Y if ux is None else {k: v for k, v in Y.items() if k[1] is None}
            for (m2, u2), c2 in self.mprod(mx, Yr, cap).items():
                uu = _ukey(ux, u2)
                if uu is False:
                    continue
                k = (m2, uu)
                nv = out.get(k, 0) + cx * c2
                if nv == 0:
                    out.pop(k, None)
                else:
                    out[k] = nv
        return out

    # -------------------------------------------------------------------- OPEs
    def _table(self, g, h):
        key = (g, h)
        if key not in self._tab:
            t = self.table(g, h)
            if t is None:
                t2 = self.table(h, g)
                if t2 is None:
                    t = {}
                else:
                    s = -1 if (self.parity(g) and self.parity(h)) else 1
                    big = 10 ** 9
                    t = {}
                    for l, el in t2.items():
                        for q in range(1, l + 1):
                            _acc(t.setdefault(q, {}), self.deriv(el, big, l - q),
                                 Fraction(s * (-1) ** l, factorial(l - q)))
            self._tab[key] = {q: el for q, el in t.items() if el}
        return self._tab[key]

    def lope(self, a, b, cap):
        """{q: [a b]_q} for two letters."""
        rel = cap - self.w((a,)) - self.w((b,))
        if rel < 0:
            return {}
        key = (a, b, rel)
        r = self._lope.get(key)
        if r is not None:
            return r
        (g, n), (h, k) = a, b
        r = {}
        if n > 0:
            for q, el in self.lope((g, n - 1), b, cap).items():
                _acc(r.setdefault(q + 1, {}), el, Fraction(-q))
        elif k > 0:
            for q, el in self.lope(a, (h, k - 1), cap).items():
                _acc(r.setdefault(q + 1, {}), el, Fraction(q))
                _acc(r.setdefault(q, {}), self.deriv(el, cap))
        else:
            for q, el in self._table(g, h).items():
                r[q] = self.trunc(el, cap)
        r = {q: el for q, el in r.items() if el}
        self._lope[key] = r
        return r

    def ope(self, X, Y, cap):
        """{q: [X Y]_q} for two canonical monomials."""
        if not X or not Y:
            return {}
        rel = cap - self.w(X) - self.w(Y)
        if rel < 0:
            return {}
        if len(X) == 1 and len(Y) == 1:
            return self.lope(X[0], Y[0], cap)
        key = (X, Y, rel)
        r = self._ope.get(key)
        if r is not None:
            return r
        r = {}
        if len(X) == 1:
            A, B, R = X[0], Y[0], Y[1:]
            wB, wR = self.w((B,)), self.w(R)
            s = -1 if (self.parity(A[0]) and self.parity(B[0])) else 1
            for q, el in self.ope(X, R, cap - wB).items():
                _acc(r.setdefault(q, {}), self.lprod(B, el, cap), s)
            Rel = {(R, None): ONE}
            for p, el in self.lope(A, B, cap - wR).items():
                _acc(r.setdefault(p, {}), self.eprod(el, Rel, cap))
                for l, e2 in self.bracket(el, Rel, cap).items():
                    _acc(r.setdefault(p + l, {}), e2, Fraction(comb(p + l - 1, l)))
        else:
            A, Z = X[0], X[1:]
            wA, wZ = self.w((A,)), self.w(Z)
            s = -1 if (self.parity(A[0]) and self.par(Z)) else 1
            for p, el in self.ope(Z, Y, cap - wA).items():
                for j in range(p):
                    _acc(r.setdefault(p - j, {}), self.lprod((A[0], A[1] + j), el, cap),
                         Fraction(1, factorial(j)))
            Zel = {(Z, None): ONE}
            for p, el in self.ope((A,), Y, cap - wZ).items():
                for j in range(p):
                    _acc(r.setdefault(p - j, {}), self.eprod(self.deriv(Zel, cap, j), el, cap),
                         Fraction(s, factorial(j)))
                for l, e2 in self.bracket(Zel, el, cap).items():
                    _acc(r.setdefault(p + l, {}), e2, Fraction(s))
        r = {q: el for q, el in r.items() if el}
        self._ope[key] = r
        return r

    def bracket(self, X, Y, cap):
        """{q: [X Y]_q} for two elements."""
        out = {}
        for (mx, ux), cx in X.items():
            for (my, uy), cy in Y.items():
                u0 = _ukey(ux, uy)
                if u0 is False:
                    continue
                for q, el in self.ope(mx, my, cap).items():
                    dst = out.setdefault(q, {})
                    for (m2, u2), c2 in el.items():
                        uu = _ukey(u0, u2)
                        if uu is False:
                            continue
                        k = (m2, uu)
                        nv = dst.get(k, 0) + cx * cy * c2
                        if nv == 0:
                            dst.pop(k, None)
                        else:
                            dst[k] = nv
        return {q: el for q, el in out.items() if el}

    # ------------------------------------------------------------------ Jacobi
    def jacobi(self, A, B, C, order, pmax=6, qmax=6):
        """All components of the Jacobi identity for three generators, to the given order:

            [A [B C]_p]_q - s [B [A C]_q]_p - sum_{l>=1} C(q-1,l-1) [[A B]_l C]_{p+q-l}

        Returns {(p, q): element}; associativity means every element vanishes.
        """
        a, b, c = (A, 0), (B, 0), (C, 0)
        cap = self.weight(A) + self.weight(B) + self.weight(C) + order
        s = -1 if (self.parity(A) and self.parity(B)) else 1
        BC = self.lope(b, c, cap - self.weight(A))
        AC = self.lope(a, c, cap - self.weight(B))
        AB = self.lope(a, b, cap - self.weight(C))
        ael, bel, cel = {((a,), None): ONE}, {((b,), None): ONE}, {((c,), None): ONE}
        out = {}
        for p, el in BC.items():
            for q, e2 in self.bracket(ael, el, cap).items():
                _acc(out.setdefault((p, q), {}), e2)
        for q, el in AC.items():
            for p, e2 in self.bracket(bel, el, cap).items():
                _acc(out.setdefault((p, q), {}), e2, Fraction(-s))
        for l, el in AB.items():
            for n, e2 in self.bracket(el, cel, cap).items():
                # p + q - l = n, q >= l (binomial), p >= 1
                for q in range(l, n + l):
                    p = n + l - q
                    _acc(out.setdefault((p, q), {}), e2, Fraction(-comb(q - 1, l - 1)))
        return {pq: el for pq, el in out.items() if el and pq[0] <= pmax and pq[1] <= qmax}
