"""Direct determination of the full J J poles from associativity, for any gauge algebra and matter.

For loop order m >= 2 the Jt-only part of

    J_a[t](z) J_e[r](0)  ~  hbar^m ( B^(m)_(t,r;ae) / z^2 + C^(m)_(t,r;ae) / z )

(B = b + lam-hat^2 d, C = c + lam-hat^2 e: the complete colour tensors, as operators) is obtained
from the Jacobi identity of  J_a[t], J_b[v], J_c[eps]  with eps a unit label and r = v + eps.
At order m its only unknown of second-label degree |r| is  f_bc^e (pole of J_a[t] J_e[r]):
the simple pole in the (1,1) component and the double pole in the (1,2) component.  Everything
else is known (f, a, i, j, g, h, k, l, lower loop orders) or has second label of lower degree
(same order, labels (t, v) and (t + eps, v), the latter through skew-symmetry).  Inverting the
bracket with the Casimir,  h_e^{bc} f_bc^{e'} = delta_e^{e'},  gives a finite recursion ending
where the support condition min(|t|, |r|) >= m fails.  One loop is the closed-form seed.

This is the same recursion as the analytic determining formulas in 'research/analytic work/'
(associativity_bc_analytic_handoff.zip and full_b_double_pole_source.zip), but evaluated with the
general engine of assoc/ope.py instead of hand-expanded Wick sums, so nothing is specific to
sl(3) or to the axion-only theory.  It is a NECESSARY condition: it returns the unique candidate, and does not by itself prove the
remaining Jacobi identities (for those see api.STATUS['kpq'] and the formula reference in
docs/coefficients/, Section 7).

    D = Determiner(su2_eps())                       # or Determiner(g, make=...) with matter
    D.poles(2, (1, 1), (1, 1), a, e)                # -> {1: C element, 2: B element}

Elements are {(monomial, None): Fraction} in the conventions of assoc/ope.py, units u^m.
"""
from fractions import Fraction

from .coeffs import b_scalar
from .paper import Paper

UNIT = ((1, 0), (0, 1))


def _add(dst, src, fac=1):
    for k, v in src.items():
        nv = dst.get(k, 0) + v * fac
        if nv == 0:
            dst.pop(k, None)
        else:
            dst[k] = nv


class Determiner:
    def __init__(self, g, make=None, lower_first=0, provider=None):
        """make(g, N, **kw) builds the algebra through order N (default: Paper; pass a closure
        around PaperMatter for matter).  lower_first picks which component of r is lowered
        first; the result must not depend on it if the theory is consistent."""
        self.g = g
        self.make = make or (lambda gg, N, **kw: Paper(gg, N, **kw))
        self.lower_first = lower_first
        self.provider = provider          # optional replacement source of lower-order b, c for P(m)
        self._P = {}
        self._memo = {}
        self.colour = self.make(g, 1).colour
        d = range(g.dim)
        # Casimir inverse of the bracket: h[e] = [(b, c, h_e^{bc})]
        raw = {e: {} for e in d}
        for e in d:
            for b in d:
                for dd in d:
                    kv = g.Kup[b][dd]
                    if kv == 0:
                        continue
                    for c, fv in g.fnz[dd][e]:
                        raw[e][(b, c)] = raw[e].get((b, c), 0) + kv * fv
        norm = sum(v * g.f[b][c][0] for (b, c), v in raw[0].items())
        assert norm != 0
        self.h = {e: [(b, c, v / norm) for (b, c), v in raw[e].items() if v != 0] for e in d}
        for e in d:                                   # check  h_e^{bc} f_bc^{e'} = delta
            for e2 in d:
                assert sum(v * g.f[b][c][e2] for b, c, v in self.h[e]) == int(e == e2)

    # ------------------------------------------------------------------ pieces
    def P(self, m):
        if m not in self._P:
            self._P[m] = self.make(self.g, m, bc_provider=self.provider or self._provider)
        return self._P[m]

    def _provider(self, n, t, r, a, b):
        return self.poles(n, t, r, a, b)

    @staticmethod
    def physical(m, t, r):
        return (m >= 1 and min(t) >= 0 and min(r) >= 0 and min(sum(t), sum(r)) >= m
                and t[0] + r[0] >= m and t[1] + r[1] >= m)

    def _top(self, P, el, m, pole):
        """the order-m Jt-only part of an element"""
        return {k: v for k, v in el.items()
                if len(k[0]) == m and all(l[0][0] == 'Jt' for l in k[0])}

    # -------------------------------------------------------------------- main
    def poles(self, m, t, r, a, e):
        """{1: C, 2: B} for J_a[t] J_e[r] at loop order m (elements; empty if unsupported)."""
        if not self.physical(m, t, r):
            return {1: {}, 2: {}}
        key = (m, t, r, a)
        if key not in self._memo:
            self._memo[key] = self._compute(m, t, r, a)
        return self._memo[key][e]

    def _compute(self, m, t, r, a):
        g = self.g
        d = range(g.dim)
        if m == 1:                                    # closed-form seed
            P = self.P(2)
            k = (t[0] + r[0] - 1, t[1] + r[1] - 1)
            c1 = Fraction(t[1] * r[0] - t[0] * r[1], 12)
            b1 = b_scalar(1, t, r, (k,))
            out = {}
            for e in d:
                C, B = {}, {}
                for D, cv in g.chain(1).get((a, e), ()):
                    _add(C, {((P.Jt(D[0], k, 1),), None): self.colour * c1 * cv})
                    _add(B, {((P.Jt(D[0], k),), None): self.colour * b1 * cv})
                out[e] = {1: C, 2: B}
            return out
        P = self.P(m)
        alg = P.alg
        cap = 2 * m
        if sum(r) > sum(t):                           # skew-symmetry from (r, t)
            out = {}
            for e in d:
                rev = self.poles(m, r, t, e, a)
                C = {}
                _add(C, rev[1], -1)
                _add(C, alg.deriv(rev[2], cap))
                out[e] = {1: C, 2: dict(rev[2])}
            return out
        i0 = self.lower_first if r[self.lower_first] else 1 - self.lower_first
        eps = UNIT[i0]
        v = (r[0] - eps[0], r[1] - eps[1])
        q = (t[0] + eps[0], t[1] + eps[1])
        out = {e: {1: {}, 2: {}} for e in d}
        needed = sorted({(b, c) for e in d for b, c, _ in self.h[e]})
        R = {}
        for b, c in needed:
            jac = alg.jacobi(('J', a, t), ('J', b, v), ('J', c, eps), cap, pmax=1, qmax=2)
            R11 = self._top(P, jac.get((1, 1), {}), m, 1)
            R12 = self._top(P, jac.get((1, 2), {}), m, 2)
            low = self.poles(m, t, v, a, b)           # same order, second label lowered
            Jc = {(((('J', c, eps), 0),), None): Fraction(1)}
            if low[1]:
                br = alg.bracket(low[1], Jc, cap)
                _add(R11, self._top(P, br.get(1, {}), m, 1), -1)
                _add(R12, self._top(P, br.get(2, {}), m, 2), -1)
            if low[2]:
                br = alg.bracket(low[2], Jc, cap)
                _add(R12, self._top(P, br.get(1, {}), m, 2), -1)
            for e2, fv in g.fnz[a][c]:                # - f_ac^{e'} [J_b[v] J_e'[t+eps]]_1
                _add(R11, self.poles(m, v, q, b, e2)[1], -fv)
            R[(b, c)] = (R11, R12)
        for e in d:
            for b, c, hv in self.h[e]:
                _add(out[e][1], R[(b, c)][0], -hv)
                _add(out[e][2], R[(b, c)][1], -hv)
        return out
