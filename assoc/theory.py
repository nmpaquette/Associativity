"""Pick an anomaly-free theory, then ask for OPE coefficients ("Option 1": explicit colour components).

    from assoc.theory import Theory
    T = Theory(3)                  # SU(3) self-dual Yang-Mills + axion
    T = Theory(2, nf=8)            # SU(2) with 8 flavours: the axion decouples
    T.generators                   # names of the colour basis: ['E12', 'E13', ..., 'H1', 'H2']
    T.ope(('J', 0, (1, 1)), ('J', 2, (1, 1)), 2)      # all two-loop terms of J_E12[1,1] J_E21[1,1]

Theories: gauge algebra sl(N), with nf flavours of Dirac fermions in the fundamental (R = nf copies
of N + N-bar) and, when needed, the axion.  Anomaly cancellation, paper eq. (2.10),
    Tr_adj X^4 - Tr_R X^4 = lambda^2 (tr_fund X^2)^2,
holds with  lambda^2 = 6 + N - nf  for N = 2, 3 (any nf with lambda^2 >= 0), and for N >= 4 only if
nf = N, with lambda^2 = 6.  lambda^2 = 0 means no axion (the E, F towers decouple).

Generators are written  ('J', a, t), ('Jt', a, t), ('E', t), ('F', t), ('M', i, t), ('Mt', i, t)
with a a colour index (position in ``generators``), i a matter index (see ``matter_index``) and
t = (t1, t2).  ``ope(X, Y, m)`` returns the m-loop terms of X(z) Y(0) in the PAPER's normalisation:

    {'prefactor': str, 'poles': {1: {monomial: Fraction}, 2: {...}}}

where the OPE term is  prefactor * value * (16 pi^2)^(-m) * monomial / z^pole,  and a monomial is a
tuple of fields (type, colour-or-matter index or None, label, number of z-derivatives) in
normal-ordered product.  For J J the Jt-only terms are the complete b + lam-hat^2 d and
c + lam-hat^2 e, obtained by the direct recursion of assoc/determine.py (see api.STATUS['kpq']).
"""
from fractions import Fraction

from . import kpq
from .algebra import sl
from .determine import Determiner
from .matter import PaperMatter
from .paper import Paper, WEIGHT

_NEEDS_J_SECOND = ('Jt', 'E', 'F', 'M', 'Mt')


class Theory:
    """Theory(N, nf=None, family='sl' | 'so' | 'sp').

    family   algebra   matter counted by nf                          anomaly-free when
    'sl'     sl(N)     nf flavours (fundamental + anti-fundamental)   N = 2, 3: any nf <= 6 + N;  N >= 4: nf = N
    'so'     so(N)     nf real vectors                                nf = N - 8          (so N >= 8)
    'sp'     sp(N)     nf fundamentals (2N-dimensional), nf even      nf = 2N + 8
    with the axion coupling lambda^2 fixed by paper eq. (2.10).  These rules are not put in by hand:
    the identity  Tr_adj X^4 = alpha Tr_def X^4 + beta K(X,X)^2  is fitted exactly for the chosen
    algebra (assoc.algebra.quartic_anomaly) and nf must cancel alpha.  nf=None picks the required
    value (0 where the axion alone suffices).  K is the trace in the defining representation."""

    def __init__(self, N, nf=None, family='sl', route='formula'):
        from .algebra import quartic_anomaly, so, sp
        if family not in ('sl', 'so', 'sp'):
            raise ValueError("family must be 'sl', 'so' or 'sp'")
        if N < (2 if family == 'sl' else 3 if family == 'so' else 1):
            raise ValueError("N too small")
        self.family, self.N = family, N
        self.g = {'sl': sl, 'so': so, 'sp': sp}[family](N)
        per = 1 if family == 'so' else 2                   # copies of the defining rep per unit of Tr_def X^4 ... per nf
        real = family == 'so'
        unit = 1 if family in ('so', 'sp') else 2          # Tr_R X^4 = unit * nf * Tr_def X^4
        alpha, beta, kappa = quartic_anomaly(self.g)
        if alpha is None:                                  # one-dimensional quartic invariants: any nf
            nf = 0 if nf is None else nf
            lam_sq = beta - unit * nf * kappa
        else:
            need = alpha / unit
            if need < 0 or need.denominator != 1:
                raise ValueError(f"{self.g.name}: Tr_adj X^4 = {alpha} Tr_def X^4 + ...; no non-negative number of "
                                 "defining-representation fermions cancels it")
            if nf is None:
                nf = int(need)
            if nf != need:
                raise ValueError(f"{self.g.name}: the quartic anomaly cancels only for nf = {need} (got {nf})")
            lam_sq = beta
        if lam_sq < 0:
            raise ValueError(f"{self.g.name} with nf = {nf} gives lambda^2 = {lam_sq} < 0")
        if family == 'sp' and nf % 2:
            raise ValueError("sp(N): nf must be even (fundamentals enter in pairs)")
        self.nf = nf
        self.lam_sq = Fraction(lam_sq)
        self.lam2 = -self.lam_sq / 3                       # lam-hat^2 in units of u = 1/(16 pi^2)
        # anomaly rule agreed with the author's D^(4)(Ad)/D^(4)(F) (so: N - 8, sp: 2N + 8, lambda^2 = 3).
        # tested = two-loop compatibility checked (checks/validate_family_two_loop.py), sampled colours
        self.tested = (family, N) in (('sl', 2), ('sl', 3), ('sl', 4), ('so', 8), ('sp', 2))
        lam2 = self.lam2
        copies = nf // 2 if family == 'sp' else nf
        if copies:
            make = lambda g, n, **kw: PaperMatter(g, n, copies, real=real, lam2=lam2, **kw)
        else:
            make = lambda g, n, **kw: Paper(g, n, lam2=lam2, **kw)
        self.make = make
        if route not in ('formula', 'recursion'):
            raise ValueError("route must be 'formula' or 'recursion'")
        self.route = route
        self._rec = Determiner(self.g, make=make)          # direct recursion (assoc/determine.py)
        self.nu = self._rec.colour                         # C_A - T(R)
        # the engine that builds T.ope: Jt-only J J terms from the K, P, Q formulas or from the recursion
        self._det = Determiner(self.g, make=make, provider=self._formula_element) if route == 'formula' else self._rec
        if family == 'sl':
            self.generators = [f"E{i+1}{j+1}" for i in range(N) for j in range(N) if i != j] + [f"H{i+1}" for i in range(N - 1)]
        else:
            self.generators = [f"T{i}" for i in range(self.g.dim)]     # basis of assoc.algebra.so / sp, in order

    def __repr__(self):
        ax = "no axion" if self.lam_sq == 0 else f"axion with lambda^2 = {self.lam_sq}"
        name = {'sl': 'SU', 'so': 'SO', 'sp': 'Sp'}[self.family]
        return f"Theory({name}({self.N}), nf = {self.nf}; {ax}; C_A - T(R) = {self.nu})"

    def _formula_element(self, n, t, r, a, b):
        res = kpq.operators(self.g, self.nu, self.lam_sq, n, t, r, a, b)
        return {pole: {(mono, None): v for mono, v in el.items()} for pole, el in res.items()}

    def scalars(self, m, t, r, ks):
        """The named-tensor scalars of both J J poles at (m, t, r, k_1..k_m) (assoc/kpq.py): the K
        family multiplies nu = self.nu, the P and Q families lambda^2 = self.lam_sq."""
        return kpq.coefficients(m, t, r, ks)

    def poles(self, m, t, r, a, b, route=None):
        """Complete Jt-only poles of J_a[t](z) J_b[r](0) at m >= 1 loops, units u^m:
        {1: simple, 2: double}, each {monomial: Fraction}, monomial = tuple of (colour index, label,
        number of z-derivatives).  route 'formula' (K, P, Q scalars x tensors) or 'recursion'
        (assoc/determine.py); default: the theory's route.  The two agree wherever compared."""
        route = route or self.route
        a = self.generators.index(a) if isinstance(a, str) else a
        b = self.generators.index(b) if isinstance(b, str) else b
        t, r = tuple(t), tuple(r)
        if route == 'formula':
            res = kpq.operators(self.g, self.nu, self.lam_sq, m, t, r, a, b)
        else:
            res = {pole: {mono: v for (mono, _), v in el.items()} for pole, el in self._rec.poles(m, t, r, a, b).items()}
        return {pole: {tuple((l[0][1], l[0][2], l[1]) for l in mono): v for mono, v in el.items()}
                for pole, el in res.items()}

    def matter_index(self, flavour, component, bar=False):
        """index i of the matter generators M_i, Mt_i: flavour 0..nf-1, colour component 0..N-1 of the
        fundamental (bar=False) or anti-fundamental (bar=True)."""
        if not self.nf:
            raise ValueError("this theory has no matter")
        rep = self._det.P(1).rep
        n = len(self.g.gens[0])
        return flavour * rep.block + (n if (bar and not rep.real) else 0) + component

    def ope(self, X, Y, m):
        """m-loop terms of X(z) Y(0) (m = 0: tree level); see the module docstring."""
        X, Y = self._gen(X), self._gen(Y)
        pair = (X[0], Y[0])
        if pair not in (('J', 'J'),) + tuple((x, 'J') for x in _NEEDS_J_SECOND) + (('Mt', 'M'),):
            raise ValueError("supported orderings: J J, Jt J, E J, F J, M J, Mt J, Mt M (others follow by skew-symmetry or are regular)")
        axion_first = X[0] in ('E', 'F')
        n = m + 1 if axion_first else m                    # engine order (E, F are rescaled by lam-hat sqrt(hbar))
        if axion_first and self.lam_sq == 0:
            return {'prefactor': 'lam-hat hbar^(%d+1/2)' % m, 'poles': {}}
        P = self._det.P(max(n, m) + 1)
        base = WEIGHT[X[0]] + WEIGHT[Y[0]]
        out = {}
        for pole, el in P.alg._table(X, Y).items():
            for (mono, u), v in el.items():
                if u is not None or (sum(WEIGHT[l[0][0]] for l in mono) - base) != 2 * n:
                    continue
                if axion_first:
                    v = v / self.lam2
                key = tuple((l[0][0], l[0][1] if len(l[0]) == 3 else None, l[0][-1], l[1]) for l in mono)
                out.setdefault(pole, {})[key] = v
        has_axion = lambda mono: any(f[0] in ('E', 'F') for f in mono)
        if self.lam_sq == 0:                               # no axion: terms with E or F multiply lam-hat = 0
            out = {pole: kept for pole, d in out.items() if (kept := {k: v for k, v in d.items() if not has_axion(k)})}
        if axion_first:
            pref = 'lam-hat hbar^(%d+1/2)' % m
        elif pair == ('J', 'J') and any(has_axion(k) for d in out.values() for k in d):
            pref = 'hbar^%d (terms containing E or F: lam-hat hbar^(%d+1/2) instead)' % (m, m)
        else:
            pref = 'hbar^%d' % m
        return {'prefactor': pref, 'poles': out}

    def _gen(self, X):
        X = tuple(X)
        typ = X[0]
        if typ in ('J', 'Jt'):
            a, t = X[1], tuple(X[2])
            a = self.generators.index(a) if isinstance(a, str) else a
            if not 0 <= a < self.g.dim:
                raise ValueError("colour index out of range")
            return (typ, a, t)
        if typ in ('E', 'F'):
            t = tuple(X[1])
            if typ == 'E' and sum(t) == 0:
                raise ValueError("E[0,0] does not exist")
            return (typ, t)
        if typ in ('M', 'Mt'):
            if not self.nf:
                raise ValueError("this theory has no matter")
            return (typ, X[1], tuple(X[2]))
        raise ValueError(f"unknown generator type {typ!r}")
