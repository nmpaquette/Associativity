"""Solve for the OPE coefficient c^(m) from associativity (paper eq. (3.4) at s = 0).

The equation
------------
    {{J_a[t] J_b[r]}_1 J_c[0]}_1 = {J_a[t] {J_b[r] J_c[0]}_1}_1 - {J_b[r] {J_a[t] J_c[0]}_1}_1

projected onto operators built only from Jtilde's, at order hbar^m.  J_c[0] has
only tree-level OPEs,

    J_c[0](z) J_d[k](w)      ~ f_cd^e J_e[k]/(z-w) - lam sqrt(hbar) K_cd beta(k) E[k]/(z-w)^2
    J_c[0](z) Jtilde_d[k](w) ~ f_cd^e Jtilde_e[k]/(z-w)
    J_c[0](z) F[k](w)        ~ - lam sqrt(hbar) Jtilde_c[k]/(z-w)^2
    J_c[0](z) E[k](w)        ~ 0

so with X = {J_a[t] J_b[r]}_1 the left side is -{J_c X}_1 + d{J_c X}_2 and one finds

  T1  c-terms of X acted on by J_c[0]
  T3  -d[ a^(n) :J Jtilde^n:  with J_c[0] rotating J, then J contracting with one
          Jtilde through f^(m-n) ],  n = 1..m
  T4  -lam^2 d[ i^(m-1) :Jtilde_c Jtilde^(m-1): ]
  T2  f_bc^e c_(t,r)[..]_ae - f_ac^e c_(r,t)[..]_be            (right side)
  T5  lam^2 K_bc beta(r) j^(m-1)_(r,t) d(..) - lam^2 K_ac beta(t) j^(m-1)_(t,r) d(..)

and T1 + T3 + T4 - T2 - T5 = 0 monomial by monomial.  (This is our derivation;
it agrees with the general engine of assoc/ope.py, see tests/test_physics.py, and with
appendix B.6 of the paper, see research/checks/appendix_audit.py.)

The unknowns are the scalars c_p^(m)_{(t,r)}(k_1..k_m), p = 1..m, defined by

    c^(m)[k]^{d_1..d_m}_{ab} = 2 h^vee  sum_p c_p(k) K^{d_2..d_p d_1 d_{p+1}..d_m}_{ab}

multiplying : dJtilde_{d_1}[k_1] prod_{j>=2} Jtilde_{d_j}[k_j] : .  Units: u^m, u = 1/(16 pi^2).
"""

from fractions import Fraction
from itertools import product

from .coeffs import alpha, bj_scalar, psum
from .fcoeff import add, compositions, f, nonneg, sub


def chain_basis(g, m):
    """The paper's ansatz: label p <-> 2 h^vee K^{d_2..d_p d_1 d_{p+1}..d_m}_{ab}."""
    out = []
    for p in range(m):
        tensor = {}
        for ab, lst in g.chain(m).items():
            tensor[ab] = [((D[p],) + D[:p] + D[p + 1:], 2 * g.hvee * cv) for D, cv in lst]
        out.append((p + 1, tensor))
    return out


class Poly:
    """Polynomial in the commuting letters (nderiv, gauge index, k) whose
    coefficients are affine in the unknowns (key None = constant part)."""

    def __init__(self):
        self.terms = {}

    def add(self, letters, coef, key=None):
        if coef == 0:
            return
        mono = tuple(sorted(letters))
        row = self.terms.setdefault(mono, {})
        row[key] = row.get(key, 0) + coef

    def add_d(self, letters, coef, key=None):
        """Add coef * d(prod of underived letters)."""
        if coef == 0:
            return
        for i, (n, d, k) in enumerate(letters):
            self.add(letters[:i] + [(n + 1, d, k)] + letters[i + 1:], coef, key)


# Diagnostic switches.  SI multiplies the i^(m-1) term (T4).  SJ multiplies the
# j^(m-1) terms (T5) at loop order m >= 2 only (the one-loop sign is fixed by (B.26)).
# SJ = +1 (default, baseline chosen by the user 2026-11-29) is eq. (B.44) as printed,
# i.e. the uniform continuation of the one-loop equation (B.34).  SJ = -1 is eq. (B.40)
# as printed and reproduces (B.41)-(B.42).  See research/checks/b40_literal.py, research/checks/b44_literal.py.
SI = 1
SJ = 1
SA = {}      # diagnostic: n -> factor on the a^(n) f^(m-n) double-contraction terms (T3)


def equations(g, m, t, r, abc=None, basis=None):
    """Linear equations {unknown_key: coef, None: const} for c^(m) at labels (t, r).

    Unknown keys are (T, R, p, ks) meaning c_p^(m)_{(T,R)}(ks), p = 1..m.
    """
    lam2 = -g.lam2 / 3                      # lambda-hat^2 in units of u
    hh = 2 * g.hvee
    ptot = sub(add(t, r), (m, m))
    eqs = []
    if not nonneg(ptot):
        return eqs
    kcomps = list(compositions(ptot, m))
    if basis is None:
        basis = chain_basis(g, m)
    triples = abc if abc is not None else product(range(g.dim), repeat=3)

    for a, b, c in triples:
        P = _poly(g, m, t, r, a, b, c, basis, kcomps, lam2)
        eqs.extend(row for row in P.terms.values() if any(v != 0 for v in row.values()))
    return eqs


def equations_poly(g, m, t, r, abc, basis=None):
    """The equation for one choice of gauge indices, as a Poly (monomial -> row)."""
    if basis is None:
        basis = chain_basis(g, m)
    kcomps = list(compositions(sub(add(t, r), (m, m)), m))
    return _poly(g, m, t, r, *abc, basis, kcomps, -g.lam2 / 3)


def _poly(g, m, t, r, a, b, c, basis, kcomps, lam2):
    if True:
        P = Poly()

        # ---- T1 and T2: the unknown c terms --------------------------------
        def c_terms(T, R, A, B, emit):
            """Loop over the tensor c_{(T,R)}[k]^{d}_{AB}; emit(ds, ks, coef, key)."""
            for label, tensor in basis:
                for ds, cv in tensor.get((A, B), ()):
                    for ks in kcomps:
                        emit(ds, ks, cv, (T, R, label, ks))

        def t1(ds, ks, coef, key):
            for j in range(1, m):
                for e, fv in g.fnz[c][ds[j]]:
                    letters = [(1, ds[0], ks[0])] + [(0, ds[i], ks[i]) for i in range(1, m)]
                    letters[j] = (0, e, ks[j])
                    P.add(letters, -coef * fv, key)
            for e, fv in g.fnz[c][ds[0]]:
                rest = [(0, ds[i], ks[i]) for i in range(1, m)]
                for j in range(len(rest)):
                    letters = [(0, e, ks[0])] + rest[:j] + [(1,) + rest[j][1:]] + rest[j + 1:]
                    P.add(letters, coef * fv, key)

        c_terms(t, r, a, b, t1)

        def t2(sign):
            def emit(ds, ks, coef, key):
                letters = [(1, ds[0], ks[0])] + [(0, ds[i], ks[i]) for i in range(1, m)]
                P.add(letters, sign * coef, key)
            return emit

        for e, fv in g.fnz[b][c]:
            c_terms(t, r, a, e, lambda ds, ks, coef, key, fv=fv: t2(-fv)(ds, ks, coef, key))
        for e, fv in g.fnz[a][c]:
            c_terms(r, t, b, e, lambda ds, ks, coef, key, fv=fv: t2(+fv)(ds, ks, coef, key))

        # ---- T3: a^(n) with a double contraction through f^(m-n) ------------
        for n in range(1, m + 1):
            q = m - n
            chq = g.chain(q + 1)
            for Kt in compositions(sub(add(t, r), (n, n)), n + 1):
                fv = f(n, t, r, Kt)
                if fv == 0:
                    continue
                for D, cv in g.chain(n + 1).get((a, b), ()):
                    for p in range(n + 1):          # slot of J in the chain
                        d1, k1 = D[p], Kt[p]
                        for e, fce in g.fnz[c][d1]:
                            for js in range(n + 1):
                                if js == p:
                                    continue
                                dj, kj = D[js], Kt[js]
                                tot = sub(add(kj, k1), (q, q))
                                if not nonneg(tot):
                                    continue
                                rest = [(0, D[i], Kt[i]) for i in range(n + 1) if i != p and i != js]
                                for L in compositions(tot, q + 1):
                                    gv = f(q, kj, k1, L)
                                    if gv == 0:
                                        continue
                                    for G, chv in chq.get((dj, e), ()):
                                        letters = rest + [(0, G[i], L[i]) for i in range(q + 1)]
                                        P.add_d(letters, -SA.get(n, 1) * fv * cv * fce * gv * chv)

        # ---- T4: i^(m-1) -----------------------------------------------------
        for Kt in compositions(sub(add(t, r), (m - 1, m - 1)), m):
            fv = f(m - 1, t, r, Kt)
            if fv == 0:
                continue
            mom = t
            for p in range(m):
                k1 = sub(Kt[p], (1, 1))
                if nonneg(k1):
                    al = alpha(mom, k1)
                    rest = Kt[:p] + Kt[p + 1:]
                    for D, cv in g.chain(m - 1).get((a, b), ()):
                        letters = [(0, c, k1)] + [(0, D[i], rest[i]) for i in range(m - 1)]
                        P.add_d(letters, -SI * lam2 * al * fv * cv)
                mom = sub(mom, add(Kt[p], (1, 1)))

        # ---- T5: j^(m-1) (moved to the left side, hence the signs) ----------
        jt = g.jtensor(m)
        for sign, Kc, T, R, x in ((-1, g.Kdn[b][c], r, t, a), (+1, g.Kdn[a][c], t, r, b)):
            if Kc == 0:
                continue
            for ks in kcomps:
                bj = bj_scalar(m - 1, T, R, ks)
                if bj == 0:
                    continue
                for D, tv in jt.get(x, ()):
                    letters = [(0, D[i], ks[i]) for i in range(m)]
                    P.add_d(letters, (SJ if m >= 2 else 1) * sign * lam2 * Kc * bj * tv)
        return P


def solve(eqs):
    """Exact Gaussian elimination.

    Returns (solution, free, inconsistent): solution maps each determined unknown
    to a dict {free_unknown: coef, None: const}; free lists undetermined unknowns.
    """
    unknowns = sorted({k for row in eqs for k in row if k is not None},
                      key=lambda k: (isinstance(k, str), repr(k)))
    idx = {k: i for i, k in enumerate(unknowns)}
    nu = len(unknowns)
    rows = set()
    for row in eqs:
        vec = [Fraction(0)] * (nu + 1)
        for k, v in row.items():
            vec[nu if k is None else idx[k]] += v
        lead = next((x for x in vec if x != 0), None)
        if lead is not None:
            rows.add(tuple(x / lead for x in vec))
    rows = [list(v) for v in rows]
    pivots = []
    rk = 0
    for col in range(nu):
        piv = next((i for i in range(rk, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        pv = rows[rk][col]
        rows[rk] = [x / pv for x in rows[rk]]
        for i in range(len(rows)):
            if i != rk and rows[i][col] != 0:
                fac = rows[i][col]
                rows[i] = [x - fac * y for x, y in zip(rows[i], rows[rk])]
        pivots.append(col)
        rk += 1
    inconsistent = any(all(x == 0 for x in row[:nu]) and row[nu] != 0 for row in rows[rk:])
    free = [unknowns[i] for i in range(nu) if i not in pivots]
    sol = {}
    for i, col in enumerate(pivots):
        expr = {None: -rows[i][nu]}
        for j in range(nu):
            if j != col and rows[i][j] != 0:
                expr[unknowns[j]] = -rows[i][j]
        sol[unknowns[col]] = expr
    return sol, free, inconsistent


def zero_label_terms(P, g, m, t, r, a, b, c, basis):
    """Extra terms if J[0] J[K] is NOT assumed tree-level exact (valid for m <= 2).

    Adds to P (= lhs - rhs) the Jtilde-only pieces involving c_{(K,0)}:
      lhs:  f_ab^d {J_d[t+r] J_c[0]}_1
      rhs:  {J_a[t], c_{(r,0)}-term}_1 - {J_b[r], c_{(t,0)}-term}_1   (tree-level action)
    """
    z = (0, 0)
    K = add(t, r)
    for label, tensor in basis:
        for d, fv in g.fnz[a][b]:
            for ds, cv in tensor.get((d, c), ()):
                for ks in compositions(sub(K, (m, m)), m):
                    letters = [(1, ds[0], ks[0])] + [(0, ds[i], ks[i]) for i in range(1, m)]
                    P.add(letters, fv * cv, (K, z, label, ks))
        for sign, x, lx, y, ly in ((-1, a, t, b, r), (+1, b, r, a, t)):
            # sign * {J_x[lx], c_{(ly,0)}[k]_{y c} : dJt Jt.. :}_1
            for ds, cv in tensor.get((y, c), ()):
                for ks in compositions(sub(ly, (m, m)), m):
                    for j in range(m):
                        for e, fv in g.fnz[x][ds[j]]:
                            letters = [(1, ds[0], ks[0])] + [(0, ds[i], ks[i]) for i in range(1, m)]
                            letters[j] = (letters[j][0], e, add(ks[j], lx))
                            P.add(letters, sign * fv * cv, (ly, z, label, ks))


def solve_total(g, m, K, basis=None):
    """Solve for c^(m) at ALL label pairs with t + r = K at once, without assuming
    that J[0] J[K] is tree-level exact (m <= 2; needs c_{(t,0)} = 0 for t < K at
    order m, true when K - (m,m) has a zero... see research/checks/sl3_two_loop.py)."""
    if basis is None:
        basis = chain_basis(g, m)
    kc = None
    eqs = []
    for t in [(x, y) for x in range(K[0] + 1) for y in range(K[1] + 1)]:
        r = sub(K, t)
        kcomps = list(compositions(sub(K, (m, m)), m))
        for a, b, c in product(range(g.dim), repeat=3):
            P = _poly(g, m, t, r, a, b, c, basis, kcomps, -g.lam2 / 3)
            zero_label_terms(P, g, m, t, r, a, b, c, basis)
            eqs.extend(row for row in P.terms.values() if any(v != 0 for v in row.values()))
    return solve(eqs)


def solve_c(g, m, t, r, basis=None):
    """c_p^(m) at labels (t,r) and (r,t).  Returns (values, free, inconsistent)."""
    eqs = equations(g, m, t, r, basis=basis)
    if t != r:
        eqs += equations(g, m, r, t, basis=basis)
    return solve(eqs)


def solve_sparse_exact(rows):
    """Same contract as ``solve`` (solution, free, inconsistent), but rows are reduced one at
    a time as sparse dicts, which is far faster when most equations are redundant."""
    order = lambda k: (isinstance(k, str), repr(k))
    pivots = {}          # key -> row dict (coefficient of key is 1; None = constant)
    created = []
    seen = set()
    inconsistent = False
    for row in rows:
        row = {k: v for k, v in row.items() if v != 0}
        if not row:
            continue
        lead = next(iter(row.values()))
        sig = frozenset((k, v / lead) for k, v in row.items())
        if sig in seen:
            continue
        seen.add(sig)
        while True:
            hit = next((k for k in row if k is not None and k in pivots), None)
            if hit is None:
                break
            fac = row.pop(hit)
            for k, v in pivots[hit].items():
                if k == hit:
                    continue
                nv = row.get(k, 0) - fac * v
                if nv == 0:
                    row.pop(k, None)
                else:
                    row[k] = nv
        keys = [k for k in row if k is not None]
        if not keys:
            if row.get(None, 0) != 0:
                inconsistent = True
            continue
        piv = min(keys, key=order)
        pv = row[piv]
        pivots[piv] = {k: v / pv for k, v in row.items()}
        created.append(piv)
    for piv in reversed(created):            # back-substitution
        row = pivots[piv]
        for k in [k for k in row if k is not None and k != piv and k in pivots]:
            fac = row.pop(k)
            for k2, v in pivots[k].items():
                if k2 == k:
                    continue
                nv = row.get(k2, 0) - fac * v
                if nv == 0:
                    row.pop(k2, None)
                else:
                    row[k2] = nv
    allkeys = {k for row in rows for k in row if k is not None}
    free = sorted((k for k in allkeys if k not in pivots), key=order)
    sol = {}
    for piv, row in pivots.items():
        expr = {None: -row.get(None, 0)}
        for k, v in row.items():
            if k is not None and k != piv:
                expr[k] = -v
        sol[piv] = expr
    return sol, free, inconsistent


# ---------------------------------------------------------------------------------------
# Fast exact solving.  Profiling showed ~95% of a large run inside Fraction arithmetic in the
# elimination.  solve_sparse therefore eliminates modulo the Mersenne prime 2^127 - 1 with
# plain integers, reconstructs the rational solution, and then VERIFIES it exactly by
# substituting it into every original equation.  The result is therefore exact, not
# probabilistic; if reconstruction or verification fails (or the system looks inconsistent)
# it falls back to the all-rational routine above.

_P = (1 << 127) - 1
_BOUND = 1 << 62            # numerators and denominators below 2^62 are reconstructed uniquely


def _to_mod(v, _cache={}):
    r = _cache.get(v)
    if r is None:
        if isinstance(v, int):
            r = v % _P
        else:
            r = v.numerator * pow(v.denominator, -1, _P) % _P
        _cache[v] = r
    return r


def _reconstruct(x, _cache={}):
    """The rational n/d with |n|, d < 2^62 and n = x d (mod P), or None."""
    r = _cache.get(x)
    if r is None:
        r0, r1, t0, t1 = _P, x, 0, 1
        while r1 >= _BOUND:
            q = r0 // r1
            r0, r1, t0, t1 = r1, r0 - q * r1, t1, t0 - q * t1
        if t1 == 0 or abs(t1) >= _BOUND:
            r = False
        else:
            r = Fraction(r1, t1)
        _cache[x] = r
    return r if r is not False else None


def _solve_mod(rows):
    order = lambda k: (isinstance(k, str), repr(k))
    pivots, created, seen = {}, [], set()
    for row in rows:
        row = {k: _to_mod(v) for k, v in row.items()}
        row = {k: v for k, v in row.items() if v}
        if not row:
            continue
        inv = pow(next(iter(row.values())), -1, _P)
        sig = frozenset((k, v * inv % _P) for k, v in row.items())
        if sig in seen:
            continue
        seen.add(sig)
        while True:
            hit = next((k for k in row if k is not None and k in pivots), None)
            if hit is None:
                break
            fac = row.pop(hit)
            get = row.get
            for k, v in pivots[hit].items():
                if k == hit:
                    continue
                nv = (get(k, 0) - fac * v) % _P
                if nv:
                    row[k] = nv
                else:
                    row.pop(k, None)
        keys = [k for k in row if k is not None]
        if not keys:
            if row.get(None, 0):
                return None                      # looks inconsistent: let the exact routine decide
            continue
        piv = min(keys, key=order)
        inv = pow(row[piv], -1, _P)
        pivots[piv] = {k: v * inv % _P for k, v in row.items()}
        created.append(piv)
    for piv in reversed(created):
        row = pivots[piv]
        for k in [k for k in row if k is not None and k != piv and k in pivots]:
            fac = row.pop(k)
            for k2, v in pivots[k].items():
                if k2 == k:
                    continue
                nv = (row.get(k2, 0) - fac * v) % _P
                if nv:
                    row[k2] = nv
                else:
                    row.pop(k2, None)
    return pivots


def verify_solution(rows, sol):
    """True iff every equation vanishes identically (in the free unknowns) on the solution."""
    seen = set()
    for row in rows:
        sig = frozenset(row.items())
        if sig in seen:
            continue
        seen.add(sig)
        acc = {}
        for k, v in row.items():
            if v == 0:
                continue
            if k is None or k not in sol:
                acc[k] = acc.get(k, 0) + v
            else:
                for k2, v2 in sol[k].items():
                    acc[k2] = acc.get(k2, 0) + v * v2
        if any(x != 0 for x in acc.values()):
            return False
    return True


def solve_sparse(rows, verify=True):
    """Exact solution of the linear system: (solution, free, inconsistent), as ``solve``.

    Modular elimination + rational reconstruction + exact verification (see above).
    ``verify=False`` skips the final substitution check (the answer is then correct only with
    overwhelming probability); the default keeps the result rigorous."""
    rows = rows if isinstance(rows, list) else list(rows)
    pivots = _solve_mod(rows)
    if pivots is None:
        return solve_sparse_exact(rows)
    order = lambda k: (isinstance(k, str), repr(k))
    sol = {}
    for piv, row in pivots.items():
        expr = {None: Fraction(0)}
        for k, v in row.items():
            if k == piv:
                continue
            q = _reconstruct((-v) % _P)
            if q is None:
                return solve_sparse_exact(rows)
            expr[k] = q
        sol[piv] = expr
    if verify and not verify_solution(rows, sol):
        return solve_sparse_exact(rows)
    allkeys = {k for row in rows for k in row if k is not None}
    free = sorted((k for k in allkeys if k not in pivots), key=order)
    return sol, free, False
