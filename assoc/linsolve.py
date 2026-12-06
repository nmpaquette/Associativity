"""Exact linear solving over the rationals.

The associativity (Jacobi) identities are linear in the unknown OPE coefficients.  A system is a
list of rows; each row is a dict {unknown: coefficient, None: constant} that must vanish.  Every
solver returns

    (solution, free, inconsistent)

where ``solution`` maps each determined unknown to {free unknown: coefficient, None: constant},
``free`` lists the unknowns left undetermined, and ``inconsistent`` says whether some row reduces
to "non-zero constant = 0".

    solve               dense Gaussian elimination with Fractions; fine for small systems
    solve_sparse_exact  the same with sparse rows; much faster when most rows are redundant
    solve_sparse        the one to use for large systems: elimination modulo a prime, rational
                        reconstruction, then an exact check of the answer against every row
"""

from fractions import Fraction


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
# Fast exact solving.  Almost all the time of a large run goes into Fraction arithmetic during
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
