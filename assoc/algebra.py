"""Exact Lie-algebra data: structure constants, trace form, and the chains K^{d_1...d_n}_{ab}.

Conventions (paper eq. (3.14) and appendix B)
---------------------------------------------
[t_a, t_b] = f_ab^c t_c,   K_ab = tr_fund(t_a t_b),   K^ab = inverse.
With these, K^{cd} f^a_{c e} f^e_{d b} = 2 h^vee delta^a_b  (B.27) and, for su(2)
in the basis f_abc = epsilon_abc, K^ab = -2 delta^ab as in the paper.

    K^{d_1...d_n}_{ab} = - f^{d_1}_{a e_1} K^{e_1 e_2} f^{d_2}_{e_2 e_3} ... f^{d_n}_{e b}

so that K^{d}_{ab} = -f_ab^d and the empty chain is -K_ab.

A rational (Chevalley-type) basis of sl(N) is used so that everything is exact.
"""

from fractions import Fraction
from itertools import product


def _mat(n):
    return [[Fraction(0)] * n for _ in range(n)]


def _mul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _tr(A):
    return sum(A[i][i] for i in range(len(A)))


def _inverse(M):
    n = len(M)
    A = [list(M[i]) + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if A[i][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        A[c] = [x / piv for x in A[c]]
        for i in range(n):
            if i != c and A[i][c] != 0:
                fac = A[i][c]
                A[i] = [x - fac * y for x, y in zip(A[i], A[c])]
    return [row[n:] for row in A]


class LieAlgebra:
    def __init__(self, name, gens, hvee, lam2, trace_scale=1):
        self.name = name
        self.gens = gens
        self.dim = d = len(gens)
        self.hvee = hvee
        self.lam2 = None if lam2 is None else Fraction(lam2)   # Tr_adj X^4 = lam2 (tr_fund X^2)^2
        self.Kdn = [[Fraction(trace_scale) * _tr(_mul(x, y)) for y in gens] for x in gens]
        self.Kup = _inverse(self.Kdn)
        # f[a][b][c] = f_ab^c
        self.f = [[[Fraction(0)] * d for _ in range(d)] for _ in range(d)]
        for a, b in product(range(d), repeat=2):
            ab, ba = _mul(gens[a], gens[b]), _mul(gens[b], gens[a])
            comm = [[x - y for x, y in zip(r1, r2)] for r1, r2 in zip(ab, ba)]
            low = [Fraction(trace_scale) * _tr(_mul(comm, g)) for g in gens]
            for c in range(d):
                self.f[a][b][c] = sum(low[e] * self.Kup[e][c] for e in range(d))
        # sparse f: fnz[a][b] = [(c, f_ab^c)]
        self.fnz = [[[(c, v) for c, v in enumerate(self.f[a][b]) if v != 0] for b in range(d)]
                    for a in range(d)]
        # step[d] = list of (e, b, sum_e' K^{e e'} f_{e' b}^d)
        self._step = []
        for dd in range(d):
            ent = []
            for e, b in product(range(d), repeat=2):
                v = sum(self.Kup[e][e2] * self.f[e2][b][dd] for e2 in range(d))
                if v != 0:
                    ent.append((e, b, v))
            self._step.append(ent)
        # C_A defined by eq. (B.27):  K^{cd} f^a_{ce} f^e_{db} = C_A delta^a_b  (= 2 h^vee when K is the
        # trace in the defining representation of sl(N); for so(n), sp(N) it depends on that choice of K)
        self.CA = sum(self.Kup[c][dd] * self.f[c][e][a] * self.f[dd][a][e]
                      for a in range(d) for c in range(d) for dd in range(d) if self.Kup[c][dd] != 0
                      for e in range(d)) / d
        if hvee is None:
            self.hvee = self.CA / 2
        self._chains = {0: {(a, b): [((), -self.Kdn[a][b])]
                            for a, b in product(range(d), repeat=2) if self.Kdn[a][b] != 0}}
        self._jt = {}

    def chain(self, n):
        """dict (a,b) -> list of (ds, value) with value = K^{d_1..d_n}_{ab} != 0."""
        if n not in self._chains:
            prev = self.chain(n - 1)
            acc = {}
            for (a, e), lst in prev.items():
                for ds, v in lst:
                    for dd in range(self.dim):
                        for e2, b, s in self._step[dd]:
                            if e2 == e:
                                key = (a, b, ds + (dd,))
                                acc[key] = acc.get(key, 0) + v * s
            out = {}
            for (a, b, ds), v in acc.items():
                if v != 0:
                    out.setdefault((a, b), []).append((ds, v))
            self._chains[n] = out
        return self._chains[n]

    def jtensor(self, n):
        """dict x -> list of (ds, value), value = K^{d_1 e} K^{d_2..d_n}_{e x}  (n >= 1)."""
        if n not in self._jt:
            acc = {}
            for (e, x), lst in self.chain(n - 1).items():
                for ds, v in lst:
                    for d1 in range(self.dim):
                        if self.Kup[d1][e] != 0:
                            key = (x, (d1,) + ds)
                            acc[key] = acc.get(key, 0) + self.Kup[d1][e] * v
            out = {}
            for (x, ds), v in acc.items():
                if v != 0:
                    out.setdefault(x, []).append((ds, v))
            self._jt[n] = out
        return self._jt[n]

    def ptensor(self, m, p):
        """P_p of assoc/kpq.py:  K^{d_1 e} K_{ea}^{d_2..d_p} K^{d_{p+1} f} K_{fb}^{d_{p+2}..d_m}
        (1 <= p < m), as dict (a, b) -> {(d_1..d_m): value}."""
        key = ('P', m, p)
        if key not in self._jt:
            left, right = self.jtensor(p), self.jtensor(m - p)
            self._jt[key] = {(a, b): {dl + dr: vl * vr for dl, vl in la for dr, vr in rb}
                             for a, la in left.items() for b, rb in right.items()}
        return self._jt[key]

    def qtensor(self, m, p):
        """Q_p of assoc/kpq.py:  K_ab^{d_1..d_p} K^{d_{p+1} e} K^{d_m f} K_{ef}^{d_{p+2}..d_{m-1}}
        (0 <= p <= m - 2), as dict (a, b) -> {(d_1..d_m): value}."""
        key = ('Q', m, p)
        if key not in self._jt:
            closed = {}
            for (e, f), lst in self.chain(m - p - 2).items():
                ups_e = [(d1, self.Kup[d1][e]) for d1 in range(self.dim) if self.Kup[d1][e] != 0]
                ups_f = [(d2, self.Kup[d2][f]) for d2 in range(self.dim) if self.Kup[d2][f] != 0]
                for mid, v in lst:
                    for d1, u1 in ups_e:
                        for d2, u2 in ups_f:
                            k = (d1,) + mid + (d2,)
                            closed[k] = closed.get(k, 0) + u1 * u2 * v
            closed = [(k, v) for k, v in closed.items() if v != 0]
            self._jt[key] = {ab: {dl + dr: vl * vr for dl, vl in lst for dr, vr in closed}
                             for ab, lst in self.chain(p).items()}
        return self._jt[key]


def sl(N):
    """sl(N) in the basis {E_ij (i != j), H_i = E_ii - E_{i+1,i+1}}; axion-only lam2."""
    gens = []
    for i, j in product(range(N), repeat=2):
        if i != j:
            g = _mat(N)
            g[i][j] = Fraction(1)
            gens.append(g)
    for i in range(N - 1):
        g = _mat(N)
        g[i][i], g[i + 1][i + 1] = Fraction(1), Fraction(-1)
        gens.append(g)
    dim = N * N - 1
    # Axion-only anomaly cancellation needs Tr_adj X^4 = lambda^2 (tr_fund X^2)^2, which holds
    # only for sl2 (lambda^2 = 8) and sl3 (lambda^2 = 9).  For N > 3 lam2 is None: the algebra
    # can still be used for colour tensors, and with matter by passing lam2 explicitly.
    lam2 = Fraction(10 * N * N, dim + 2) if N <= 3 else None
    return LieAlgebra(f"sl{N}", gens, N, lam2)


def trace_basis(g, m):
    """All invariant tensors T^{d_1..d_m}_{ab} of sl(N) built from fundamental traces.

    One tensor per fixed-point-free permutation of the m+2 slots (a, b, d_1..d_m):
    the product over cycles of tr(t_x t_y ...), with the d indices raised by K^{..}.
    These span the invariants; they need not be linearly independent.
    Returns a list of (label, {(a,b): [(ds, value)]}), label = the cycle structure.
    """
    from itertools import permutations
    n = m + 2
    dim = g.dim
    N = len(g.gens[0])
    ident = [[Fraction(int(i == j)) for j in range(N)] for i in range(N)]
    out = []
    seen = set()
    for perm in permutations(range(n)):
        if any(perm[i] == i for i in range(n)):
            continue
        cycles, done = [], set()
        for i in range(n):
            if i not in done:
                cyc, j = [], i
                while j not in done:
                    done.add(j)
                    cyc.append(j)
                    j = perm[j]
                cycles.append(tuple(cyc))
        cycles = tuple(cycles)
        if cycles in seen:
            continue
        seen.add(cycles)
        # lower-index tensor as a product of cycle traces
        low = {(): Fraction(1)}
        slots = []
        for cyc in cycles:
            tr_tab = {}
            def rec(pos, mat, idx):
                if pos == len(cyc):
                    v = _tr(mat)
                    if v != 0:
                        tr_tab[idx] = v
                    return
                for x in range(dim):
                    rec(pos + 1, _mul(mat, g.gens[x]), idx + (x,))
            rec(0, ident, ())
            low = {i1 + i2: v1 * v2 for i1, v1 in low.items() for i2, v2 in tr_tab.items()}
            slots.extend(cyc)
        # reorder to (a, b, d_1..d_m) and raise the d's
        cur = {}
        for idx, v in low.items():
            full = [None] * n
            for s_, x in zip(slots, idx):
                full[s_] = x
            cur[tuple(full)] = v
        for pos in range(2, n):
            nxt = {}
            for idx, v in cur.items():
                for d in range(dim):
                    kv = g.Kup[idx[pos]][d]
                    if kv != 0:
                        key = idx[:pos] + (d,) + idx[pos + 1:]
                        nxt[key] = nxt.get(key, 0) + v * kv
            cur = nxt
        tensor = {}
        for idx, v in cur.items():
            if v != 0:
                tensor.setdefault(idx[:2], []).append((idx[2:], v))
        out.append((cycles, tensor))
    return out


def su2_eps():
    """su(2) in the paper's appendix-B basis: f_abc = epsilon_abc, K^{ab} = -2 delta^{ab}.

    Realised by the 3x3 matrices (T_a)_{bc} = -epsilon_{abc}, which obey
    [T_a, T_b] = epsilon_{abc} T_c; their trace form is
    4x the fundamental su(2) one, hence trace_scale = 1/4.
    """
    def eps(a, b, c):
        return (a - b) * (b - c) * (c - a) // 2 if len({a, b, c}) == 3 else 0
    gens = [[[Fraction(-eps(a, b, c)) for c in range(3)] for b in range(3)] for a in range(3)]
    return LieAlgebra("su2(eps)", gens, 2, 8, trace_scale=Fraction(1, 4))


def so(n):
    """so(n) in the basis L_ij = E_ij - E_ji (i < j); K_ab = trace in the vector representation.
    lam2 is None: use assoc.theory to find the anomaly-free matter content."""
    gens = []
    for i in range(n):
        for j in range(i + 1, n):
            m = _mat(n)
            m[i][j], m[j][i] = Fraction(1), Fraction(-1)
            gens.append(m)
    return LieAlgebra(f"so{n}", gens, None, None)


def sp(N):
    """sp(N) (rank N, 2N x 2N matrices X with X^T Omega + Omega X = 0); K_ab = trace in the
    2N-dimensional representation.  lam2 is None, as for so(n)."""
    def E(*entries):
        m = _mat(2 * N)
        for i, j, v in entries:
            m[i][j] += Fraction(v)
        return m
    gens = []
    for i in range(N):
        for j in range(N):
            gens.append(E((i, j, 1), (N + j, N + i, -1)))
    for i in range(N):
        for j in range(i, N):
            gens.append(E((i, N + j, 1)) if i == j else E((i, N + j, 1), (j, N + i, 1)))
            gens.append(E((N + i, j, 1)) if i == j else E((N + i, j, 1), (N + j, i, 1)))
    return LieAlgebra(f"sp{N}", gens, None, None)


def quartic_anomaly(g, samples=8, seed=7):
    """Fit  Tr_adj X^4 = alpha Tr_def X^4 + beta K(X,X)^2  on random X (K = the algebra's form,
    'def' = its defining matrices), exactly.  Returns (alpha, beta, kappa): if Tr_def X^4 is itself
    kappa K(X,X)^2 (one-dimensional quartic invariants) alpha is None and beta is the full coefficient
    of Tr_adj X^4; otherwise kappa is None.  Raises if the fit fails on the remaining samples."""
    import random
    rnd = random.Random(seed)
    d = g.dim
    n = len(g.gens[0])
    data = []
    for _ in range(samples):
        x = [Fraction(rnd.randint(-3, 3)) for _ in range(d)]
        X = _mat(n)
        for a in range(d):
            if x[a]:
                for i in range(n):
                    for j in range(n):
                        X[i][j] += x[a] * g.gens[a][i][j]
        A = [[sum(x[a] * g.f[a][b][c] for a in range(d) if x[a]) for b in range(d)] for c in range(d)]
        X2, A2 = _mul(X, X), _mul(A, A)
        data.append((_tr(_mul(A2, A2)), _tr(_mul(X2, X2)), sum(x[a] * x[b] * g.Kdn[a][b] for a in range(d) for b in range(d)) ** 2))
    if all(q * data[0][2] == data[0][1] * k2 for _, q, k2 in data):          # Tr_def X^4 ~ K^2
        kappa = data[0][1] / data[0][2]
        beta = data[0][0] / data[0][2]
        assert all(t == beta * k2 for t, _, k2 in data), "Tr_adj X^4 is not proportional to K^2"
        return None, beta, kappa
    (t1, q1, k1), (t2, q2, k2) = next((u, v) for i, u in enumerate(data) for v in data[i + 1:] if u[1] * v[2] != v[1] * u[2])
    det = q1 * k2 - q2 * k1
    alpha, beta = (t1 * k2 - t2 * k1) / det, (q1 * t2 - q2 * t1) / det
    assert all(t == alpha * q + beta * k for t, q, k in data), "quartic fit failed"
    return alpha, beta, None
