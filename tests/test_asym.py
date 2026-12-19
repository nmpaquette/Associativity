"""SU(N) with 8 flavours F + F* and one antisymmetric flavour wedge^2 F + wedge^2 F*
(Theory(N, matter='asym')): anomaly-free without the axion for every N, C_A - T(R) = -12."""
import os
import random
import sys
from fractions import Fraction as Fr
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assoc import kpq, matter
from assoc.symbolic import canonical, contract, ope_terms
from assoc.theory import Theory, from_spec



def test_asym_anomaly():
    """lambda^2 = 0 and nu = -12 for N = 2..5, from the actual representation matrices; the index
    T(R) = 16 + 2 (N - 2); other numbers of flavours are refused for N >= 4."""
    for N in (2, 3, 4, 5):
        T = Theory(N, matter='asym')
        assert T.lam_sq == 0 and T.nu == -12 and T.nf == 8, repr(T)
        rep = T.rep
        assert rep.TR == 16 + 2 * (N - 2) and rep.dim == 16 * N + N * (N - 1)
        assert len(set(rep.labels)) == rep.dim
        # the pairing is symmetric and invariant:  rho_a^k_i R_kj + rho_a^k_j R_ik = 0
        R = {(i, j): v for i, lst in rep.Rdn.items() for j, v in lst}
        assert all(R[(j, i)] == v for (i, j), v in R.items())
        for a in range(T.g.dim):
            acc = {}
            for i in range(rep.dim):
                for k, v in rep.rho[a][i]:
                    for j, rv in rep.Rdn[k]:
                        acc[(i, j)] = acc.get((i, j), 0) + v * rv
                        acc[(j, i)] = acc.get((j, i), 0) + v * rv
            assert not any(acc.values())
        # a representation:  [rho_a, rho_b] = f_ab^c rho_c  (on sampled pairs)
        g = T.g
        dense = lambda a: {(j, i): v for i in range(rep.dim) for j, v in rep.rho[a][i]}
        rnd = random.Random(N)
        for a, b in rnd.sample(list(product(range(g.dim), repeat=2)), min(12, g.dim ** 2)):
            A, B = dense(a), dense(b)
            comm = {}
            for (i, k), v in A.items():
                for j in range(rep.dim):
                    if (k, j) in B:
                        comm[(i, j)] = comm.get((i, j), 0) + v * B[(k, j)]
                    if (j, i) in B:
                        comm[(j, k)] = comm.get((j, k), 0) - B[(j, i)] * v
            for c, fv in g.fnz[a][b]:
                for ij, v in dense(c).items():
                    comm[ij] = comm.get(ij, 0) - fv * v
            assert not any(comm.values()), (N, a, b)
    T = Theory(4, matter='asym')
    assert T.matter_labels[64] == 'A9_1_2' and T.matter_index('asym', (0, 1)) == 64
    assert T.matter_labels[T.matter_index(8, (2, 3), bar=True)] == 'Ab9_3_4'
    assert T.matter_index(2, 1, bar=True) == Theory(4).matter_index(2, 1, bar=True)
    assert repr(from_spec('sl:4:asym')) == repr(T) and 'no axion' in repr(T)
    for N, nf in ((4, 7), (5, 9)):
        try:
            Theory(N, nf=nf, matter='asym')
            assert False
        except ValueError:
            pass
    for bad in (dict(family='so'), dict(family='sp')):
        try:
            Theory(8, matter='asym', **bad)
            assert False
        except ValueError:
            pass
    assert Theory(3, nf=5, matter='asym').lam_sq == Theory(3, nf=6).lam_sq == 3
    print("ok test_asym_anomaly (N = 2..5)")


def _relabel(poles, perm):
    """rename the matter indices of an OPE with perm[i] = (new index, sign)"""
    out = {}
    for pole, el in poles.items():
        d = {}
        for mono, v in el.items():
            new, sg = [], 1
            for typ, idx, k, nd in mono:
                if typ in ('M', 'Mt'):
                    idx, s = perm[idx]
                    sg *= s
                new.append((typ, idx, k, nd))
            new = tuple(new)
            d[new] = d.get(new, 0) + sg * v
        out[pole] = d
    return out


def test_asym_reductions():
    """N = 2: wedge^2 F is trivial, so the J J and Jt J OPEs are those of SU(2) with 8 flavours.
    N = 3: wedge^2 F = F* (e_i ^ e_j = eps_ijk e*_k), so they are those of SU(3) with 9 flavours
    after renaming the matter indices of the ninth flavour."""
    n = 0
    A2, B2 = Theory(2, matter='asym'), Theory(2, nf=8)
    A3, B3 = Theory(3, matter='asym'), Theory(3, nf=9)
    # N = 3: e_1^e_2 -> e*_3, e_1^e_3 -> -e*_2, e_2^e_3 -> e*_1, and the dual basis likewise
    perm = {i: (i, 1) for i in range(48)}
    for s, (comp, sg) in enumerate(((2, 1), (1, -1), (0, 1))):
        perm[A3.matter_index(8, s)] = (B3.matter_index(8, comp, bar=True), sg)
        perm[A3.matter_index(8, s, bar=True)] = (B3.matter_index(8, comp), sg)
    cases = ((A2, B2, None, ((1, (1, 1), (1, 1)), (2, (2, 1), (1, 2)), (2, (2, 1), (2, 2)), (3, (2, 1), (1, 2))), None),
             (A3, B3, perm, ((1, (1, 1), (1, 1)), (2, (2, 1), (1, 2))), 10))
    for A, B, pm, sets, cap in cases:
        d = A.g.dim
        pairs = [(a, b) for a in range(d) for b in range(d)]
        if cap:
            pairs = random.Random(5).sample(pairs, cap)
        for m, t, r in sets:
            for a, b in pairs:
                for typ in ('J', 'Jt'):
                    x = A.ope((typ, a, t), ('J', b, r), m)
                    y = B.ope((typ, a, t), ('J', b, r), m)
                    assert x['prefactor'] == y['prefactor']
                    xp = _relabel(x['poles'], pm) if pm else x['poles']
                    assert canonical(xp) == canonical(y['poles']), (A, typ, m, t, r, a, b)
                    n += sum(len(v) for v in y['poles'].values())
    # N = 3 sees the ninth flavour: some J J terms contain its matter fields
    x = A3.ope(('J', 0, (1, 1)), ('J', 2, (1, 1)), 1)['poles']
    assert any(l[0] == 'M' and l[1] >= 48 for el in x.values() for k in el for l in k)
    assert n > 3000, n
    print(f"ok test_asym_reductions ({n} terms)")


def test_asym_symbolic_equals_components():
    """SU(4): contracting the open-index terms with the theory's tensors reproduces Theory.ope term
    by term for J J, including the matter-bilinear a_* terms of both kinds of flavour, and Jt J."""
    T = Theory(4, matter='asym')
    d = T.g.dim
    rnd = random.Random(2)
    pairs = [(0, 3), (3, 0), (12, 13)] + rnd.sample([(a, b) for a in range(d) for b in range(d)], 5)
    n = nm = 0
    for m, t, r in ((1, (1, 1), (1, 1)), (2, (2, 1), (1, 2)), (2, (2, 1), (2, 2))):
        terms = ope_terms(m, ('J', t), ('J', r))
        tj = ope_terms(m, ('Jt', t), ('J', r))
        for a, b in pairs:
            ref = canonical(T.ope(('J', a, t), ('J', b, r), m)['poles'])
            assert contract(terms, T, a, b) == ref, (m, t, r, a, b)
            assert not any(f[0] in ('E', 'F') for el in ref.values() for k in el for f in k)
            n += sum(len(v) for v in ref.values())
            nm += sum(1 for el in ref.values() for k in el if k[0][0] == 'M' and k[0][1] >= 64)
            ref = canonical(T.ope(('Jt', a, t), ('J', b, r), m)['poles'])
            assert contract(tj, T, a, b) == ref
            n += sum(len(v) for v in ref.values())
    assert n > 3000 and nm > 100, (n, nm)
    print(f"ok test_asym_symbolic_equals_components ({n} terms, {nm} with fields of the antisymmetric flavour)")


def _matter_rows(seed=4, per=6):
    """One-loop Jacobi identities (Mt M J), (M J J), (Mt J J), (M Mt J), (J M Mt) at SU(4) with the
    first matter field in the antisymmetric flavour and the second in either kind, sampled.
    Returns the equations that do not hold identically, and the number of triples."""
    T = Theory(4, matter='asym')
    P = T.make(T.g, 1)
    rnd = random.Random(seed)
    labels = [(0, 0), (1, 0), (0, 1), (1, 1)]
    anti, fund = (T.nf,), (0, T.nf)
    rows, n = [], 0
    for ty in (('Mt', 'M', 'J'), ('M', 'J', 'J'), ('Mt', 'J', 'J'), ('M', 'Mt', 'J'), ('J', 'M', 'Mt')):
        for labs in product(labels, repeat=3):
            gl, seen = [], 0
            for x, l in zip(ty, labs):
                if x in ('M', 'Mt'):
                    gl.append(P.gens(x, [l], flavours=fund if seen else anti))
                    seen += 1
                else:
                    gl.append(P.gens(x, [l]))
            trip = list(product(*gl))
            trip = rnd.sample(trip, min(per, len(trip)))
            n += len(trip)
            rows += P.equations(trip)
    return rows, n


def test_asym_matter_one_loop():
    """The matter identities hold at one loop for the new fields with the sign conventions fixed for
    fundamentals (assoc/matter.py); they fail if any one of the five signs is flipped."""
    rows, n = _matter_rows()
    assert not rows and n > 1500, (len(rows), n)      # the engine returns only the components that do not vanish
    failed = []
    for name in ('SX', 'SA', 'SO', 'SD', 'SH'):
        old = getattr(matter, name)
        setattr(matter, name, -old)
        try:
            if _matter_rows()[0]:
                failed.append(name)
        finally:
            setattr(matter, name, old)
    assert failed == ['SX', 'SA', 'SO', 'SD', 'SH'], failed
    print(f"ok test_asym_matter_one_loop ({n} triples; controls {', '.join(failed)} fail)")


def _jjj(T, m, total, sample, seed=1):
    """number of non-zero coefficients, by order, of the complete J J J Jacobi identity through m
    loops at label total `total` (as checks/sufficiency.py), b and c from the K, P, Q formulas"""
    alg = T._det.P(m + 1).alg
    rnd = random.Random(seed)
    bad = {}
    box = [(x, y) for x in range(total[0] + 1) for y in range(total[1] + 1)]
    for t in box:
        for r in box:
            s = (total[0] - t[0] - r[0], total[1] - t[1] - r[1])
            if min(s) < 0 or not t <= r <= s:
                continue
            for a, b, c in rnd.sample(list(product(range(T.g.dim), repeat=3)), sample):
                for el in alg.jacobi(('J', a, t), ('J', b, r), ('J', c, s), 2 * m).values():
                    for (mono, u), v in el.items():
                        bad[alg.w(mono) // 2] = bad.get(alg.w(mono) // 2, 0) + 1
    return bad


def test_asym_jjj():
    """SU(4), two loops, label total (3,3), sampled colours: every component of the J J J Jacobi
    identity vanishes with b, c on the single chain K (lambda = 0); it does not if the two-loop K
    sector is scaled by 11/10.  (Longer runs: checks/logs/log_sufficiency_asym.txt.)"""
    assert _jjj(Theory(4, matter='asym'), 2, (3, 3), 2) == {}
    orig = kpq._coefficients
    def broken(n, t, r, ks):
        res = orig(n, t, r, ks)
        if n != 2:
            return res
        scale = lambda x: {k: scale(v) for k, v in x.items()} if isinstance(x, dict) else x * Fr(11, 10)
        out = {pole: dict(res[pole]) for pole in ('B', 'C')}
        for pole in ('B', 'C'):
            out[pole]['K'] = scale(res[pole]['K'])
        return out
    kpq._coefficients = broken
    try:
        bad = _jjj(Theory(4, matter='asym'), 2, (3, 3), 2)
    finally:
        kpq._coefficients = orig
    assert set(bad) == {2} and bad[2] > 0, bad
    print(f"ok test_asym_jjj (control: {bad[2]} non-zero coefficients at order 2)")


if __name__ == "__main__":
    import time
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"     [{time.time()-t0:.1f}s]")
