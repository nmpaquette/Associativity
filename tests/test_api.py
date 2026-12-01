"""The public scalar API (assoc.api) against the OPE tables used by the general engine.

assoc/paper.py assembles the J J, Jt J, E J, F J OPEs with its own copy of the section-3.2
formulas; here the same OPE elements are rebuilt from assoc.api and must agree term by term.
Also: tree-level reductions and the quoted examples of the corrected i.
"""
from fractions import Fraction as Fr
from itertools import product

from assoc import api
from assoc.algebra import su2_eps
from assoc.fcoeff import add
from assoc.paper import Paper

g = su2_eps()
N = 2
P = Paper(g, N)
LAB = [(x, y) for x in range(4) for y in range(4) if 1 <= x + y <= 4]
Jt = P.Jt


def _put(el, letters, v):
    if v == 0:
        return
    key = P.alg.sort(letters)
    el[key] = el.get(key, 0) + v
    if el[key] == 0:
        del el[key]


def _known(el, pred):
    return {m: v for (m, u), v in el.items() if u is None and pred(m)}


def test_tree_level():
    for t, r in product(LAB, LAB):
        K = add(t, r)
        k1 = (K[0] - 1, K[1] - 1)
        assert api.f(0, t, r, (K,)) == -1
        if min(k1) >= 0:
            # the colour tensor at m = 0 is the empty chain -K_ab, hence the sign relative to (2.12)
            assert api.i(0, t, r, (k1,)) == -(r[0] * t[1] - r[1] * t[0]) == api.i(0, t, r, (k1,), printed=True)
            assert api.j(0, t, r, (k1,)) == Fr(t[1] * r[0] - t[0] * r[1], t[0] + t[1])
        assert api.l(0, t, r, (K,)) == 1 and api.k(0, t, r, (K,)) == 1 + Fr(r[0] + r[1], t[0] + t[1] + 2)
        assert api.h1(0, t, r, (K,)) == t[0] + t[1] and api.g(0, t, r, (K,)) == K[0] + K[1]
    print("ok test_tree_level")


def test_corrected_i_examples():
    z = (0, 0)
    assert api.i(1, (1, 1), (1, 1), (z, z)) == Fr(-2, 3)
    assert api.i(1, (2, 0), (0, 2), (z, z)) == Fr(4, 3)
    assert api.i(1, (1, 0), (1, 2), (z, z)) == 0
    assert api.i(1, (1, 1), (1, 1), (z, z), printed=True) == 0
    assert api.i(3, (0, 4), (4, 0), (z, z, z, z)) == Fr(1, 3)
    print("ok test_corrected_i_examples")


def test_JtJ_EJ_FJ_tables():
    n_terms = 0
    for t, r in product(LAB, LAB):
        for a, b in product(range(g.dim), repeat=2):
            exp = {}
            for m in range(N + 1):
                for ks in api.support("f", m, t, r):
                    for D, cv in g.chain(m + 1).get((a, b), ()):
                        _put(exp, [Jt(D[i], ks[i]) for i in range(m + 1)], api.f(m, t, r, ks) * cv)
            got = _known(P.alg._table(('Jt', a, t), ('J', b, r)).get(1, {}), lambda m: True)
            assert got == exp
            n_terms += len(exp)
        for b in range(g.dim):
            ej, fj1, fj2 = {}, {}, {}
            for m in range(N):                       # order m+1 in the engine's counting
                for ks in api.support("j", m, t, r):
                    for D, tv in g.jtensor(m + 1).get(b, ()):
                        _put(ej, [Jt(D[i], ks[i]) for i in range(m + 1)], P.lam2 * api.j(m, t, r, ks) * tv)
                for ks in api.support("k", m, t, r):
                    for D, tv in g.jtensor(m + 1).get(b, ()):
                        _put(fj2, [Jt(D[i], ks[i]) for i in range(m + 1)], P.lam2 * api.k(m, t, r, ks) * tv)
                        _put(fj1, [Jt(D[0], ks[0], 1)] + [Jt(D[i], ks[i]) for i in range(1, m + 1)],
                             P.lam2 * api.l(m, t, r, ks) * tv)
            assert _known(P.alg._table(('E', t), ('J', b, r)).get(1, {}), lambda m: True) == ej
            tab = P.alg._table(('F', t), ('J', b, r))
            assert _known(tab.get(1, {}), lambda m: True) == fj1 and _known(tab.get(2, {}), lambda m: True) == fj2
            n_terms += len(ej) + len(fj1) + len(fj2)
    assert n_terms > 1000
    print(f"ok test_JtJ_EJ_FJ_tables ({n_terms} terms)")


def test_JJ_table():
    has = lambda typ: (lambda mono: any(l[0][0] == typ for l in mono))
    loops = lambda mono: any(l[0][0] == 'Jt' for l in mono)
    n_terms = 0
    for t, r in product(LAB, LAB):
        for a, b in product(range(g.dim), repeat=2):
            eJ, eF, eE1, eE2 = {}, {}, {}, {}
            for m in range(1, N + 1):
                ch = g.chain(m).get((a, b), ())
                for ks in api.support("a", m, t, r):
                    av = api.a(m, t, r, ks)
                    for D, cv in g.chain(m + 1).get((a, b), ()):
                        for p in range(m + 1):
                            # d_1 sits in chain position p: the J carries D[p], k_1; the rest in order
                            others = [i for i in range(m + 1) if i != p]
                            letters = [(('J', D[p], ks[0]), 0)] + [Jt(D[i], ks[1 + q]) for q, i in enumerate(others)]
                            _put(eJ, letters, av[p] * cv)
                for ks in api.support("i", m, t, r):
                    for D, cv in ch:
                        _put(eF, [(('F', ks[0]), 0)] + [Jt(D[i], ks[i + 1]) for i in range(m)], api.i(m, t, r, ks) * cv)
                for ks in api.support("g", m, t, r):
                    gv, h1v, h2v = api.g(m, t, r, ks), api.h1(m, t, r, ks), api.h2(m, t, r, ks)
                    rest = ks[1:]
                    for D, cv in ch:
                        Jts = [Jt(D[i], rest[i]) for i in range(m)]
                        _put(eE2, [(('E', ks[0]), 0)] + Jts, gv * cv)
                        _put(eE1, [(('E', ks[0]), 1)] + Jts, h1v * cv)
                        for q in range(m):
                            seq = rest[1:q + 1] + (rest[0],) + rest[q + 1:]
                            _put(eE1, [(('E', ks[0]), 0)] + [Jt(D[i], seq[i], 1 if i == q else 0) for i in range(m)], h2v[q] * cv)
            tab = P.alg._table(('J', a, t), ('J', b, r))
            p1, p2 = tab.get(1, {}), tab.get(2, {})
            assert _known(p1, lambda m: has('J')(m) and loops(m)) == eJ
            assert _known(p1, lambda m: has('F')(m) and loops(m)) == eF
            assert _known(p1, lambda m: has('E')(m) and loops(m)) == eE1
            assert _known(p2, lambda m: has('E')(m) and loops(m)) == eE2
            n_terms += len(eJ) + len(eF) + len(eE1) + len(eE2)
    assert n_terms > 1000
    print(f"ok test_JJ_table ({n_terms} terms)")


def test_c_two_loop_against_tables():
    """The two-loop closed form for c_p against the engine's exact solution stored in data/."""
    import json, os
    from assoc.fcoeff import compositions
    from assoc.solve import pairs_with_total
    n = nz = 0
    for fn in ("data/c_table.json", "data/c_table_two_loop_extra.json"):
        if not os.path.exists(fn):
            continue
        d = json.load(open(fn))
        data = {(tuple(e['t']), tuple(e['r']), e['p'], tuple(map(tuple, e['k']))): Fr(e['c'])
                for e in d['entries'] if e['m'] == 2}
        for T in map(tuple, d['meta']['label_totals']['2']):
            for t, r in pairs_with_total(T):
                for ks in compositions((T[0] - 2, T[1] - 2), 2):
                    cs = api.c(2, t, r, ks)
                    for p in (1, 2):
                        assert cs[p - 1] == data.get((t, r, p, ks), Fr(0)), (t, r, p, ks)
                        n += 1
                        nz += cs[p - 1] != 0
    assert n > 1000 and nz > 500
    assert api.c(1, (1, 0), (0, 1), ((0, 0),)) == [Fr(-1, 12)]
    print(f"ok test_c_two_loop_against_tables ({n} points, {nz} non-zero)")


def test_theory():
    """assoc.theory.Theory: anomaly bookkeeping, paper normalisation of tree level, agreement of the
    Jt-only J J terms with api.poles, and matter."""
    from assoc.theory import Theory
    T = Theory(2)
    assert (T.lam_sq, T.nu, T.generators) == (8, 4, ['E12', 'E21', 'H1'])
    assert (Theory(3, nf=9).lam_sq, Theory(3, nf=9).nu) == (0, -12) and Theory(4, nf=4).lam_sq == 6
    for bad in ((4, 0), (2, 9), (1, 0)):
        try:
            Theory(*bad)
            assert False
        except ValueError:
            pass
    r = T.ope(('E', (2, 1)), ('J', 0, (0, 1)), 0)            # eq. (2.14): (t1 r2 - t2 r1)/(t1 + t2)
    assert r['poles'] == {1: {(('Jt', 0, (1, 1), 0),): Fr(2, 3)}}
    r = T.ope(('F', (1, 0)), ('J', 0, (0, 1)), 0)            # eq. (2.15)
    assert r['poles'][1] == {(('Jt', 0, (1, 1), 1),): Fr(-1)} and r['poles'][2] == {(('Jt', 0, (1, 1), 0),): Fr(-4, 3)}
    r = T.ope(('J', 'E12', (1, 1)), ('J', 'E21', (1, 1)), 2)
    p = api.poles('sl2', 2, (1, 1), (1, 1), 0, 1)
    for pole in (1, 2):
        jt = {tuple((f[1], f[2], f[3]) for f in k): v for k, v in r['poles'][pole].items() if all(f[0] == 'Jt' for f in k)}
        assert jt == p[pole] and jt
    assert any(f[0] == 'J' for k in r['poles'][1] for f in k)   # the a-terms are there too
    Tm = Theory(2, nf=8)
    assert Tm.ope(('E', (2, 1)), ('J', 0, (0, 1)), 0)['poles'] == {}          # no axion
    assert Tm.ope(('Mt', Tm.matter_index(0, 0), (1, 0)), ('M', Tm.matter_index(0, 0, bar=True), (0, 1)), 0)['poles']
    print("ok test_theory")


if __name__ == "__main__":
    test_theory(); test_c_two_loop_against_tables(); test_tree_level(); test_corrected_i_examples(); test_JtJ_EJ_FJ_tables(); test_JJ_table()
