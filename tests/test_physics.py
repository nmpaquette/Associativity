"""Regression tests of the validated physics results, run through the general engine.
Each test states what it pins down.  Total run time is well under a minute.
"""
from fractions import Fraction as Fr
from itertools import product

from assoc.algebra import sl, su2_eps
from assoc.linsolve import solve_sparse
from assoc.matter import PaperMatter
from assoc.paper import Paper, covariance_rows

z = (0, 0)
L2 = [(x, y) for x in range(3) for y in range(3) if x + y <= 2]
gauge = lambda rows: [{k: v for k, v in r.items() if k is None or not (k[2] == z or k[3] == z)} for r in rows]
const = lambda v: v.get(None, 0) if set(v) <= {None} else None


def test_one_loop():
    """All triples with >= 2 J's at order hbar; b and c free; J[0] tree-level => the one-loop
    b = -det(t, r)/6 and c = b/2 (in the chain convention of the engine)."""
    g = su2_eps()
    P = Paper(g, 1)
    rows = []
    for ty in product(('J', 'Jt', 'E', 'F'), repeat=3):
        if ty.count('J') >= 2:
            rows += P.equations(product(*[P.gens(x, L2) for x in ty]))
    sol, free, bad = solve_sparse(gauge(rows))
    assert not bad
    (lab, ten), = P.basis2(1)
    ab, lst = next(iter(ten.items()))
    x = dict(g.chain(1)[ab])[lst[0][0]] * 2 * g.hvee / lst[0][1]
    n = 0
    for t, r in product(L2, L2):
        ks = ((t[0] + r[0] - 1, t[1] + r[1] - 1),)
        if t == z or r == z or min(ks[0]) < 0:
            continue
        assert const(sol.get(('c', 1, t, r, lab, ks), {})) == Fr(t[1] * r[0] - t[0] * r[1], 12) * x
        assert const(sol.get(('b', 1, t, r, lab, ks), {})) == Fr(t[1] * r[0] - t[0] * r[1], 6) * x
        n += 1
    assert n >= 10
    print(f"ok test_one_loop ({n} label pairs)")


def test_i_covariance():
    """i respects the fibre SL(2): no violation in the F terms of J J through two loops."""
    g = su2_eps()
    lab = [(x, y) for x in range(5) for y in range(5) if x + y <= 4]
    P = Paper(g, 2)
    n = 0
    for g1 in P.gens('J', lab):
        for g2 in P.gens('J', [t for t in lab if t[0] + t[1] <= 2]):
            # covariance_rows returns only the conditions that do not hold identically
            assert not [mono for (q, mono), row in covariance_rows(P, g1, g2) if any(l[0][0] == 'F' for l in mono)], (g1, g2)
            n += 1
    print(f"ok test_i_covariance ({n} J J pairs)")


def test_j_covariance_and_associativity():
    """j respects the fibre SL(2), and E J J is associative, through two loops."""
    g = su2_eps()
    El = [(x, y) for x in range(5) for y in range(5) if 1 <= x + y <= 4]
    Jl = [(x, y) for x in range(3) for y in range(3) if x + y <= 2]
    P = Paper(g, 2)
    n = 0
    for t, r in product(El, Jl):
        for b in range(3):
            assert not covariance_rows(P, ('E', t), ('J', b, r)), (t, r, b)       # E J has no free coefficient
            n += 1
    for t in [(2, 2), (3, 1), (4, 0)]:
        for r, s in product([(0, 1), (1, 0), (1, 1)], repeat=2):
            for ty, labs in ((('E', 'J', 'J'), (t, r, s)), (('J', 'E', 'J'), (r, t, s))):
                assert not P.equations(product(*[P.gens(x, [l]) for x, l in zip(ty, labs)]))
    print(f"ok test_j_covariance_and_associativity ({n} E J pairs)")


def test_matter_colour_factor():
    """sl(2) with N_f flavours: one loop is associative and b, c = (2h - T(R))/(2h) x axion-only."""
    g = sl(2)
    lab = [(0, 0), (1, 0), (0, 1), (1, 1)]
    P0 = Paper(g, 1)
    J = P0.gens('J', lab)
    s0 = solve_sparse(gauge(P0.equations(product(J, J, J))))[0]
    for nf in (3, 8):
        P = PaperMatter(g, 1, nf, lam2=-Fr(8 - nf) / 3)
        rows = []
        for ty in product(('J', 'M', 'Mt'), repeat=3):
            if ty.count('J') >= 2 or (ty.count('J') == 1 and set(ty) >= {'M', 'Mt'}):
                rows += P.equations(product(*[P.gens(x, lab) for x in ty]))
        sol, free, bad = solve_sparse(gauge(rows))
        assert not bad
        ratios = set()
        for k, v in sol.items():
            if k[0] in ('b', 'c') and k[2] in lab and k[3] in lab and k in s0:
                x, y = const(v), const(s0[k])
                if y:
                    ratios.add(x / y)
        assert ratios == {(2 * g.hvee - P.rep.TR) / (2 * g.hvee)}, ratios
    print("ok test_matter_colour_factor (N_f = 3, 8)")


def test_two_loop_consistency():
    """su(2), two loops, b and c free on all invariant tensors, J J J associativity and fibre-SL(2)
    covariance imposed: consistent, J[0] tree-level automatically, Jt Jt terms of J[1,1] J[1,1] unique."""
    g = su2_eps()
    P = Paper(g, 2)
    rows = []
    big = [(x, y) for x in range(4) for y in range(4)]
    for T in ((2, 2), (2, 3), (3, 2)):
        for t, r in product(big, big):
            s = (T[0] - t[0] - r[0], T[1] - t[1] - r[1])
            if min(s) < 0:
                continue
            rows += P.equations(product(P.gens('J', [t]), P.gens('J', [r]), P.gens('J', [s])))
    deg = [(x, y) for x in range(6) for y in range(6) if x + y <= 5]
    for t, r in product(deg, deg):
        if sum(t) + sum(r) in (4, 5):
            for g1, g2 in product(P.gens('J', [t]), P.gens('J', [r])):
                rows += [row for _, row in covariance_rows(P, g1, g2)]
    sol, free, bad = solve_sparse(rows)
    assert not bad

    def operator(g1, g2):
        out = {}
        for q, el in P.alg._table(g1, g2).items():
            for (mono, u), v in el.items():
                if len(mono) == 2 and all(l[0][0] == 'Jt' for l in mono):
                    row = out.setdefault((q, mono), {})
                    form = {None: Fr(1)} if u is None else (sol[u] if u in sol else {u: Fr(1)})
                    for fk, fv in form.items():
                        row[fk] = row.get(fk, 0) + v * fv
        return {k: {a: b for a, b in row.items() if b != 0} for k, row in out.items()}

    for c, d in product(range(3), repeat=2):
        assert not any(operator(('J', c, z), ('J', d, (2, 2))).values())
    hard = operator(('J', 0, (1, 1)), ('J', 1, (1, 1)))
    assert any(hard.values()) and all(set(row) <= {None} for row in hard.values())
    print("ok test_two_loop_consistency")


def test_determiner():
    """assoc.determine: the direct recursion for the full J J poles equals the engine's solution of
    the complete J J J + covariance system (su(2), two loops) and does not depend on the lowering
    direction (three loops).  (With matter it is compared with the K/P/Q formulas in test_kpq.py.)"""
    from assoc.determine import Determiner
    from assoc.solve import operator_terms, pairs_with_total, solve_order
    g = su2_eps()
    totals = [(2, 2), (2, 3), (3, 2)]
    P, sol, free, bad, _ = solve_order(g, 2, totals)
    assert not bad
    D0, D1 = Determiner(g), Determiner(g, lower_first=1)
    n = 0
    for T in totals:
        for t, r in pairs_with_total(T):
            for a, e in product(range(3), repeat=2):
                eng = {}
                for (q, mono), row in operator_terms(P, sol, t, r, a, e).items():
                    assert set(row) <= {None}
                    eng.setdefault(q, {})[(mono, None)] = row[None]
                got = D0.poles(2, t, r, a, e)
                assert got[1] == eng.get(1, {}) and got[2] == eng.get(2, {}), (t, r, a, e)
                n += len(got[1]) + len(got[2])
    assert n > 500
    for t, r in pairs_with_total((3, 3)):
        for a, e in product(range(3), repeat=2):
            assert D0.poles(3, t, r, a, e) == D1.poles(3, t, r, a, e)
    assert any(D0.poles(3, (3, 0), (0, 3), a, e)[1] for a in range(3) for e in range(3))
    print(f"ok test_determiner ({n} two-loop coefficients; three-loop direction independence)")


if __name__ == "__main__":
    import time
    for fn in (test_determiner, test_one_loop, test_i_covariance, test_j_covariance_and_associativity,
               test_matter_colour_factor, test_two_loop_consistency):
        t0 = time.time()
        fn()
        print(f"     [{time.time()-t0:.1f}s]")
