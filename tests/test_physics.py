"""Regression tests of the validated physics results, run through the general engine.
Each test states what it pins down.  Total run time is well under a minute.
"""
import os
import sys
from fractions import Fraction as Fr
from itertools import product

from assoc import csolve
from assoc.algebra import sl, su2_eps
from assoc.coeffs import b_scalar
from assoc.csolve import solve_sparse, solve_c
from assoc.matter import PaperMatter
from assoc.paper import Paper, covariance_rows

z = (0, 0)
L2 = [(x, y) for x in range(3) for y in range(3) if x + y <= 2]
gauge = lambda rows: [{k: v for k, v in r.items() if k is None or not (k[2] == z or k[3] == z)} for r in rows]
const = lambda v: v.get(None, 0) if set(v) <= {None} else None


def test_one_loop_reproduces_paper():
    """All triples with >= 2 J's at order hbar; b and c free; J[0] tree-level => b, c of the paper."""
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
        assert const(sol.get(('b', 1, t, r, lab, ks), {})) == b_scalar(1, t, r, ks) * x
        n += 1
    assert n >= 10
    print(f"ok test_one_loop_reproduces_paper ({n} label pairs)")


def test_two_loop_j_sign():
    """The engine's two-loop c equation (third operator J[0], Jt-only) equals the hand-derived
    system with the j-sign of (B.44), not (B.40).  (Printed i and j, as in the appendix.)"""
    g = su2_eps()
    P = Paper(g, 2, cbasis='chain', mode={'i': 'paper', 'j': 'paper'})
    diff = {+1: 0, -1: 0}
    for t, r in (((2, 1), (1, 1)), ((3, 0), (0, 2))):
        rows = []
        for T, R in ((t, r), (r, t)):
            for a, b, c in product(range(3), repeat=3):
                el = P.alg.jacobi(('J', a, T), ('J', b, R), ('J', c, z), 4).get((1, 1), {})
                by = {}
                for (mono, u), v in el.items():
                    if all(l[0][0] == 'Jt' for l in mono):
                        by.setdefault(mono, {})[u] = v
                rows += list(by.values())
        sol, free, bad = solve_sparse(gauge(rows))
        assert not bad
        eng = {k[2:]: const(v) for k, v in sol.items() if k[0] == 'c'}
        for sj in (+1, -1):
            csolve.SJ = sj
            hand = {k: const(v) for k, v in solve_c(g, 2, t, r)[0].items()}
            diff[sj] += sum(1 for k in set(eng) | set(hand) if eng.get(k, 0) != hand.get(k, 0))
    csolve.SJ = 1
    assert diff[+1] == 0 and diff[-1] > 0
    print(f"ok test_two_loop_j_sign (B.44: 0 differences; B.40: {diff[-1]})")


def test_i_covariance():
    """The corrected i respects fibre SL(2); the printed one does not."""
    g = su2_eps()
    lab = [(x, y) for x in range(5) for y in range(5) if x + y <= 4]
    count = {}
    for mode in ('covariant', 'paper'):
        P = Paper(g, 2, mode={'i': mode})
        n = 0
        for g1 in P.gens('J', lab):
            for g2 in P.gens('J', [t for t in lab if t[0] + t[1] <= 2]):
                for (q, mono), row in covariance_rows(P, g1, g2):
                    n += any(l[0][0] == 'F' for l in mono) and row.get(None, 0) != 0
        count[mode] = n
    assert count['covariant'] == 0 and count['paper'] > 0
    print(f"ok test_i_covariance (violations: corrected 0, printed {count['paper']})")


def test_j_canonical():
    """The repaired j: covariant where the printed one is not; same operator for E labels of degree
    <= 3; E J J associative; and equal to the reference implementation j_repair.py if present."""
    g = su2_eps()
    El = [(x, y) for x in range(5) for y in range(5) if 1 <= x + y <= 4]
    Jl = [(x, y) for x in range(3) for y in range(3) if x + y <= 2]
    P = {m: Paper(g, 2, mode={'j': m}) for m in ('covariant', 'paper')}
    viol = {m: 0 for m in P}
    for t, r in product(El, Jl):
        for b in range(3):
            same = P['paper'].alg._table(('E', t), ('J', b, r)) == P['covariant'].alg._table(('E', t), ('J', b, r))
            assert same or sum(t) >= 4
            for m in P:
                viol[m] += sum(1 for _, row in covariance_rows(P[m], ('E', t), ('J', b, r)) if row.get(None, 0) != 0)
    assert viol['covariant'] == 0 and viol['paper'] > 0
    for t in [(2, 2), (3, 1), (4, 0)]:
        for r, s in product([(0, 1), (1, 0), (1, 1)], repeat=2):
            for ty, labs in ((('E', 'J', 'J'), (t, r, s)), (('J', 'E', 'J'), (r, t, s))):
                assert not P['covariant'].equations(product(*[P['covariant'].gens(x, [l]) for x, l in zip(ty, labs)]))
    ref = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'research', 'research/analytic work')
    if ref not in sys.path:
        sys.path.append(ref)
    ref = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'research', 'analytic work')
    if ref not in sys.path:
        sys.path.append(ref)
    try:
        import j_repair
    except ImportError:
        j_repair = None
    if j_repair:
        from assoc.coeffs import bj_covariant
        from assoc.fcoeff import compositions, f
        n = 0
        for m, t, r in product(range(3), El, Jl + [(2, 1), (1, 2), (3, 0)]):
            tot = (t[0] + r[0] - m - 1, t[1] + r[1] - m - 1)
            for ks in (compositions(tot, m + 1) if min(tot) >= 0 else ()):
                assert bj_covariant(m, t, r, ks) == j_repair.beta_j_all_loops(m, t, r, ks, f_coeff=f)
                if m == 1:
                    assert bj_covariant(1, t, r, ks) == sum(t) * j_repair.j_one_loop(t, r, ks)
                n += 1
        assert n > 200, n
    print(f"ok test_j_canonical (covariance violations: repaired 0, printed {viol['paper']})")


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


def test_covariant_two_loop():
    """su(2), two loops, corrected i and j, b and c on all invariant tensors, SL(2) covariance
    imposed: consistent, J[0] tree-level automatically, Jt Jt terms of J[1,1] J[1,1] unique."""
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
    print("ok test_covariant_two_loop")


def test_determiner():
    """assoc.determine: the direct recursion for the full J J poles equals the engine's solution of
    the complete J J J + covariance system (su(2), two loops), does not depend on the lowering
    direction (three loops), and gives the universal minimal two-loop double pole with matter."""
    from assoc.determine import Determiner
    from assoc.solve import operator_terms, pairs_with_total, solve_order
    from assoc import api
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
    # matter: sl(2), N_f = 3; double pole at (1,1),(1,1) against the universal formula
    g2 = sl(2)
    nf = 3
    Dm = Determiner(g2, make=lambda gg, N, **kw: PaperMatter(gg, N, nf, lam2=-Fr(8 - nf) / 3, **kw))
    x = api.b_lambda_minimal2((1, 1), (1, 1), 2 * g2.hvee - 2 * nf, 8 - nf)
    ch = {ab: dict(l) for ab, l in g2.chain(2).items()}
    Pm = Dm.P(2)
    for a, e in product(range(3), repeat=2):
        pred = {}
        for d1, d2 in product(range(3), repeat=2):
            v = (x['chain'] * (ch.get((a, e), {}).get((d1, d2), 0) + ch.get((a, e), {}).get((d2, d1), 0))
                 + x['delta'] * (int(a == d1 and e == d2) + int(a == d2 and e == d1))
                 + x['metric'] * g2.Kdn[a][e] * g2.Kup[d1][d2])
            if v:
                key = (Pm.alg.sort([Pm.Jt(d1, z), Pm.Jt(d2, z)]), None)
                pred[key] = pred.get(key, 0) + v
        assert Dm.poles(2, (1, 1), (1, 1), a, e)[2] == {k: v for k, v in pred.items() if v != 0}
    print(f"ok test_determiner ({n} two-loop coefficients; three-loop direction independence; matter double pole)")


if __name__ == "__main__":
    import time
    for fn in (test_determiner, test_one_loop_reproduces_paper, test_two_loop_j_sign, test_i_covariance, test_j_canonical,
               test_matter_colour_factor, test_covariant_two_loop):
        t0 = time.time()
        fn()
        print(f"     [{time.time()-t0:.1f}s]")
