"""Named-tensor (K, P, Q) scalars of the full J J poles, assoc/kpq.py."""
import os
import sys
from fractions import Fraction as Fr
from math import factorial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assoc import api, kpq
from assoc.fcoeff import compositions
from assoc.theory import Theory

Z = (0, 0)


def test_kpq_values():
    """Values quoted in the all-orders note, the minimal-level closed forms and chain skew-symmetry."""
    s = api.kpq(2, (1, 1), (1, 1), (Z, Z))
    assert s['B'] == {'K': Fr(1, 12), 'P': {1: Fr(-1, 6)}, 'Q': {0: Fr(-1, 36)}}
    assert s['C'] == {'K': {1: Fr(1, 36), 2: Fr(1, 18)}, 'P': {1: {1: Fr(-1, 4), 2: Fr(1, 12)}},
                      'Q': {0: {1: Fr(-1, 72), 2: Fr(-1, 72)}}}
    assert kpq.b_K(2, (3, 1), (2, 3), ((1, 0), (2, 2))) == Fr(11, 120)
    assert kpq.b_K(2, (3, 1), (2, 3), ((2, 2), (1, 0))) == Fr(-7, 120)
    assert kpq.b_K(1, (2, 1), (1, 3), ((2, 3),)) == -Fr(2 * 3 - 1 * 1, 6)          # -det(t, r)/6
    for m in range(1, 6):
        t, r, ks = (m, 0), (0, m), (Z,) * m
        assert kpq.b_K(m, t, r, ks) == -Fr(1, 6 * factorial(m - 1))
        assert [kpq.c_K(m, t, r, ks, i) for i in range(1, m + 1)] == \
               [-Fr((m - 2) * (m + 1) // 2 + 2 * i, 6 * factorial(m + 1)) for i in range(1, m + 1)]
    n = 0
    for m, t, r in ((2, (3, 1), (2, 3)), (3, (3, 1), (1, 3)), (3, (4, 0), (0, 3))):
        for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):     # ks in chain order
            b = kpq.b_K(m, t, r, ks)
            for i in range(1, m + 1):
                assert kpq._chain_marked(m, t, r, ks, i) + (-1) ** m * kpq._chain_marked(m, r, t, ks[::-1], m + 1 - i) == b
                n += 1
    print(f"ok test_kpq_values (note examples; minimal level m <= 5; chain skew on {n} marked scalars)")


def test_kpq_fast_chain():
    """The closed factorial chain weights and the one-pass evaluation (_chain_core) against the
    gap-sum weights and the term-by-term reference implementation."""
    from itertools import permutations
    n = 0
    for L in range(1, 6):
        for d in range(1, L + 1):
            for perm in permutations(range(L)):
                w, vs = kpq._perm_weights(d, perm)
                assert w == kpq._window_weight(d, perm) == kpq._marked_weight(d, perm, 0)
                assert list(vs) == [kpq._marked_weight(d, perm, h) for h in range(1, L + 1)]
                n += L
    pts = 0
    for m, t, r in ((2, (3, 1), (2, 3)), (3, (3, 1), (1, 3)), (3, (3, 2), (1, 3)), (4, (4, 1), (0, 4)), (4, (3, 2), (2, 3))):
        for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):
            ref = (kpq._b_K_reference(m, t, r, ks), tuple(kpq._chain_marked_reference(m, t, r, ks, i) for i in range(1, m + 1)))
            assert kpq._chain_core(m, t, r, ks) == ref, (m, t, r, ks)
            pts += 1
    for m in (6, 7):
        b, c = kpq._chain_core(m, (m, 0), (0, m), (Z,) * m)
        assert b == -Fr(1, 6 * factorial(m - 1))
        assert list(c) == [-Fr((m - 2) * (m + 1) // 2 + 2 * i, 6 * factorial(m + 1)) for i in range(1, m + 1)]
    print(f"ok test_kpq_fast_chain ({n} local weights; {pts} label sets against the reference; minimal level at 6, 7 loops)")


def test_kpq_fast_products():
    """The integer weight tables and dot products of the P, Q sectors against the term-by-term
    definitions (_source_weight, _contact_weight, _source_reference, _contact_reference)."""
    import random
    rnd = random.Random(7)
    nw = 0
    for m in (2, 3, 4):
        table = kpq._tables(m)[0]
        diagrams = kpq._diagrams(m)
        for (forest, contact), (den, ids, ws) in table.items():
            ref = kpq._contact_weight if contact else kpq._source_weight
            got = dict(zip(ids, ws))
            picks = range(len(diagrams)) if m < 4 else rnd.sample(range(len(diagrams)), 120)
            for d in picks:
                n, p, j, assignment = diagrams[d][:4]
                assert Fr(got.get(d, 0), den) == ref(m, n, p, j, assignment, forest)
                nw += 1
    ns = 0
    for m, t, r in ((2, (2, 2), (3, 1)), (3, (3, 1), (2, 3)), (4, (3, 2), (2, 3))):
        allks = list(compositions((t[0] + r[0] - m, t[1] + r[1] - m), m))
        for ks in rnd.sample(allks, 3):
            for forest, contact in kpq._tables(m)[0]:
                new, ref = (kpq._contact, kpq._contact_reference) if contact else (kpq._source, kpq._source_reference)
                assert new(m, t, r, ks, forest) == ref(m, t, r, ks, forest), (m, t, r, ks, forest)
                ns += 1
    print(f"ok test_kpq_fast_products ({nw} diagram weights, {ns} forest sums against the reference)")


def test_kpq_two_loop_chain_is_fitted_c():
    """The fitted two-loop closed form api.c equals the derived K scalars."""
    n = 0
    for t, r in (((1, 1), (1, 1)), ((2, 0), (0, 2)), ((2, 1), (1, 2)), ((3, 1), (2, 3)), ((2, 2), (2, 2)), ((4, 0), (1, 2))):
        for ks in compositions((t[0] + r[0] - 2, t[1] + r[1] - 2), 2):
            assert list(api.c(2, t, r, ks)) == [kpq.c_K(2, t, r, ks, 1), kpq.c_K(2, t, r, ks, 2)], (t, r, ks)
            n += 1
    print(f"ok test_kpq_two_loop_chain_is_fitted_c ({n} label sets)")


def test_kpq_resonant_soft_choice():
    """At resonant P the soft-path value is used; it must not depend on the lowering direction."""
    res = tot = 0
    for m, t, r in ((2, (2, 1), (1, 2)), (2, (3, 1), (2, 3)), (3, (3, 1), (1, 3)), (3, (2, 2), (2, 2))):
        for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):
            assert kpq.coefficients(m, t, r, ks, 0) == kpq.coefficients(m, t, r, ks, 1)
            for p in range(1, m):
                tot += 1
                res += kpq._p_direct(m, t, r, ks, kpq._p_forest(m, p)) is None
    assert res > 0
    print(f"ok test_kpq_resonant_soft_choice ({res} resonant of {tot} P scalars)")


def test_kpq_equals_recursion():
    """K, P, Q scalars x tensors = the direct recursion (assoc/determine.py), operator by operator."""
    n = 0
    cases = ((Theory(2, nf=3), 2, (2, 1), (1, 2), None), (Theory(2, nf=2), 2, (2, 2), (1, 1), None),
             (Theory(2), 3, (3, 0), (0, 3), None), (Theory(2, nf=8), 3, (2, 1), (1, 2), None),
             (Theory(3), 2, (1, 1), (1, 1), [(0, 2), (0, 6), (3, 5), (6, 7), (1, 4)]))
    for T, m, t, r, pairs in cases:
        d = T.g.dim
        for a, b in pairs or [(a, b) for a in range(d) for b in range(d)]:
            F, R = T.poles(m, t, r, a, b, route='formula'), T.poles(m, t, r, a, b, route='recursion')
            assert F == R, (repr(T), m, t, r, a, b)
            n += len(F[1]) + len(F[2])
    assert n > 100, n
    T = Theory(3)
    assert T.route == 'formula'
    X, Y = ('J', 'E12', (1, 1)), ('J', 'E21', (1, 1))
    assert T.ope(X, Y, 2) == Theory(3, route='recursion').ope(X, Y, 2)
    print(f"ok test_kpq_equals_recursion ({n} operator coefficients; T.ope identical on both routes)")


if __name__ == "__main__":
    test_kpq_values(); test_kpq_fast_chain(); test_kpq_fast_products(); test_kpq_two_loop_chain_is_fitted_c(); test_kpq_resonant_soft_choice(); test_kpq_equals_recursion()
