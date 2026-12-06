"""Named-tensor (K, P, Q) scalars of the full J J poles, assoc/kpq.py."""
import os
import sys
from fractions import Fraction as Fr
from math import factorial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research', 'checks'))       # the independent transcriptions
from assoc import api, kpq
from assoc.fcoeff import compositions
from assoc.theory import Theory

Z = (0, 0)


def test_kpq_values():
    """Quoted values (formula reference, Section 6), the minimal-level closed forms and chain skew-symmetry."""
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
    print(f"ok test_kpq_values (quoted values; minimal level m <= 5; chain skew on {n} marked scalars)")


def test_kpq_chain_against_reference():
    """The K sector as evaluated (closed factorial weights, one pass: _chain_core) against a direct
    transcription of reference eqs. (5.4), (5.14)-(5.15), research/checks/reference_formulas.py."""
    import reference_formulas as ref
    pts = 0
    for m, t, r in ((2, (3, 1), (2, 3)), (3, (3, 1), (1, 3)), (3, (3, 2), (1, 3)), (4, (4, 1), (0, 4))):
        for ks in compositions((t[0] + r[0] - m, t[1] + r[1] - m), m):
            b, c = ref.chain_ref(m, t, r, ks)
            assert kpq._chain_core(m, t, r, ks) == (b, tuple(c)), (m, t, r, ks)
            pts += 1
    for m in (6, 7):
        b, c = kpq._chain_core(m, (m, 0), (0, m), (Z,) * m)
        assert b == -Fr(1, 6 * factorial(m - 1))
        assert list(c) == [-Fr((m - 2) * (m + 1) // 2 + 2 * i, 6 * factorial(m + 1)) for i in range(1, m + 1)]
    print(f"ok test_kpq_chain_against_reference ({pts} label sets; minimal level at 6, 7 loops)")


def test_kpq_products_against_reference():
    """The P, Q sectors as evaluated (paired contractions, integer weight tables) against a direct
    transcription of reference eqs. (5.6)-(5.21), research/checks/reference_products.py; includes
    exceptional (Delta_p = 0) P scalars.  The full comparison is that script itself."""
    import random
    import reference_products as ref
    rnd = random.Random(7)
    assert kpq._tables(3)[0][(kpq._q_forest(3, 1), 0, 2)][0] == 3 * 2 * 1 * 3      # 3 (|U|-1)! (|V|-1)! |U|
    n = exc = 0
    for m, t, r, k in ((2, (2, 2), (3, 1), 4), (2, (2, 1), (1, 2), 2), (3, (3, 1), (2, 3), 3), (3, (2, 2), (2, 2), 2)):
        allks = list(compositions((t[0] + r[0] - m, t[1] + r[1] - m), m))
        for ks in rnd.sample(allks, min(k, len(allks))):
            got = api.kpq(m, t, r, ks)
            for p in range(m - 1):
                assert ref.b2(m, p, t, r, ks) == -3 * got['B']['Q'][p], (m, t, r, ks, p)
            for p in range(1, m):
                assert ref.b1(m, p, t, r, ks) == -3 * got['B']['P'][p], (m, t, r, ks, p)
                exc += ref.delta(p, t, ks) == 0
            for s in range(1, m + 1):
                rel = ref.relocate(ks, s)
                for p in range(1, m):
                    assert ref.c1(m, p, s, t, r, rel) == -3 * got['C']['P'][p][s], (m, t, r, ks, p, s)
                for p in range(m - 1):
                    assert ref.c2(m, p, s, t, r, rel) == -3 * got['C']['Q'][p][s], (m, t, r, ks, p, s)
            n += 1
    assert exc > 0
    Zr = (0, 0)
    assert -3 * api.kpq(4, (2, 3), (3, 2), (Zr, (1, 0), Zr, (0, 1)))['B']['P'][2] == Fr(1, 600)
    print(f"ok test_kpq_products_against_reference ({n} label sets, {exc} exceptional P scalars; the quoted b_(1,2)^(4) = 1/600)")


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
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
