"""Engine validation on su(2)_k: Sugawara construction and Jacobi identities.

With real structure constants, J_a J_b ~ k delta/z^2 + eps_abc J_c/z, the dual Coxeter
shift enters as k - 1: T = (J J)/(2(k-1)), c = 3k/(k-1).  (In the usual conventions
J J ~ (k_s/2) delta/z^2 + i eps J/z, so k = -k_s/2 and c = 3 k_s/(k_s+2).)
"""
from fractions import Fraction as Fr
from assoc.ope import OPEAlgebra, ONE

def eps(a, b, c):
    return (a - b) * (b - c) * (c - a) // 2 if len({a, b, c}) == 3 else 0

def make(k):
    def table(g, h):
        a, b = g[1], h[1]
        t = {1: {((((('J', c), 0)),), None): Fr(eps(a, b, c)) for c in range(3) if eps(a, b, c)}}
        if a == b:
            t[2] = {((), None): Fr(k)}
        return t
    return OPEAlgebra(table)

def test_sugawara(k=Fr(5)):
    al = make(k)
    cap = 0
    T = {}
    for a in range(3):
        for key, v in al.lprod((('J', a), 0), {(((('J', a), 0),), None): ONE}, cap).items():
            T[key] = T.get(key, 0) + v / (2 * (k - 1))
    for a in range(3):
        J = {(((('J', a), 0),), None): ONE}
        br = al.bracket(T, J, cap)
        assert set(br) == {1, 2}, br
        assert br[2] == J, br[2]
        assert br[1] == al.deriv(J, cap)
    tt = al.bracket(T, T, cap)
    assert set(tt) == {1, 2, 4}, sorted(tt)
    c = 3 * k / (k - 1)
    assert tt[4] == {((), None): c / 2}, tt[4]
    assert tt[2] == {key: 2 * v for key, v in T.items()}
    assert tt[1] == al.deriv(T, cap)
    print("ok sugawara: c =", c)

def test_jacobi(k=Fr(7)):
    al = make(k)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                assert not al.jacobi(('J', a), ('J', b), ('J', c), 0)
    print("ok jacobi su(2)_k")

def test_broken():
    """A deliberately non-associative table must be detected."""
    def table(g, h):
        a, b = g[1], h[1]
        t = {1: {((((('J', c), 0)),), None): Fr(eps(a, b, c)) for c in range(3) if eps(a, b, c)}}
        if a == b:
            t[2] = {((), None): Fr(1 + a)}
        return t
    al = OPEAlgebra(table)
    bad = any(al.jacobi(('J', a), ('J', b), ('J', c), 0) for a in range(3) for b in range(3) for c in range(3))
    assert bad
    print("ok broken algebra detected")

if __name__ == "__main__":
    test_sugawara(); test_jacobi(); test_broken()
