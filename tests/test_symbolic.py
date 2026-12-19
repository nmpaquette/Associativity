"""Open-index OPEs (assoc/symbolic.py): named tensors x evaluated coefficients."""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assoc.symbolic import canonical, contract, ope_terms, parse_pair, show
from assoc.theory import Theory


def test_symbolic_equals_components():
    """Contracting the symbolic terms with a theory's tensors reproduces Theory.ope term by term:
    J J (a, b, c, i, g, h and, with matter, a_*), Jt J, E J, F J.  In a theory without the axion
    (SU(2) with 8 flavours) both leave out every term proportional to lam-hat."""
    n = 0
    T2, T2m, T3, T2x = Theory(2), Theory(2, nf=3), Theory(3), Theory(2, nf=8)
    jj = ((T2, 1, (2, 1), (1, 1), None), (T2, 2, (2, 1), (1, 2), None), (T2, 3, (3, 0), (0, 4), None),
          (T2m, 1, (1, 1), (1, 1), None), (T2m, 2, (2, 1), (1, 2), None), (T3, 2, (2, 1), (1, 2), 6),
          (T2x, 2, (2, 1), (2, 2), None))
    for T, m, t, r, cap in jj:
        terms = ope_terms(m, ('J', t), ('J', r))
        d = T.g.dim
        for a, b in [(a, b) for a in range(d) for b in range(d)][:cap]:
            ref = canonical(T.ope(('J', a, t), ('J', b, r), m)['poles'])
            assert contract(terms, T, a, b) == ref, (repr(T), m, t, r, a, b)
            assert T.lam_sq or not any(f[0] in ('E', 'F') for el in ref.values() for k in el for f in k)
            n += sum(len(v) for v in ref.values())
    for T in (T2, T3, T2x):
        for b in range(min(T.g.dim, 4)):
            for X, r, m in ((('Jt', (2, 1)), (1, 2), 2), (('E', (2, 1)), (1, 2), 1), (('E', (3, 1)), (1, 2), 2),
                            (('F', (1, 1)), (1, 1), 0), (('F', (2, 1)), (1, 2), 2)):
                terms = ope_terms(m, X, ('J', r))
                for a in (range(T.g.dim) if X[0] == 'Jt' else (None,)):
                    gen = (X[0], a, X[1]) if X[0] == 'Jt' else X
                    ref = canonical(T.ope(gen, ('J', b, r), m)['poles'])
                    assert contract(terms, T, a, b) == ref, (repr(T), X, r, m, a, b)
                    assert T.lam_sq or X[0] == 'Jt' or not ref
                    n += sum(len(v) for v in ref.values())
    assert n > 3000, n
    print(f"ok test_symbolic_equals_components ({n} terms)")


def test_symbolic_text():
    assert parse_pair("J[3,0]J[0,4]") == parse_pair(" J[3,0]  J[0, 4] ") == (('J', (3, 0)), ('J', (0, 4)))
    assert parse_pair("J~[1,2] J[0,1]")[0] == ('Jt', (1, 2))
    for bad in ("J[3,0] K[0,4]", "J[3,0]", "J[3] J[0,4]"):
        try:
            parse_pair(bad)
            assert False
        except ValueError:
            pass
    terms = ope_terms(3, ('J', (3, 0)), ('J', (0, 4)), matter=False)
    bK = sorted(x['coeff'] for x in terms if x['family'] == 'b_K')
    assert bK == [Fr(-1, 6), Fr(-1, 9), Fr(-1, 18)] and all(x['factor'] == 'nu' for x in terms if x['family'] == 'b_K')
    text = show(3, ('J', (3, 0)), ('J', (0, 4)))
    assert "nu * (-1/6)  K^{d1 d2 d3}_{ab}  :Jt_d1[0,0] Jt_d2[0,0] Jt_d3[0,1]:" in text
    assert "(1/6)  K^{d1 d2 d3}_{ab}  :E[0,1] Jt_d1[0,0] Jt_d2[0,0] Jt_d3[0,0]:" in text
    assert "(-1)  K^{d1 d2 d3}_{ab}" in show(3, ('J', (3, 0)), ('J', (0, 4)), nu=6, lam_sq=9)
    assert "no terms" in show(4, ('J', (1, 0)), ('J', (0, 1)))
    text = show(2, ('J', (2, 1)), ('J', (2, 2)), nu=-12, lam_sq=0)          # no axion
    assert "the axion decouples" in text and "E[" not in text and "F[" not in text and "P_1" not in text
    assert "[b on the chain K]" in text and "[b on P_p]" not in text
    # command-line shortcut for SU(N) with 8 flavours and one antisymmetric flavour (no axion, nu = -12):
    # the same output as SU(2) with 8 flavours, which is the N = 2 member of the family
    import contextlib, io
    from assoc.__main__ import main
    def cli(*args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(list(args))
        return out.getvalue().split("\n", 1)
    head, body = cli("terms", "2", "J[2,1] J[2,2]", "--theory", "sl:6:asym")
    assert "SU(6)" in head and "no axion" in head and "E[" not in body and "F[" not in body
    assert body == cli("terms", "2", "J[2,1] J[2,2]", "--theory", "sl:2:8")[1]
    print("ok test_symbolic_text")


if __name__ == "__main__":
    test_symbolic_equals_components(); test_symbolic_text()
