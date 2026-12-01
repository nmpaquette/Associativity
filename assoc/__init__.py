"""Exact OPE coefficients of the all-orders chiral algebra of arXiv:2412.17168.

    from assoc import api
    api.f(2, (1, 1), (1, 1), ((0, 0), (0, 0), (0, 0)))      # -> Fraction(1, 12)

    from assoc.symbolic import show
    print(show(3, ('J', (3, 0)), ('J', (0, 4))))            # every 3-loop term, open colour indices

``assoc.api`` is the supported interface (see its docstring for conventions and STATUS).
The other modules are the machinery behind it: fcoeff/coeffs (closed forms), ope (a general
OPE / Jacobi engine), paper and matter (the paper's algebra fed to that engine), algebra and
csolve (Lie-algebra data and exact linear solving).
"""
