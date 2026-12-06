"""Exact OPE coefficients of the all-orders chiral algebra of arXiv:2412.17168.

    from assoc import api
    api.f(2, (1, 1), (1, 1), ((0, 0), (0, 0), (0, 0)))      # -> Fraction(1, 12)

    from assoc.symbolic import show
    print(show(3, ('J', (3, 0)), ('J', (0, 4))))            # every 3-loop term, open colour indices

    from assoc.theory import Theory
    Theory(3).ope(('J', 'E12', (1, 1)), ('J', 'E21', (1, 1)), 2)     # the same for SU(3), by components

Where things are:

    api        the scalar coefficients, with conventions and STATUS    (start here)
    symbolic   whole OPEs with open colour indices
    theory     whole OPEs for a chosen gauge group and matter content
    fcoeff, coeffs, kpq     the formulas: f;  i and j;  the complete b and c of J J
    ope        a general engine for OPEs and Jacobi identities of any chiral algebra
    paper, matter           this algebra as input for the engine
    determine, solve, linsolve    deriving b and c from associativity; exact linear solving
    algebra    Lie-algebra data (structure constants, invariant tensors, anomaly coefficients)

The formulas themselves are in docs/coefficients/.
"""
