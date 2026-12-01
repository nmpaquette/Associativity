"""Pick an anomaly-free theory and read off OPE terms at a chosen loop order.

    python examples/quickstart.py
"""
from assoc import api
from assoc.theory import Theory

# SU(3) self-dual Yang-Mills with the axion
T = Theory(3)
print(T, "| tested:", T.tested)
print("colour basis:", T.generators)

# every two-loop term of J_E12[1,1](z) J_E21[1,1](0), paper normalisation
res = T.ope(('J', 'E12', (1, 1)), ('J', 'E21', (1, 1)), 2)
print("\nprefactor:", res['prefactor'])
for pole, terms in sorted(res['poles'].items()):
    print(f"  1/z^{pole}: {len(terms)} terms, e.g.")
    for mono, value in list(sorted(terms.items(), key=repr))[:3]:
        print("     ", value, mono)

# other theories: SU(2) with 8 flavours (no axion), SO(10) with 2 vectors, Sp(2) with 12 fundamentals
for theory in (Theory(2, nf=8), Theory(10, family='so'), Theory(2, family='sp')):
    print(theory)

# theory-independent scalar coefficients, exact rationals in units (16 pi^2)^-m
print("\nf^(2):", api.f(2, (1, 1), (1, 1), ((0, 0), (0, 0), (0, 0))))
print("i^(1):", api.i(1, (1, 1), (1, 1), ((0, 0), (0, 0))))
print("as a float in the paper's normalisation:", api.to_float(api.f(2, (1, 1), (1, 1), ((0, 0),) * 3), 2))
