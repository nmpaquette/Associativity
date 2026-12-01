"""Ask for an OPE in words: "what is the three-loop OPE of J[3,0] with J[0,4]?"

    python examples/ope_question.py            (same as:  python -m assoc terms 3 "J[3,0] J[0,4]")
"""
from assoc.symbolic import ope_terms, parse_pair, show
from assoc.theory import Theory

X, Y = parse_pair("J[3,0] J[0,4]")

# theory-independent answer: nu = C_A - T(R) and lam^2 stay symbolic
print(show(3, X, Y))

# the same with the numbers of a chosen theory multiplied in
T = Theory(3)                                   # SU(3) with the axion
print("\n" + repr(T))
print(show(3, X, Y, nu=T.nu, lam_sq=T.lam_sq).split("\n\n")[1])     # the double-pole block

# as data: filter, count, export
terms = ope_terms(3, X, Y, matter=False)
print("\nfamilies:", sorted({t['family'] for t in terms}), "|", len(terms), "terms")
