"""Pick particular terms out of an OPE, and see how the open-index terms collapse in a chosen theory.

The two-loop OPE of J_a[2,1] with J_b[2,2] has a few hundred terms with open colour indices.  Here
we select one piece of it, the double pole with outputs Jt[1,0] Jt[1,1], and follow it down to the
numbers a correlator computation would use.

    python examples/select_terms.py
"""
from assoc.symbolic import contract, format_term, ope_terms
from assoc.theory import Theory

X, Y = ('J', (2, 1)), ('J', (2, 2))
terms = ope_terms(2, X, Y, matter=False)

# 1. Every term is a record: its pole, its coefficient family, an exact coefficient, a colour
#    tensor and the output fields.  Count them by family.
count = {}
for t in terms:
    count[t['family']] = count.get(t['family'], 0) + 1
print(f"J[2,1] J[2,2] at two loops: {len(terms)} terms")
print("  by family:", ", ".join(f"{fam} {n}" for fam, n in sorted(count.items())))


# 2. Select: the double pole, pure-Jt terms, whose two outputs carry the labels (1,0) and (1,1)
#    in either order.
def labels(term):
    return sorted(label for _, label, _, _ in term['fields'])


wanted = [t for t in terms
          if t['pole'] == 2 and t['family'] in ('b_K', 'b_P', 'b_Q') and labels(t) == [(1, 0), (1, 1)]]

print(f"\ndouble pole, outputs Jt[1,0] Jt[1,1]: {len(wanted)} terms")
for t in wanted:
    tensor, operator = format_term(t)
    factor = f"{t['factor']} * " if t['factor'] else ""
    print(f"  {factor}({t['coeff']})  {tensor}  :{operator}:")
print("  three colour tensors (K, P_1, Q_0) times the two orderings of the outputs")

# 3. Choose a theory.  nu and lam^2 become numbers, the tensors become numbers for each choice of
#    colour components, and the terms above add up to one coefficient per distinct operator.
T = Theory(3)                                         # SU(3) with the axion
a, b = T.generators.index('E12'), T.generators.index('E21')
collected = contract(wanted, T, a, b)[2]

print(f"\n{T}")
print(f"colour components a = E12, b = E21: {len(collected)} distinct operators")
name = lambda field: f"Jt_{T.generators[field[1]]}[{field[2][0]},{field[2][1]}]"
for monomial, value in sorted(collected.items(), key=repr):
    print(f"  ({value})  :{' '.join(name(f) for f in monomial)}:")

# 4. The same numbers are in the complete answer, which Theory.ope returns already collected.
full = T.ope(('J', 'E12', (2, 1)), ('J', 'E21', (2, 2)), 2)['poles'][2]
same = all(full.get(monomial) == value for monomial, value in collected.items())
print(f"\nT.ope gives the whole double pole at once ({len(full)} operators); "
      f"it contains these {len(collected)} with the same values: {same}")
