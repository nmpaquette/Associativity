"""Tensor-resolved three-loop simple pole of J J in sl(3) at label total (3,3).

Reads the solution written by   SAMPLE=48 PYTHONPATH=. python3 research/checks/three_loop.py <dir> sl3 3,3
and fits the operator coefficient of :dJt_{d1}[0] Jt_{d2}[0] Jt_{d3}[0]: to

    C = 2h sum_sigma c_sigma K^{sigma(d1 d2 d3)}_{ab}                     (six chain orderings)
      + lam2 [ e_ai_b  delta_a^{d_i} f_b^{d_j d_k} + e_bi_a delta_b^{d_i} f_a^{d_j d_k}
             + e_gij   K^{d_i d_j} f_ab^{d_k}     + e_gab  K_ab f^{d1 d2 d3} ]   (ten one-f tensors)

with f_b^{de} = K^{dx} f_{xb}^e, f^{cde} = K^{cx} K^{dy} f_{xy}^e, 2h = 6, lam2 = -3.
The operator is symmetric in (d2, d3), so only the symmetrised tensors are determined.

    PYTHONPATH=. python3 research/checks/three_loop_table.py <dir>
"""
import os, pickle, sys
from fractions import Fraction as Fr
from itertools import permutations, product
from assoc.algebra import sl
from assoc.csolve import solve_sparse
from assoc.paper import Paper
from assoc.solve import operator_terms

d0 = sys.argv[1]
g = sl(3)
z = (0, 0)
known2 = pickle.load(open(os.path.join(d0, "two_loop_sl3_6.pkl"), 'rb'))
sol, free = pickle.load(open(os.path.join(d0, "three_loop_sl3_33.pkl"), 'rb'))
P = Paper(g, 3, known=known2)
D = range(g.dim)
ch = {ab: dict(lst) for ab, lst in g.chain(3).items()}
fup = [[[sum(g.Kup[d][x] * g.f[x][b][e] for x in D) for e in D] for d in D] for b in D]      # f_b^{de}
f3 = [[[sum(g.Kup[c][x] * fup[x][d][e] for x in D) for e in D] for d in D] for c in D]        # f^{cde} = K^{cx} f_x^{de}
perms = list(permutations(range(3)))


def tensors(a, b, d):
    out = {}
    for s in perms:
        out['c' + ''.join(str(i + 1) for i in s)] = 6 * ch.get((a, b), {}).get(tuple(d[i] for i in s), 0)
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        out[f'e_a{i+1}_b{j+1}{k+1}'] = P.lam2 * int(a == d[i]) * fup[b][d[j]][d[k]]
        out[f'e_b{i+1}_a{j+1}{k+1}'] = P.lam2 * int(b == d[i]) * fup[a][d[j]][d[k]]
        out[f'e_g{j+1}{k+1}_f{i+1}'] = P.lam2 * g.Kup[d[j]][d[k]] * g.f[a][b][d[i]]
    out['e_gab_f123'] = P.lam2 * g.Kdn[a][b] * f3[d[0]][d[1]][d[2]]
    return out


names = sorted(tensors(0, 0, (0, 0, 0)))
for t, r in (((3, 0), (0, 3)), ((2, 1), (1, 2)), ((1, 2), (2, 1)), ((0, 3), (3, 0)), ((2, 2), (1, 1)), ((3, 1), (0, 2))):
    rows = []
    nz = 0
    for a, b in product(D, repeat=2):
        ops = operator_terms(P, sol, t, r, a, b)
        for d1 in D:
            for d2 in D:
                for d3 in range(d2, g.dim):
                    mono = P.alg.sort([(('Jt', d1, z), 1), (('Jt', d2, z), 0), (('Jt', d3, z), 0)])
                    val = ops.get((1, mono), {})
                    assert set(val) <= {None}
                    row = {None: -val.get(None, 0)}
                    nz += bool(val)
                    for dd in {(d1, d2, d3), (d1, d3, d2)}:
                        for n, v in tensors(a, b, dd).items():
                            if v != 0:
                                row[n] = row.get(n, 0) + v
                    rows.append(row)
    s2, f2, bad = solve_sparse(rows)
    if nz == 0:
        print(f"{t},{r}: zero")
        continue
    if bad:
        print(f"{t},{r}: {nz} non-zero operator coefficients, NOT in the span of these 16 tensors")
        continue
    print(f"{t},{r}: {nz} non-zero operator coefficients; fit exact; undetermined (redundant) directions: {len(f2)}")
    for n in names:
        if n in s2:
            v = s2[n]
            print(f"     {n:12s} = {v.get(None, 0)}" + "".join(f"  + ({c})*{k}" for k, c in v.items() if k is not None and c != 0))
        elif n in f2:
            print(f"     {n:12s} = free")
