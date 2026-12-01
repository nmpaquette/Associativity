"""Tabulate the chain coefficients c_p of the J J simple pole in the paper's normalisation,

    c^(m)[k]^{d_1..d_m}_{ab} = (2h - T(R)) sum_{p=1}^{m} c_p(k_1..k_m) K^{d_2..d_p d_1 d_{p+1}..d_m}_{ab}

on :dJt_{d_1}[k_1] prod_{j>=2} Jt_{d_j}[k_j]:, units (hbar/16 pi^2)^m.

Computed in sl(2) with N_f = 8 flavours, where the axion decouples (lam-hat = 0) so that the
e-terms are absent and the chain coefficients can be read off unambiguously (the chains are
linearly independent in sl(2) through m = 3).  Covariant scheme; all J J J identities at the
listed label totals plus fibre-SL(2) covariance.  Writes data/c_table.json.

    PYTHONPATH=. python3 research/checks/tabulate_c.py [max loops = 3]
"""
import json, sys, time
from fractions import Fraction as Fr
from assoc.algebra import sl
from assoc.matter import PaperMatter
from assoc.solve import known_from, pairs_with_total, solve_order

MAXM = int(sys.argv[1]) if len(sys.argv) > 1 else 3
NF = 8
g = sl(2)
mk = lambda gg, N, **kw: PaperMatter(gg, N, NF, lam2=0, cbasis='chain', **kw)
TOT = {2: [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2), (3, 4), (4, 3), (2, 5), (5, 2)],
       3: [(3, 3), (3, 4), (4, 3)]}
table, known = [], {}
norm = None
for m in range(2, MAXM + 1):
    t0 = time.time()
    P, sol, free, bad, n = solve_order(g, m, TOT[m], known=known, make=mk)
    assert not bad, f"{m} loops inconsistent"
    norm = Fr(2 * g.hvee) / P.colour                 # chain_basis carries 2h; the paper (2h - T(R))
    undetermined = 0
    for T in TOT[m]:
        for t, r in pairs_with_total(T):
            keys = sorted({k for k in list(sol) + free if k[0] == 'c' and k[1] == m and k[2] == t and k[3] == r}, key=repr)
            for k in keys:
                if k in free or not set(sol[k]) <= {None}:
                    undetermined += 1
                    continue
                v = sol[k].get(None, 0) * norm
                if v != 0:
                    table.append({"m": m, "t": list(t), "r": list(r), "p": k[4], "k": [list(x) for x in k[5]], "c": str(v)})
    print(f"{m} loops: totals {TOT[m]}: {n} equations, consistent; non-zero c_p entries so far {len(table)}; "
          f"undetermined c entries: {undetermined} [{time.time()-t0:.0f}s]", flush=True)
    known.update(known_from(sol, free, m))
meta = {"description": "chain coefficients c_p^(m)_(t,r)(k_1..k_m) of the J J simple pole; see research/checks/tabulate_c.py",
        "normalisation": "c[k]^{d_1..d_m}_{ab} = (2h - T(R)) sum_p c_p(k) K^{d_2..d_p d_1 d_{p+1}..d_m}_{ab}; units (hbar/16 pi^2)^m",
        "computed_in": f"sl(2), N_f = {NF} (lam-hat = 0), covariant scheme", "label_totals": {str(m): TOT[m] for m in range(2, MAXM + 1)},
        "one_loop": "c_1^(1)_(t,r) = (t2 r1 - t1 r2)/12"}
json.dump({"meta": meta, "entries": table}, open("data/c_table.json", "w"), indent=0)
print(f"wrote data/c_table.json with {len(table)} entries")
