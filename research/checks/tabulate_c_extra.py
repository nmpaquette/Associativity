"""Two-loop c_p at further label totals (same setup and format as tabulate_c.py), written to
data/c_table_two_loop_extra.json; used as out-of-sample data for closed-form candidates.

    PYTHONPATH=. python3 research/checks/tabulate_c_extra.py 4,4 3,5 5,3
"""
import json, sys, time
from fractions import Fraction as Fr
from assoc.algebra import sl
from assoc.matter import PaperMatter
from assoc.solve import pairs_with_total, solve_order

tots = [tuple(int(x) for x in a.split(',')) for a in sys.argv[1:]] or [(4, 4), (3, 5), (5, 3)]
g = sl(2)
mk = lambda gg, N, **kw: PaperMatter(gg, N, 8, lam2=0, cbasis='chain', **kw)
t0 = time.time()
P, sol, free, bad, n = solve_order(g, 2, tots, make=mk)
assert not bad
norm = Fr(2 * g.hvee) / P.colour
table, und = [], 0
for T in tots:
    for t, r in pairs_with_total(T):
        for k in sorted({k for k in list(sol) + free if k[0] == 'c' and k[2] == t and k[3] == r}, key=repr):
            if k in free or not set(sol[k]) <= {None}:
                und += 1
                continue
            v = sol[k].get(None, 0) * norm
            if v != 0:
                table.append({"m": 2, "t": list(t), "r": list(r), "p": k[4], "k": [list(x) for x in k[5]], "c": str(v)})
json.dump({"meta": {"label_totals": {"2": tots}}, "entries": table}, open("data/c_table_two_loop_extra.json", "w"), indent=0)
print(f"totals {tots}: {n} equations; {len(table)} non-zero entries; undetermined {und} [{time.time()-t0:.0f}s]")
