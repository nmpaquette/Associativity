"""Which of the printed OPE coefficients respect the linear fibre-SL(2) action?

    PYTHONPATH=. python3 research/checks/sl2_covariance.py
"""
from collections import Counter
from itertools import product
from assoc.algebra import su2_eps
from assoc.paper import Paper, covariance_rows

g = su2_eps()
L = 3
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
P = Paper(g, 2, cbasis='general')
viol, examples = Counter(), {}
total = Counter()
for ta, tb in (('J', 'J'), ('Jt', 'J'), ('E', 'J'), ('F', 'J')):
    for g1 in P.gens(ta, labels):
        for g2 in P.gens(tb, labels):
            for (q, mono), row in covariance_rows(P, g1, g2):
                order = (sum({'Jt': 2}.get(l[0][0], 0) for l in mono) - (2 if ta == 'Jt' else 0)) // 2
                content = "".join(sorted(l[0][0][0] if l[0][0] != 'Jt' else 't' for l in mono))
                sig = (ta + tb, f"pole {q}", f"order {order}", content)
                total[sig] += 1
                if set(row) == {None}:
                    viol[sig] += 1
                    examples.setdefault(sig, (g1[-1], g2[-1], [(l[0][0], l[0][-1], l[1]) for l in mono], row[None]))
print("output content: J, F, E = that generator; t = Jtilde.  Violations = rows with no unknowns.")
for sig in sorted(total):
    mark = f"VIOLATED in {viol[sig]} rows; e.g. {examples[sig]}" if viol[sig] else "ok / only unknowns"
    print(" ", sig, f"rows={total[sig]}:", mark)
