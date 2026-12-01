"""Compare the direct double-pole formula ('research/analytic work/full_b_double_pole_source.zip',
research/full_b_forest_inverse.py, class DirectB: the full b_lambda from a finite sum of
transfers on a known source, with no unknown c) with the engine's exact sl(3) solutions:
two loops at label totals (2,2), (2,3), (3,2), (3,3), (2,4), (4,2); three loops at (3,3).
The handoff code is run unchanged.

    PYTHONPATH=. python3 research/checks/compare_direct_b.py research/engine <extracted bundle dir>/research
"""
import os, pickle, sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.paper import Paper
from assoc.solve import operator_terms, pairs_with_total

cache, their_dir = sys.argv[1], sys.argv[2]
sys.path.append(their_dir)
import full_b_forest_inverse as FB                      # noqa: E402  (the handoff's code)

g = sl(3)
PERM = [0, 2, 1, 4, 3, 5, 6, 7]       # handoff basis E12,E21,E13,E31,E23,E32,H1,H2 -> ours
INV = [PERM.index(i) for i in range(8)]


class Known(dict):
    def __contains__(self, k):
        return True
    def __getitem__(self, k):
        return {None: self.get(k, Fr(0))}


known2 = pickle.load(open(os.path.join(cache, "two_loop_sl3_6.pkl"), 'rb'))
sol3, _ = pickle.load(open(os.path.join(cache, "three_loop_sl3_33.pkl"), 'rb'))
P = {2: Paper(g, 2), 3: Paper(g, 3, known=known2)}
SOL = {2: Known(known2), 3: sol3}
cases = [(2, T) for T in ((2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2))] + [(3, (3, 3))]
for lower_first in (0, 1):
    B = FB.DirectB(lower_first=lower_first)
    print(f"lowering direction {lower_first}:", flush=True)
    for m, T in cases:
        t0 = time.time()
        n = bad = 0
        for t, r in pairs_with_total(T):
            for a, b in product(range(8), repeat=2):
                mine = {mono: row[None] for (q, mono), row in operator_terms(P[m], SOL[m], t, r, a, b).items() if q == 2}
                theirs = {}
                for mono, v in B.b(m, t, r, INV[a], INV[b]).items():
                    key = P[m].alg.sort([(('Jt', PERM[d], tuple(k)), nd) for nd, d, k in mono])
                    theirs[key] = theirs.get(key, 0) + v
                for mono in set(mine) | set(theirs):
                    n += 1
                    bad += mine.get(mono, 0) != theirs.get(mono, 0)
        print(f"   {m} loops, total {T}: double pole, {n} operator coefficients; differ {bad}  [{time.time()-t0:.0f}s]", flush=True)
