"""Compare the finite determining formula for the total J J simple and double poles
(research/analytic work/associativity_bc_analytic_handoff.zip, research/analytic_general_reconstruction.py,
class Reconstructor) with the engine's exact sl(3) solutions, over every label pair the engine has:
two loops at label totals (2,2), (2,3), (3,2), (3,3), (2,4), (4,2); three loops at (3,3).

The engine imposes all J J J Jacobi identities at these totals plus fibre-SL(2) covariance, with
b, c on all invariant tensors.  The formula is evaluated by the handoff's own code, unchanged.

    PYTHONPATH=. python3 research/checks/compare_determining_formula.py <engine cache dir> <handoff research dir> [colour pairs per split]
"""
import os, pickle, random, sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.paper import Paper
from assoc.solve import operator_terms, pairs_with_total

cache, their_dir = sys.argv[1], sys.argv[2]
NCOL = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sys.path.append(their_dir)
import analytic_general_reconstruction as AGR          # noqa: E402  (the handoff's code)

g = sl(3)
PERM = [0, 2, 1, 4, 3, 5, 6, 7]       # handoff basis E12,E21,E13,E31,E23,E32,H1,H2 -> ours
INV = [PERM.index(i) for i in range(8)]


class Known(dict):
    def __contains__(self, k):
        return True
    def __getitem__(self, k):
        return {None: self.get(k, Fr(0))}


TWOFILE = os.environ.get('TWOFILE', "two_loop_sl3_6.pkl")
THREEFILE = os.environ.get('THREEFILE', "three_loop_sl3_33.pkl")
known2 = pickle.load(open(os.path.join(cache, TWOFILE), 'rb'))
sol3, _ = pickle.load(open(os.path.join(cache, THREEFILE), 'rb'))
P = {2: Paper(g, 2), 3: Paper(g, 3, known=known2)}
SOL = {2: Known(known2), 3: sol3}
rnd = random.Random(5)


def ours(m, t, r, a, b, pole):
    return {mono: row[None] for (q, mono), row in operator_terms(P[m], SOL[m], t, r, a, b).items() if q == pole}


def theirs(R, m, t, r, a, b, pole):
    poly = (R.c if pole == 1 else R.b)(m, t, r, INV[a], INV[b])
    out = {}
    for mono, v in poly.items():
        key = P[m].alg.sort([(('Jt', PERM[d], tuple(k)), nd) for nd, d, k in mono])
        out[key] = out.get(key, 0) + v
    return {k: v for k, v in out.items() if v != 0}


cases = [(2, T) for T in ((2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2))] + [(3, (3, 3))]
if os.environ.get('CASES'):          # e.g. CASES="2:3,4 2:4,3 2:2,5 2:5,2 3:3,4 3:4,3"
    cases = [(int(c.split(':')[0]), tuple(int(x) for x in c.split(':')[1].split(','))) for c in os.environ['CASES'].split()]
for conv in ((0, 'preimage'), (1, 'casimir')):
    R = AGR.Reconstructor(lower_first=conv[0], inversion=conv[1])
    print(f"lowering direction {conv[0]}, inversion '{conv[1]}':", flush=True)
    for m, T in cases:
        t0 = time.time()
        res = {1: [0, 0, 0], 2: [0, 0, 0]}
        for t, r in pairs_with_total(T):
            cols = list(product(range(8), repeat=2))
            if NCOL and len(cols) > NCOL:
                cols = rnd.sample(cols, NCOL)
            for a, b in cols:
                for pole in (1, 2):
                    x, y = ours(m, t, r, a, b, pole), theirs(R, m, t, r, a, b, pole)
                    for mono in set(x) | set(y):
                        res[pole][0] += 1
                        res[pole][1] += x.get(mono, 0) != y.get(mono, 0)
                        res[pole][2] += (mono in x) != (mono in y)
        print(f"   {m} loops, total {T}: simple pole {res[1][0]} coefficients, differ {res[1][1]};  "
              f"double pole {res[2][0]} coefficients, differ {res[2][1]}  [{time.time()-t0:.0f}s]", flush=True)
    if conv == (0, 'preimage') and '--one' in sys.argv:
        break
