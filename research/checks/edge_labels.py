"""E J J associativity (3.5) for edge labels of E[t] (t^1 = 0 or t^2 = 0).

Run from the project root:   PYTHONPATH=. python3 research/checks/edge_labels.py
"""
import sys
sys.path.insert(0, "checks")
import _ejj as A
import assoc.coeffs as co
from assoc.algebra import sl

g = sl(2)
RS = [((0, 1), (1, 0)), ((1, 1), (1, 0)), ((1, 1), (0, 2)), ((2, 0), (0, 1)), ((1, 2), (1, 1)), ((2, 1), (0, 2)), ((1, 1), (1, 1)), ((2, 1), (1, 2))]
for m in (1, 2):
    for cont in (False, True):
        co.EDGE_CONTINUATION = cont
        line = []
        for t in [(2, 0), (3, 0), (0, 3), (4, 0), (0, 4), (5, 0), (2, 1), (3, 1)]:
            bad = tot = 0
            for r, s in RS:
                x, y = A.ejj(g, m, t, r, s); bad += x; tot += y
            line.append(f"{t}: {bad}/{tot}")
        print(f"m={m}, j at label t-1 {'continued' if cont else 'set to zero '}: failures by t   " + "  ".join(line), flush=True)
co.EDGE_CONTINUATION = True
