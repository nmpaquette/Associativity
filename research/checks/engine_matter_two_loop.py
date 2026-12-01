"""Two loops with matter: sl(2), N_f (F + Fbar); N_f = 8 has no axion (lam = 0).

    PYTHONPATH=. python3 research/checks/engine_matter_two_loop.py [nf] [L]
"""
import sys, time
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.csolve import solve
from assoc.matter import PaperMatter

# This script documents a result obtained with the PRINTED i of (B.13)-(B.15) and j of (B.12);
# the package defaults are now the corrected, SL(2)-covariant i and j.
PRINTED = {'i': 'paper', 'j': 'paper'}


nf = int(sys.argv[1]) if len(sys.argv) > 1 else 8
L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
g = sl(2)
z = (0, 0)
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
P = PaperMatter(g, 2, nf, lam2=-Fr(8 - nf) / 3, mode=PRINTED)
print(f"sl2 N_f={nf}: lambda^2={8-nf}, T(R)={P.rep.TR}, colour factor 2h-T(R)={P.colour}; labels |t|<={L}")
# 1. sectors without unknowns: pure verification of f, a, a_*, d_*, e_*, h_* at two loops
small = [t for t in labels if t[0] + t[1] <= 2]
for ty in (('Jt', 'J', 'J'), ('M', 'J', 'J'), ('Mt', 'J', 'J'), ('Mt', 'M', 'J'), ('J', 'M', 'Mt'), ('J', 'J', 'M')):
    t0 = time.time()
    rows = P.equations(product(*[P.gens(x, small) for x in ty]))
    print(f"  {ty}: violations={len(rows)} [{time.time()-t0:.0f}s]", flush=True)
# 2. J J J with the two-loop b, c unknown (all invariant tensors)
t0 = time.time()
J = P.gens('J', labels)
rows = P.equations(product(J, J, J))
print(f"  JJJ: rows={len(rows)} [{time.time()-t0:.0f}s]", flush=True)
zero = lambda k: k[2] == z or k[3] == z
def run(name, drop):
    rr = [{k: v for k, v in r.items() if k is None or not drop(k)} for r in rows]
    sol, free, bad = solve(rr)
    print(f"  {name}: consistent={not bad} free={len(free)}", flush=True)
    return sol, free, bad
run("J[0]J[K] tree-level (all zero-label two-loop terms = 0)", zero)
run("no double poles at all (every two-loop b = 0), zero-label c free", lambda k: k[0] == 'b')
run("no double poles and J[0] tree-level", lambda k: k[0] == 'b' or zero(k))
sol, free, bad = run("nothing imposed", lambda k: False)
if not bad:
    for k in sorted([k for k in list(sol) + free if zero(k)], key=repr):
        if k in sol:
            v = sol[k]
            print("     ", k, "=", " + ".join((str(c) if kk is None else f"({c})*{kk[:4]}") for kk, c in v.items() if c != 0) or "0")
        else:
            print("     ", k, "= free")
