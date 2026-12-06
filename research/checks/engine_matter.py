"""Matter sector with the general engine: sl(2) with N_f (F + Fbar), N_f = 8 (axion decouples).

    PYTHONPATH=. python3 research/checks/engine_matter.py [N] [L] [nf]
"""
import sys, time
from itertools import product
from assoc.algebra import sl
from assoc.linsolve import solve
from assoc.matter import PaperMatter

N = int(sys.argv[1]) if len(sys.argv) > 1 else 0
L = int(sys.argv[2]) if len(sys.argv) > 2 else 1
nf = int(sys.argv[3]) if len(sys.argv) > 3 else 8
g = sl(2)
labels = [(x, y) for x in range(L + 1) for y in range(L + 1) if x + y <= L]
P = PaperMatter(g, N, nf, lam2=0)
print(f"{g.name}, N_f={nf}: dim R = {P.rep.dim}, T(R) = {P.rep.TR}, 2h^vee = {2*g.hvee}, order {N}, labels |t|<={L}")
z = (0, 0)
rows = []
types = ('J', 'Jt', 'M', 'Mt')
for ty in product(types, repeat=3):
    nm = ty.count('M') + ty.count('Mt')
    if ty.count('J') + nm < 2 or nm == 3 or (nm == 1) or ty.count('Jt') > 1:
        if not (ty.count('J') >= 2 and nm == 1):
            if not ty.count('J') == 3 and not (ty.count('J') == 2 and ty.count('Jt') == 1):
                continue
    t0 = time.time()
    gl = [P.gens(x, labels, flavours=(0, 1) if x == 'Mt' else (0,)) if x in ('M', 'Mt') else P.gens(x, labels) for x in ty]
    r = P.equations(product(*gl))
    print(f"  {ty}: rows={len(r)} with no unknowns={sum(1 for x in r if set(x) == {None})} [{time.time()-t0:.0f}s]", flush=True)
    rows += r
if N >= 1:
    rows = [{k: v for k, v in r.items() if k is None or not (k[2] == z or k[3] == z)} for r in rows]
    sol, free, bad = solve(rows)
    print(f"consistent={not bad} free={len(free)}")
    # compare b, c with the pure-gauge one-loop values in the same basis
    from assoc.paper import Paper
    P0 = Paper(g, N)
    J = P0.gens('J', labels)
    s0, f0, bad0 = solve([{k: v for k, v in r.items() if k is None or not (k[2] == z or k[3] == z)}
                          for r in P0.equations(product(J, J, J))])
    ratios = {}
    for k, v in sol.items():
        if k[0] in ('b', 'c') and k[2] in labels and k[3] in labels and set(v) <= {None} and k in s0 and set(s0[k]) <= {None}:
            x, y = v.get(None, 0), s0[k].get(None, 0)
            if y != 0:
                ratios.setdefault(k[0], set()).add(x / y)
            elif x != 0:
                ratios.setdefault(k[0], set()).add('nonzero/0')
    print("ratio (with matter)/(pure gauge, axion):", ratios, "  expected (2h - T(R))/2h =", (2*g.hvee - P.rep.TR) / (2*g.hvee))
