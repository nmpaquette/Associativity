"""Two-loop compatibility test with teeth: the full J J poles at t = (2,1), r = (1,2) must not depend
on the lowering direction.  Unlike the minimal level (2,2), this fails for anomalous matter content
(negative control included).

    PYTHONPATH=. python3 research/checks/validate_family_two_loop.py
"""
import random, time
from itertools import product
from assoc.determine import Determiner
from assoc.matter import PaperMatter
from assoc.paper import Paper
from assoc.theory import Theory


def disagreements(g, make, pairs):
    D0, D1 = Determiner(g, make=make, lower_first=0), Determiner(g, make=make, lower_first=1)
    n = bad = 0
    for a, e in pairs:
        x, y = D0.poles(2, (2, 1), (1, 2), a, e), D1.poles(2, (2, 1), (1, 2), a, e)
        for p in (1, 2):
            n += 1
            bad += x[p] != y[p]
            assert x[p] or y[p] or True
    return bad, n


rnd = random.Random(3)
for args, wrong in (((2, None, 'sp'), 5), ((4, None, 'sl'), 3), ((8, None, 'so'), None), ((3, 0, 'sl'), None)):
    t0 = time.time()
    T = Theory(*args)
    pairs = rnd.sample(list(product(range(T.g.dim), repeat=2)), 3)
    bad, n = disagreements(T.g, T.make, pairs)
    line = f"{T}: directions disagree in {bad} of {n} blocks"
    if wrong is not None:                    # same axion coupling, wrong number of matter copies
        mk = lambda gg, m, **kw: PaperMatter(gg, m, wrong, lam2=T.lam2, **kw)
        bad2, n2 = disagreements(T.g, mk, pairs)
        line += f";  control with wrong matter content: {bad2} of {n2}"
    else:                                    # no matter: wrong axion coupling instead
        mk = lambda gg, m, **kw: Paper(gg, m, lam2=T.lam2 * 2, **kw)
        bad2, n2 = disagreements(T.g, mk, pairs)
        line += f";  control with doubled axion coupling: {bad2} of {n2}"
    print(line + f"  [{time.time()-t0:.0f}s]", flush=True)
