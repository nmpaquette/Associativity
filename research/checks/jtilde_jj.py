"""Tensor-level check of {Jt_a[t]{J_b[r]J_c[s]}_1}_1 = {J_b{Jt_a J_c}_1}_1 - {J_c{Jt_a J_b}_1}_1 (pure Jt content)."""
import sys, itertools
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import sl
from assoc.fcoeff import *

def residual(g, m, t, r, s, flip=1):
    bad = tot = 0
    for a, b, c in product(range(g.dim), repeat=3):
        P = {}
        def add(letters, coef):
            if coef == 0: return
            k = tuple(sorted(letters)); P[k] = P.get(k, 0) + coef
        # LHS
        for n in range(0, m + 1):
            q = m - n
            for Kt in compositions(sub(add_(r, s), (n, n)), n + 1):
                fv = f(n, r, s, Kt)
                if fv == 0: continue
                for D, cv in g.chain(n + 1).get((b, c), ()):
                    for p in range(n + 1):
                        d1, k1 = D[p], Kt[p]
                        rest = [(D[i], Kt[i]) for i in range(n + 1) if i != p]
                        totk = sub(add_(t, k1), (q, q))
                        if not nonneg(totk): continue
                        for L in compositions(totk, q + 1):
                            gv = f(q, t, k1, L)
                            if gv == 0: continue
                            for G, chv in g.chain(q + 1).get((a, d1), ()):
                                add(rest + list(zip(G, L)), fv * cv * gv * chv)
        # RHS
        for sign, x, lx, y, ly in ((1, b, r, c, s), (-1, c, s, b, r)):
            # sign * {J_x[lx] {Jt_a[t] J_y[ly]}_1}_1
            for n in range(0, m + 1):
                q = m - n
                for Kt in compositions(sub(add_(t, ly), (n, n)), n + 1):
                    fv = f(n, t, ly, Kt)
                    if fv == 0: continue
                    for D, cv in g.chain(n + 1).get((a, y), ()):
                        for j in range(n + 1):
                            rest = [(D[i], Kt[i]) for i in range(n + 1) if i != j]
                            totk = sub(add_(Kt[j], lx), (q, q))
                            if not nonneg(totk): continue
                            for L in compositions(totk, q + 1):
                                gv = f(q, Kt[j], lx, L)
                                if gv == 0: continue
                                for G, chv in g.chain(q + 1).get((D[j], x), ()):
                                    add(rest + list(zip(G, L)), -sign * (-1) * flip**(q>0 and n>0) * fv * cv * gv * chv)
        for k, v in P.items():
            tot += 1; bad += v != 0
    return bad, tot
add_ = add
if __name__ == '__main__':
    N = int(sys.argv[1]); g = sl(N)
    for m in (1, 2):
        for t, r, s in [((1,1),(1,0),(0,1)), ((1,1),(1,1),(0,1)), ((1,1),(1,1),(1,1)), ((1,2),(1,1),(1,0)), ((2,1),(1,1),(1,1)), ((2,2),(1,1),(1,1))]:
            print(g.name, 'm', m, t, r, s, 'nonzero residual monomials / total:', residual(g, m, t, r, s))
