"""E J J associativity (3.5) at tensor level, shared by appendix_audit.py and edge_labels.py.
(Kept in its own module so that importing it runs nothing.)"""
from fractions import Fraction as Fr
from itertools import permutations, product
from math import comb, factorial as fa

from assoc.algebra import sl, su2_eps
from assoc.coeffs import alpha, beta, b_scalar, bj_scalar, i_scalar, psum
from assoc.fcoeff import add, compositions, f, f1, nonneg, sub

def ejj(gg, m, t, r, s, sgn=1):
    RR = range(gg.dim); bad = tot = 0
    def bjT(n, T, Rr, x):     # beta(T) j^(n)_{(T,Rr)}[k]^{d..}_x
        for ks in compositions(sub(add(T, Rr), (n + 1, n + 1)), n + 1):
            v = bj_scalar(n, T, Rr, ks) * (sgn if n >= 1 else 1)
            if v:
                for D, tv in gg.jtensor(n + 1).get(x, ()):
                    yield ks, D, v * tv
    for b, c in product(RR, repeat=2):
        Pm = {}
        def put(letters, coef):
            key = tuple(sorted(letters)); Pm[key] = Pm.get(key, 0) + coef
        for n in range(m + 1):
            q = m - n
            for Kt in compositions(sub(add(r, s), (n, n)), n + 1):
                fv = f(n, r, s, Kt)
                if not fv: continue
                for D, cv in gg.chain(n + 1).get((b, c), ()):
                    for p in range(n + 1):
                        rest = [(D[i], Kt[i]) for i in range(n + 1) if i != p]
                        for L, G, v in bjT(q, t, Kt[p], D[p]):
                            put(rest + list(zip(G, L)), fv * cv * v)
        for sign, x, lx, y, ly in ((1, b, r, c, s), (-1, c, s, b, r)):
            for n in range(m + 1):
                q = m - n
                for Kt, D, v in bjT(n, t, ly, y):
                    for j in range(n + 1):
                        rest = [(D[i], Kt[i]) for i in range(n + 1) if i != j]
                        tk = sub(add(Kt[j], lx), (q, q))
                        if not nonneg(tk): continue
                        for L in compositions(tk, q + 1):
                            gv = f(q, Kt[j], lx, L)
                            if not gv: continue
                            for G, chv in gg.chain(q + 1).get((D[j], x), ()):
                                put(rest + list(zip(G, L)), sign * v * gv * chv)
        tot += len(Pm); bad += sum(v != 0 for v in Pm.values())
    return bad, tot
