"""Two-loop study of c: comparison with (B.41), (B.42), (B.49) and the sl(3) test.

Run from the project root:   PYTHONPATH=. python3 research/checks/two_loop.py
"""
from fractions import Fraction as Fr
from itertools import product

import assoc.csolve as cs
from assoc.algebra import sl, trace_basis
from assoc.coeffs import b_scalar, bj_scalar, i_scalar
from assoc.csolve import Poly, solve, solve_c
from assoc.fcoeff import add, compositions, f, sub


def S(fn, tot):
    return sum(fn(l1, l2) for l1, l2 in compositions(tot, 2))


def c1_paper(t, r, k1, k2):
    """Eq. (B.41), units u^2."""
    F2 = lambda *a: f(2, t, r, a)
    p1 = sub(add(t, r), (1, 1))
    v = Fr(1, 3) * i_scalar(1, t, r, (k2, k1)) - Fr(1, 3) * bj_scalar(1, t, r, (k1, k2)) + Fr(1, 3) * bj_scalar(1, t, r, (k2, k1))
    v += Fr(1, 2) * S(lambda l1, l2: f(1, t, r, (l1, l2)) * f(1, l2, l1, (k1, k2)), p1)
    v += -Fr(1, 2) * S(lambda l1, l2: F2(l1, l2, k2), k1) - Fr(1, 2) * S(lambda l1, l2: F2(l1, k2, l2), k1)
    v += 2 * S(lambda l1, l2: F2(l1, l2, k1), k2) + S(lambda l1, l2: F2(l1, k1, l2), k2) + S(lambda l1, l2: F2(k1, l1, l2), k2)
    return v


def c2_paper(t, r, k1, k2):
    """Eq. (B.42), units u^2."""
    F2 = lambda *a: f(2, t, r, a)
    p1 = sub(add(t, r), (1, 1))
    v = Fr(1, 6) * i_scalar(1, t, r, (k1, k2)) - Fr(1, 6) * i_scalar(1, r, t, (k2, k1))
    v += -Fr(1, 6) * bj_scalar(1, t, r, (k2, k1)) + Fr(1, 6) * bj_scalar(1, t, r, (k1, k2))
    v += Fr(1, 6) * bj_scalar(1, r, t, (k1, k2)) - Fr(1, 6) * bj_scalar(1, r, t, (k2, k1))
    v += Fr(1, 2) * S(lambda l1, l2: f(1, t, r, (l1, l2)) * f(1, l2, l1, (k1, k2)), p1)
    v += S(lambda l1, l2: F2(l1, l2, k2), k1) + Fr(1, 2) * S(lambda l1, l2: F2(l1, k2, l2), k1) + Fr(1, 2) * S(lambda l1, l2: F2(k2, l1, l2), k1)
    v += -S(lambda l1, l2: F2(l1, l2, k1), k2) - S(lambda l1, l2: F2(l1, k1, l2), k2) - S(lambda l1, l2: F2(k1, l1, l2), k2)
    return v


def part1():
    print("1. sl(2), two loops, the paper's chain ansatz for c")
    g = sl(2)
    P = [(a, b) for a in range(3) for b in range(3)]
    for sj in (1, -1):
        cs.SJ = sj
        n = mm = b49 = 0
        for t in P:
            for r in P:
                if t > r or min(t[0] + r[0], t[1] + r[1]) < 2:
                    continue
                sol, free, bad = solve_c(g, 2, t, r)
                assert not bad and not free
                val = {k: v[None] for k, v in sol.items()}
                for (T, R, p, ks), v in val.items():
                    n += 1
                    mm += v != (c1_paper if p == 1 else c2_paper)(T, R, *ks)
                    if p == 1:
                        b49 += b_scalar(2, T, R, ks) != v + val[(R, T, 2, ks)]
        print(f"   j-term sign {sj:+d}: unique solution; differs from (B.41)/(B.42) in {mm}/{n} values;"
              f" (B.49) with the closed-form b fails in {b49} cases")
    cs.SJ = 1


def part2():
    print("2. sl(3), two loops, c expanded on ALL invariant tensors (trace basis)")
    g = sl(3)
    tb = trace_basis(g, 2)
    lam2 = -g.lam2 / 3
    for t, r in [((1, 1), (1, 1)), ((0, 2), (2, 0)), ((0, 1), (2, 1)), ((1, 1), (1, 2)), ((0, 2), (2, 1)), ((1, 0), (1, 3))]:
        out = []
        for free_i in (False, True):
            cs.SI = 0 if free_i else 1
            rows = []
            for T, R in ([(t, r)] if t == r else [(t, r), (r, t)]):
                for a, b, c in product(range(g.dim), repeat=3):
                    P = cs.equations_poly(g, 2, T, R, (a, b, c), tb)
                    if free_i:   # same tensor as the i-term, scalar left unknown
                        for ks in compositions(sub(add(T, R), (2, 2)), 2):
                            for D, cv in g.chain(1).get((a, b), ()):
                                P.add_d([(0, c, ks[0]), (0, D[0], ks[1])], -lam2 * cv, ("I", T, R, ks))
                    rows += list(P.terms.values())
            sol, free, bad = solve(rows)
            if not free_i:
                out.append("i as in paper: " + ("INCONSISTENT" if bad else "consistent"))
            else:
                sh = [str(sol[k][None] - i_scalar(1, k[1], k[2], k[3])) for k in sorted(sol, key=repr)
                      if k[0] == "I" and k[1] == t and len(sol[k]) == 1]
                out.append("coefficient of the F-type structure left free: " + ("INCONSISTENT" if bad else "consistent")
                           + f", required value minus paper's i = {sh}")
        cs.SI = 1
        print(f"   t={t} r={r} t+r={add(t, r)}: " + "; ".join(out))


if __name__ == "__main__":
    part1()
    part2()
