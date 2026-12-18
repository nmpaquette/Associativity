"""The formula reference docs/coefficients/closed_form_coefficients_reference.pdf against the code.

Formulas of the reference are transcribed here independently of the package and compared with
`assoc.api`: the f path sum, i, j, the single-chain b and c_s, the short b_{2,0} and the quoted
values of Section 6 (the product families are in reference_products.py).  Equation numbers are those
of the reference.  Units: the reference keeps u = 1/(16 pi^2)
inside the coefficients, the package strips u^m; a product scalar X of the reference (multiplying
lam-hat^2, order u^(m-1)) is -3 times the package's P or Q scalar (multiplying lambda^2, units u^m).

    PYTHONPATH=. python3 research/checks/reference_formulas.py
"""
import sys
import time
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import permutations
from math import comb, factorial

from assoc import api

E1, E2, ONE = (1, 0), (0, 1), (1, 1)
add = lambda x, y: (x[0] + y[0], x[1] + y[1])
sub = lambda x, y: (x[0] - y[0], x[1] - y[1])
mul = lambda n, x: (n * x[0], n * x[1])
beta = lambda k: k[0] + k[1]
ok = lambda *ks: all(min(k) >= 0 for k in ks)


def seed(s, p, q):                                              # (2.4)
    if not ok(s, p, q):
        return Fr(0)
    return Fr(factorial(s[0]) * factorial(s[1]) * factorial(beta(p) + 1) * factorial(beta(q)),
              factorial(p[0]) * factorial(p[1]) * factorial(q[0]) * factorial(q[1]) * factorial(beta(s) + 1))


def supported(m, t, r, ks):                                     # (2.2)
    return (len(ks) == m + 1 and ok(t, r, *ks) and beta(t) >= m and beta(r) >= m
            and (sum(k[0] for k in ks), sum(k[1] for k in ks)) == (t[0] + r[0] - m, t[1] + r[1] - m))


@lru_cache(None)
def f1(t, r, k, l):                                             # (2.5)
    if not supported(1, t, r, (k, l)):
        return Fr(0)
    tot = Fr(0)
    for j in range(1, r[0] + 1):
        tot += seed(sub(add(t, r), mul(j, E1)), k, add(l, mul(1 - j, E1)))
        tot -= seed(sub(r, mul(j, E1)), sub(k, t), add(l, mul(1 - j, E1)))
    for j in range(1, r[1] + 1):
        tot -= seed(add(t, mul(r[1] - j, E2)), k, add(sub(l, mul(r[0], E1)), mul(1 - j, E2)))
    return tot


@lru_cache(None)
def f(m, t, r, ks):
    """(2.10), the path sum, evaluated state by state: (2.7)-(2.9)."""
    if m == 0:
        return Fr(-1) if supported(0, t, r, ks) else Fr(0)
    if not supported(m, t, r, ks):
        return Fr(0)
    if m == 1:
        return f1(t, r, *ks)
    tot = Fr(0)
    lplus = sub(sub(r, ONE), ks[-1])
    for h in range(beta(r)):
        d = add(mul(min(h, r[0]), E1), mul(max(0, h - r[0]), E2))
        eps = E1 if h < r[0] else E2
        rh, q = sub(r, d), sub(ks[-1], d)
        lminus = sub(add(add(ks[-2], q), ONE), eps)
        if ok(lminus, q):
            w = -f1(lminus, eps, ks[-2], q)
            if w:
                tot += w * f(m - 1, t, sub(rh, eps), ks[:-2] + (lminus,))
        if ok(lplus, q):
            w = f1(sub(rh, eps), eps, lplus, q)
            if w:
                tot += w * f(m - 1, t, lplus, ks[:-1])
    return tot


def i_ref(m, t, r, ks):                                         # (4.2)
    k1, rest = ks[0], ks[1:]
    tot = Fr(0)
    for j in range(1, m + 2):
        ins = lambda q, lst=rest: lst[:j - 1] + (q,) + lst[j - 1:]
        pre = rest[:j - 1]
        tot += ((k1[0] + 1) * (k1[1] + 1) * (t[0] - t[1] - sum(k[0] - k[1] for k in pre))
                * f(m, t, r, ins(add(k1, ONE))))
        br = t[0] * f(m, add(t, (-1, 1)), r, ins(add(k1, (0, 2))))
        for l in range(j - 1):
            lst = rest[:l] + (add(rest[l], (1, -1)),) + rest[l + 1:]
            br -= (rest[l][0] + 1) * f(m, t, r, ins(add(k1, (0, 2)), lst))
        tot += (k1[1] + 1) * (k1[1] + 2) * br
        br = t[1] * f(m, add(t, (1, -1)), r, ins(add(k1, (2, 0))))
        for l in range(j - 1):
            lst = rest[:l] + (add(rest[l], (-1, 1)),) + rest[l + 1:]
            br -= (rest[l][1] + 1) * f(m, t, r, ins(add(k1, (2, 0)), lst))
        tot -= (k1[0] + 1) * (k1[0] + 2) * br
    return -tot / (beta(k1) + 3)


def j_ref(m, t, r, ks):                                         # (4.4), (4.5)
    T, k1, rest = beta(t), ks[0], ks[1:]
    if T == 1:
        return Fr(t[1] * r[0] - t[0] * r[1]) if m == 0 and ks == (sub(add(t, r), ONE),) and ok(*ks) else Fr(0)
    tot = (t[0] * (t[0] - 1) * (k1[1] + 1) * f(m, sub(t, (2, 0)), r, (add(k1, (-1, 1)),) + rest)
           - t[0] * t[1] * (k1[0] - k1[1]) * f(m, sub(t, ONE), r, ks)
           - t[1] * (t[1] - 1) * (k1[0] + 1) * f(m, sub(t, (0, 2)), r, (add(k1, (1, -1)),) + rest))
    return tot / (T * (T - 1))


def b20_ref(m, t, r, ks):                                       # (5.5), in units u^(m-1)
    tot = Fr(0)
    for sg in permutations(range(m)):
        z = sg.index(0)
        rot = [x for x in sg[z + 1:] + sg[:z]]
        D = sum(1 for a in range(1, m - 1) if rot.index(a) > rot.index(a + 1))
        w = Fr((-1) ** D, comb(m - 2, D))
        for n in range(1, m + 1):
            inner = tuple(ks[s] for s in sg[n - 1:])
            total = add(mul(m - n, ONE), (sum(k[0] for k in inner), sum(k[1] for k in inner)))
            mid = tuple(ks[s] for s in sg[:n - 1])
            for x0 in range(total[0] + 1):
                for x1 in range(total[1] + 1):
                    x = (x0, x1)
                    y = sub(total, x)
                    v = f(n, t, r, (x,) + mid + (y,))
                    if v:
                        tot += w * v * f(m - n, y, x, inner)
    return tot / (m * (m - 1) ** 2)


def chain_ref(m, t, r, ks):                                     # (5.3)-(5.4) and (5.10)-(5.11)
    """Single-chain b and the marked c_1..c_m, in units u^m: returns (b, [c_1, ..., c_m])."""
    b, c = Fr(0), [Fr(0)] * m
    for n in range(1, m + 1):
        for d in range(1, n + 1):
            L = m - n + d
            for a in range(n - d + 1):
                for sg in permutations(range(1, L + 1)):
                    pos = {s: j for j, s in enumerate(sg, 1)}            # sigma^{-1}
                    desc = [pos[s] > pos[s + 1] for s in range(1, L)]
                    N = sum(desc) + (pos[L] >= d)                        # (5.3)
                    inner = tuple(ks[a + s - 1] for s in sg[d - 1:])
                    mid = tuple(ks[a + s - 1] for s in sg[:d - 1])
                    total = add(mul(m - n, ONE), (sum(k[0] for k in inner), sum(k[1] for k in inner)))
                    ff = Fr(0)
                    for x0 in range(total[0] + 1):
                        for x1 in range(total[1] + 1):
                            x = (x0, x1)
                            y = sub(total, x)
                            v = f(n, t, r, ks[:a] + (x,) + mid + (y,) + ks[a + L:])
                            if v:
                                ff += v * f(m - n, y, x, inner)
                    if not ff:
                        continue
                    sign = (-1) ** N
                    wb = Fr(2 * sign * factorial(N) * factorial(L + 1 - N), factorial(L + 2))
                    b += wb * ff
                    for i in range(1, m + 1):
                        h = i - a
                        if h <= 0:
                            v = wb
                        elif h > L:
                            continue
                        else:                                            # (5.11)
                            br = 1 + (pos[h] < d) - 2 * (pos[L] < d) + 2 * sum(desc[h - 1:])
                            v = Fr(sign * factorial(N) * factorial(L - N), factorial(L + 2)) * (
                                2 * (L - h + 1) * (N + 1) - (L + 2) * br)
                        c[i - 1] += v * ff
    return b, c


def relocate(ks, s):                                            # k^[s] of (5.18)
    return ks[1:s] + (ks[0],) + ks[s:]


def boxes(T, n):
    return api.compositions(T, n)


def main():
    t0 = time.time()
    bad = 0

    def check(name, count, wrong):
        nonlocal bad
        bad += wrong
        print(f"{name}: {count} comparisons, {'all equal' if not wrong else f'{wrong} DIFFER'}  [{time.time()-t0:.0f}s]", flush=True)

    labels = [(a, b) for a in range(4) for b in range(4) if 1 <= a + b <= 4]

    n = w = 0
    for m in (1, 2, 3):
        for t in labels:
            for r in labels:
                if beta(t) + beta(r) > 3 + m:
                    continue
                for ks in api.support('f', m, t, r):
                    n += 1
                    w += f(m, t, r, ks) != api.f(m, t, r, ks)
    check("f: path sum (2.10) = api.f, m = 1..3", n, w)

    n = w = 0
    for m in (0, 1, 2):
        for t in labels:
            for r in labels:
                if beta(t) + beta(r) > 5 + m:
                    continue
                for ks in api.support('i', m, t, r):
                    n += 1
                    w += i_ref(m, t, r, ks) != api.i(m, t, r, ks)
    check("i: (4.2) = api.i, m = 0..2", n, w)

    n = w = 0
    for m in (0, 1, 2):
        for t in labels + [(5, 0), (0, 5), (4, 1), (1, 4)]:
            for r in labels:
                if beta(t) + beta(r) > 6 + m:
                    continue
                for ks in api.support('j', m, t, r):
                    n += 1
                    w += j_ref(m, t, r, ks) != api.j(m, t, r, ks)
    check("j: (4.4)-(4.5), physical f only = api.j, m = 0..2", n, w)

    n = w = 0
    for m, tots in ((2, [(2, 2), (2, 3), (3, 3), (3, 4)]), (3, [(3, 3), (3, 4), (4, 4)]), (4, [(4, 4), (4, 5)])):
        for T in tots:
            for t in boxes(T, 2):
                t, r = t
                if beta(t) < m or beta(r) < m:
                    continue
                for ks in api.support('kpq', m, t, r):
                    n += 1
                    w += b20_ref(m, t, r, ks) != -3 * api.kpq(m, t, r, ks)['B']['Q'][0]
    check("b_{2,0}: short formula (5.5) = -3 x api.kpq Q_0, m = 2..4", n, w)

    n = w = 0
    for m, tots in ((1, [(1, 1), (2, 2), (2, 3)]), (2, [(2, 2), (2, 3), (3, 3), (3, 4)]), (3, [(3, 3), (3, 4), (4, 4)]), (4, [(4, 4)])):
        for T in tots:
            for t, r in boxes(T, 2):
                if beta(t) < m or beta(r) < m:
                    continue
                for ks in api.support('kpq', m, t, r):
                    got = api.kpq(m, t, r, ks)
                    n += 1 + m
                    w += chain_ref(m, t, r, ks)[0] != got['B']['K']
                    w += sum(chain_ref(m, t, r, relocate(ks, s))[1][s - 1] != got['C']['K'][s] for s in range(1, m + 1))
    check("single chain: b (5.4) and marked c_s (5.10)-(5.11) = api.kpq K, m = 1..4", n, w)

    Z = (0, 0)
    vals = [
        ("f^(1)_((1,0),(0,1))(0,0) = -1/2", api.f(1, E1, E2, (Z, Z)), Fr(-1, 2)),
        ("f^(1)_((2,1),(1,0))((2,0),0) = 1/4", api.f(1, (2, 1), E1, ((2, 0), Z)), Fr(1, 4)),
        ("i^(1)_((2,0),(0,2))(0,0) = 4/3", api.i(1, (2, 0), (0, 2), (Z, Z)), Fr(4, 3)),
        ("i^(1)_((1,1),(1,1))(0,0) = -2/3", api.i(1, ONE, ONE, (Z, Z)), Fr(-2, 3)),
        ("i^(1)_((1,0),(1,2))(0,0) = 0", api.i(1, E1, (1, 2), (Z, Z)), Fr(0)),
        ("j^(1)_((3,0),(0,2))((1,0),0) = -1/3", api.j(1, (3, 0), (0, 2), (E1, Z)), Fr(-1, 3)),
        ("j^(1)_((3,0),(0,2))(0,(1,0)) = 0", api.j(1, (3, 0), (0, 2), (Z, E1)), Fr(0)),
    ]
    for m in range(1, 5):
        vals.append((f"f^({m}) axis value = -1/{factorial(m+1)}", api.f(m, (m, 0), (0, m), (Z,) * (m + 1)), Fr(-1, factorial(m + 1))))
    for m in range(1, 7):
        vals.append((f"j^({m}) minimal = -2/{m+2}!", api.j(m, (m + 2, 0), (0, m + 1), (E1,) + (Z,) * m), Fr(-2, factorial(m + 2))))
        vals.append((f"b^({m}) minimal = -1/(6 {m-1}!)", api.kpq(m, (m, 0), (0, m), (Z,) * m)['B']['K'], Fr(-1, 6 * factorial(m - 1))))
    for t, r in (((2, 1), (1, 2)), ((3, 0), (1, 2)), ((1, 1), (1, 1))):
        ks = (sub(add(t, r), ONE),)
        c = api.kpq(1, t, r, ks)
        det = t[0] * r[1] - t[1] * r[0]
        vals.append((f"b^(1)_{t},{r} = -det/6", c['B']['K'], Fr(-det, 6)))
        vals.append((f"c_1^(1)_{t},{r} = b^(1)/2", c['C']['K'][1], Fr(-det, 12)))
    c = api.kpq(2, ONE, ONE, (Z, Z))                              # (6.3), (6.4)
    vals += [
        ("(6.3) chain 1/12", c['B']['K'], Fr(1, 12)),
        ("(6.3) delta delta 1/2", -3 * c['B']['P'][1], Fr(1, 2)),
        ("(6.3) K K 1/12", -3 * c['B']['Q'][0], Fr(1, 12)),
        ("(6.4) chain 1/36, 1/18", (c['C']['K'][1], c['C']['K'][2]), (Fr(1, 36), Fr(1, 18))),
        ("(6.4) delta delta 3/4, -1/4", (-3 * c['C']['P'][1][1], -3 * c['C']['P'][1][2]), (Fr(3, 4), Fr(-1, 4))),
        ("c_{2,0;1} = c_{2,0;2} = 1/24", (-3 * c['C']['Q'][0][1], -3 * c['C']['Q'][0][2]), (Fr(1, 24), Fr(1, 24))),
    ]
    t, r, k, l = (3, 1), (2, 3), (1, 0), (2, 2)
    c = api.kpq(2, t, r, (k, l))
    vals += [
        ("b_{1,1}(k,l) = 9/20", -3 * c['B']['P'][1], Fr(9, 20)),
        ("b_{1,1}(l,k) = -3/20", -3 * api.kpq(2, t, r, (l, k))['B']['P'][1], Fr(-3, 20)),
        ("c products (77/100, 17/100, -61/700)",
         (-3 * c['C']['P'][1][1], -3 * c['C']['P'][1][2], -3 * (c['C']['Q'][0][1] + c['C']['Q'][0][2])),
         (Fr(77, 100), Fr(17, 100), Fr(-61, 700))),
    ]
    wrong = [(name, got) for name, got, want in vals if got != want]
    for name, got in wrong:
        print(f"   DIFFERS: {name}: package gives {got}")
    check("Section 6 values", len(vals), len(wrong))
    print("PASS" if not bad else f"FAIL ({bad})")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
