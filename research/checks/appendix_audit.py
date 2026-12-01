"""Line-by-line numerical comparison with Appendices B and C of the paper.

Run from the project root:   PYTHONPATH=. python3 research/checks/appendix_audit.py
Units: u = 1/(16 pi^2);  1/(96 pi^2) = u/6, 1/(48 pi^2) = u/3;
lambda-hat^2 = lambda^2/(12 (2 pi i)^2) = -lambda^2/(48 pi^2) = -(lambda^2/3) u  (negative).
"""
from fractions import Fraction as Fr
from itertools import permutations, product
from math import comb, factorial as fa

from assoc.algebra import sl, su2_eps
from assoc.coeffs import alpha, beta, b_scalar, bj_scalar, i_scalar, psum
from assoc.fcoeff import add, compositions, f, f1, nonneg, sub

P2 = [(a, b) for a in range(3) for b in range(3)]
P3 = [(a, b) for a in range(4) for b in range(4)]


def S(fn, tot):
    return sum(fn(l1, l2) for l1, l2 in compositions(tot, 2))


def report(tag, bad, tot, note=""):
    print(f"{tag:34s} {'OK ' if bad == 0 else 'FAILS'} ({tot - bad}/{tot} instances){('  ' + note) if note else ''}")


# ---------------------------------------------------------------- su(2), epsilon basis
g = su2_eps(); R = range(3); kap = -2
def eps(a, b, c): return (a - b) * (b - c) * (c - a) // 2 if len({a, b, c}) == 3 else 0
def K(ds, a, b): return dict(g.chain(len(ds)).get((a, b), ())).get(tuple(ds), 0)
assert all(g.f[a][b][c] == eps(a, b, c) for a in R for b in R for c in R)
assert all(g.Kup[a][b] == (kap if a == b else 0) and g.Kdn[a][b] == (Fr(1, kap) if a == b else 0) for a in R for b in R)
print("su(2) basis of appendix B: f_abc = eps_abc, K^{ab} = -2 delta^{ab}, K_{ab} = -(1/2) delta_{ab}, lambda^2 = 8")

# (B.30) both adjoint conventions (even number of generators)
T = [[[-eps(a, b, c) for c in R] for b in R] for a in R]
mm = lambda A, B: [[sum(A[i][k] * B[k][j] for k in R) for j in R] for i in R]
bad = tot = 0
for a, b, c, d in product(R, repeat=4):
    acd = [[x + y for x, y in zip(r1, r2)] for r1, r2 in zip(mm(T[c], T[d]), mm(T[d], T[c]))]
    M = mm(mm(T[a], T[b]), acd)
    tot += 1; bad += sum(M[i][i] for i in R) != (a == d) * (b == c) + (a == c) * (b == d) + 2 * (a == b) * (c == d)
report("(B.30)", bad, tot)

# (B.50)
bad = tot = 0
for m in (1, 2, 3):
    for cs_ in product(R, repeat=m):
        for a, b, c in product(R, repeat=3):
            lhs = sum(K(cs_, a, e) * g.f[b][c][e] for e in R)
            tot += 1; bad += lhs != Fr(1, kap) * K(cs_ + (c,), a, b)
            tot += 1; bad += K(cs_ + (c,), a, b) != -(-1) ** m * K((c,) + cs_[::-1], b, a)
report("(B.50) both identities", bad, tot)

# (B.51), (B.53): all upper indices equal to c, a,b != c
bad = tot = 0
for c in R:
    for a, b in product([x for x in R if x != c], repeat=2):
        for m in range(1, 6):
            want = kap * (-kap**2) ** ((m - 2) // 2) * (a == b) if m % 2 == 0 else -(-kap**2) ** ((m - 1) // 2) * eps(a, b, c)
            tot += 1; bad += K((c,) * m, a, b) != want
            if m >= 2:
                tot += 1; bad += K((c,) * (m - 1), a, b) != -Fr(1, kap**2) * K((c,) * (m + 1), a, b)
report("(B.51), (B.53)", bad, tot)

# (B.52), (B.54)
bad = tot = 0
for c in R:
    for a, b in product([x for x in R if x != c], repeat=2):
        abar = [x for x in R if x not in (a, c)][0]
        for m in range(1, 5):
            for n in range(0, m + 1):
                lhs = sum(K((c,) * n + (d, d) + (c,) * (m - n), a, b) for d in (a, abar))
                tot += 2; bad += lhs != -kap**2 * K((c,) * m, a, b); bad += lhs != K((c,) * (m + 2), a, b)
        for m in range(2, 5):
            for n in range(1, m + 1):
                for k in range(0, n):
                    lhs = sum(K((c,) * k + (e1, e2) + (c,) * (n - 1 - k), a, b) * K((c,) * (m - n + 2), e1, e2)
                              for e1 in R for e2 in R)
                    tot += 2; bad += lhs != -kap**3 * K((c,) * (m - 1), a, b); bad += lhs != kap * K((c,) * (m + 1), a, b)
report("(B.52), (B.54)", bad, tot)

# ---------------------------------------------------------------- general algebras
for N in (2, 3):
    gg = sl(N); RR = range(gg.dim)
    KK = lambda ds, a, b: dict(gg.chain(len(ds)).get((a, b), ())).get(tuple(ds), 0)
    bad = tot = 0
    for m in ((0, 1, 2) if N == 2 else (0, 1)):
        for ds in product(RR, repeat=m + 1):
            for a, b, c in product(RR, repeat=3):
                lhs = sum(KK(ds, e, a) * gg.f[c][b][e] for e in RR)
                rhs = sum(KK(ds, b, e) * gg.f[a][c][e] for e in RR)
                for p in range(m + 1):
                    rhs += sum(KK(ds[:p] + (e,) + ds[p + 1:], b, a) * gg.f[c][e][ds[p]] for e in RR)
                tot += 1; bad += lhs != rhs
    report(f"(B.4) for {gg.name}", bad, tot)
    # (B.1) = (B.2) with l of (B.3): l^{e1 d2..}_b f^{d1}_{c e1} = - f K^{d1..}_{cb}, i.e. needs
    # K^{d1 d2..}_{cb} = f^{d1}_{c e} K^{e e'} K^{d2..}_{e' b}  (the minus of (3.14) sits in K^{d2..})
    bad = tot = 0
    for n in (1, 2):
        for ds in product(RR, repeat=n + 1):
            for c, b in product(RR, repeat=2):
                rhs = sum(gg.f[c][e][ds[0]] * gg.Kup[e][e2] * KK(ds[1:], e2, b) for e in RR for e2 in RR)
                tot += 1; bad += KK(ds, c, b) != rhs
    report(f"(B.1)=(B.2) given (B.3), {gg.name}", bad, tot, "tensor K^{d1 e1}K^{d2..}_{e1 b} must carry the minus of (3.14)")

# ---------------------------------------------------------------- one loop
bad = tot = 0
for t, r in product(P3, repeat=2):
    k = sub(add(t, r), (1, 1))
    if nonneg(k):
        X = t[1] * r[0] - t[0] * r[1]
        tot += 2
        bad += S(lambda l1, l2: f1(t, r, l1, l2), k) != Fr(X, 2)             # identity below (B.31)
        bad += b_scalar(1, t, r, (k,)) != Fr(1, 3) * i_scalar(0, t, r, (k,)) + S(lambda l1, l2: f1(t, r, l1, l2), k)  # (B.36)
        bad += b_scalar(1, t, r, (k,)) != -Fr(1, 6) * (t[0] * r[1] - t[1] * r[0])
report("(B.31) identity, (B.35), (B.36)", bad, tot, "(B.35) is relative to f_ab^d; the general b is relative to K^d_ab = -f_ab^d")

# ---------------------------------------------------------------- two loops: b
def b47(t, r, k1, k2, js=1):
    v = Fr(1, 6) * (i_scalar(1, t, r, (k2, k1)) + i_scalar(1, t, r, (k1, k2)))
    v += js * Fr(1, 6) * (bj_scalar(1, t, r, (k2, k1)) - bj_scalar(1, r, t, (k2, k1)) - bj_scalar(1, t, r, (k1, k2)) + bj_scalar(1, r, t, (k1, k2)))
    v += Fr(1, 2) * S(lambda l1, l2: (f1(t, r, l1, l2) + f1(r, t, l1, l2)) * f1(l2, l1, k2, k1), sub(add(t, r), (1, 1)))
    v += S(lambda l1, l2: f(2, t, r, (l1, l2, k1)), k2) + S(lambda l1, l2: f(2, t, r, (k2, l1, l2)), k1)
    return v
bad = bad45 = bad45f = tot = 0
for t, r in product(P2, repeat=2):
    for k1, k2 in compositions(sub(add(t, r), (2, 2)), 2):
        tot += 1
        bad += b47(t, r, k1, k2) != b_scalar(2, t, r, (k1, k2), paper_j_sign=True, alternate_submax=False)
        rhs = Fr(1, 3) * (i_scalar(1, r, t, (k1, k2)) + i_scalar(1, t, r, (k2, k1)))
        for T, Rr in ((t, r), (r, t)):
            rhs += S(lambda l1, l2: f1(T, Rr, l1, l2) * f1(l2, l1, k2, k1), sub(add(t, r), (1, 1)))
            rhs += S(lambda l1, l2: f(2, T, Rr, (k2, l1, l2)), k1) + S(lambda l1, l2: f(2, T, Rr, (l1, l2, k1)), k2)
        bad45 += b47(t, r, k1, k2) + b47(r, t, k1, k2) != rhs
        bad45f += b47(t, r, k1, k2, -1) + b47(r, t, k1, k2, -1) != rhs
report("(B.47) = section-3.2 b at m=2", bad, tot)
report("(B.45) with b of (B.47)", bad45, tot)
report("(B.45) with j-terms of b flipped", bad45f, tot, "(B.45) has no j-terms: it cannot fix their sign")

# ---------------------------------------------------------------- three loops: B.6.4 as printed
bad = tot = nz = 0
for t, r in product(P2, repeat=2):
    for ks in compositions(sub(add(t, r), (3, 3)), 3):
        lhs = rhs = 0
        for s in set(permutations(range(3))):
            k = tuple(ks[i] for i in s)
            lhs += b_scalar(3, t, r, k, alternate_submax=False)      # B.6.4 is a check of the printed b
            rhs += Fr(1, 3) * i_scalar(2, t, r, k)
            rhs += S(lambda l1, l2: f(3, t, r, (l1, l2, k[1], k[2])) + f(3, t, r, (k[1], l1, l2, k[2])) + f(3, t, r, (k[1], k[2], l1, l2)), k[0])
            rhs += S(lambda l1, l2: f1(t, r, l1, l2) * f(2, l2, l1, k), sub(add(t, r), (1, 1)))
            rhs += S(lambda l1, l2: (f(2, t, r, (l1, l2, k[0])) + f(2, t, r, (k[0], l1, l2))) * f1(l2, l1, k[1], k[2]),
                     add(add(k[1], k[2]), (1, 1)))
        tot += 1; bad += lhs != rhs; nz += lhs != 0
report("B.6.4 (m=3 check of b) as printed", bad, tot, f"{nz} instances with non-zero left side; independent of the j-sign")

# ---------------------------------------------------------------- appendix C
def C12(t, r, k, l):
    if not nonneg(t, r, k, l) or add(k, l) != sub(add(t, r), (1, 1)):
        return Fr(0)
    poch = lambda x, a: Fr(fa(x), fa(x - a)) if 0 <= a <= x else None
    def M(a, b):
        p1, p2, p3 = poch(r[0], a), poch(r[1], b), poch(r[0] + r[1], a + b)
        x, n = 1 + t[0] + t[1] + r[0] + r[1] - a - b, 1 + t[1] + r[1] - b
        p4 = poch(x, n)
        if None in (p1, p2, p3, p4) or a + b < 1 or t[1] + r[1] - b < 0 or 1 + l[0] + l[1] - a - b < 0:
            return None
        return p1 * p2 * fa(a + b - 1) * fa(t[1] + r[1] - b) * fa(1 + k[0] + k[1]) * fa(1 + l[0] + l[1] - a - b) / (p3 * p4)
    tot = Fr(0)
    for a in range(1, min(r[0], l[0] + 1) + 1):
        for b in range(0, min(r[1], l[1]) + 1):
            v = M(a, b)
            if v is None: return None
            tot += comb(l[0], a - 1) * comb(l[1], b) * v
    for a in range(0, min(r[0], l[0]) + 1):
        for b in range(1, min(r[1], l[1] + 1) + 1):
            v = M(a, b)
            if v is None: return None
            tot -= comb(l[0], a) * comb(l[1], b - 1) * v
    return tot
for name, norm in (("as printed", lambda k, l: 1),
                   ("times 1/(k^1! k^2! l^1! l^2!)", lambda k, l: Fr(1, fa(k[0]) * fa(k[1]) * fa(l[0]) * fa(l[1])))):
    bad = tot = 0
    for t, r in product(P3, repeat=2):
        for k, l in compositions(sub(add(t, r), (1, 1)), 2):
            v = C12(t, r, k, l)
            if v is None: continue
            tot += 1; bad += v * norm(k, l) != f1(t, r, k, l)
    report("(C.12) vs (3.42), (C.7) " + name, bad, tot)

# ---------------------------------------------------------------- lambda versus lambda-hat
import assoc.csolve as cs
for N in (2, 3):
    gg = sl(N); true = gg.lam2
    out = []
    for label, val in (("lambda-hat^2 = -lambda^2/(48 pi^2)", true), ("sign flipped (+lambda^2/(48 pi^2))", -true),
                       ("un-hatted lambda^2 used in the OPEs", -3 * true)):     # code uses -lam2/3 as lambda-hat^2 in units of u
        gg.lam2 = val
        bad = 0
        for t, r in [((0, 1), (1, 0)), ((1, 1), (1, 2)), ((2, 1), (1, 2)), ((0, 2), (2, 1))]:
            sol, free, inc = cs.solve_c(gg, 1, t, r)
            bad += inc or any(v[None] != Fr(T[1] * Rr[0] - T[0] * Rr[1], 12) for (T, Rr, p, ks), v in sol.items())
        out.append(f"{label}: {'reproduces (B.31)' if not bad else 'inconsistent'}")
    gg.lam2 = true
    print(f"one loop, {gg.name}: " + "; ".join(out))

# ---------------------------------------------------------------- EJJ, eq. (3.5), tensor level, loop order m
from _ejj import ejj

for gg in (sl(2), sl(3)):
    for m in (1, 2):
        b1 = t1 = b2 = 0
        for t, r, s in [((1, 2), (1, 1), (1, 0)), ((2, 1), (1, 1), (1, 1)), ((2, 2), (1, 2), (2, 1)), ((2, 2), (2, 1), (1, 1))][: (4 if gg.dim == 3 else 3)]:
            x, y = ejj(gg, m, t, r, s); b1 += x; t1 += y
            b2 += ejj(gg, m, t, r, s, -1)[0]
        report(f"EJJ (3.5), m={m}, {gg.name}: j of (B.12)", b1, t1, f"with loop-level j -> -j: {b2} failures")
