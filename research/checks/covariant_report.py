"""Operator-level report on the SL(2)-covariant two-loop solution (from the cache written by
    COV_CACHE=<file> PYTHONPATH=. python3 research/checks/covariant_two_loop.py <alg> jfree ).
Tensor-basis redundancies drop out here because coefficients are collected on monomials.

    PYTHONPATH=. python3 research/checks/covariant_report.py <cache> [su2|sl3]
"""
import pickle, sys
from fractions import Fraction as Fr
from itertools import product
from assoc.algebra import su2_eps, sl
from assoc.paper import Paper

z = (0, 0)
sol, free = pickle.load(open(sys.argv[1], 'rb'))
g = sl(3) if (len(sys.argv) > 2 and sys.argv[2] == 'sl3') else su2_eps()
P = Paper(g, 2, mode={'j': 'covariant'} if 'jcov' in sys.argv else ({'j': 'free'} if 'icov' in sys.argv else {'i': 'freeall', 'j': 'free'}))
P0 = Paper(g, 2, mode={'i': 'paper', 'j': 'paper'})                                   # everything as printed (b, c unknown)


def subst(el):
    """element with unknowns -> {mono: {None: const, free_key: coef}}"""
    out = {}
    for (mono, u), v in el.items():
        row = out.setdefault(mono, {})
        form = {None: Fr(1)} if u is None else (sol[u] if u in sol else {u: Fr(1)})
        for fk, fv in form.items():
            row[fk] = row.get(fk, 0) + v * fv
    return {m: {k: x for k, x in row.items() if x != 0} for m, row in out.items() if any(x != 0 for x in row.values())}


def order(mono, base=0):
    return (sum(2 for l in mono if l[0][0] == 'Jt') - base) // 2


def table(Pp, g1, g2):
    return Pp.alg._table(g1, g2)


# 1. soft current: loop terms in J_c[0] J_d[K]
for K in ((2, 2), (2, 3), (3, 2)):
    n = fixed = 0
    for c, d in product(range(g.dim), repeat=2):
        for q, el in table(P, ('J', c, z), ('J', d, K)).items():
            for mono, row in subst({k: v for k, v in el.items() if all(l[0][0] == 'Jt' for l in k[0])}).items():
                n += 1
                fixed += (set(row) <= {None})
    print(f"J[0] J{K}: two-loop Jt-only terms surviving at operator level: {n}")

# 2. E J at one loop and i at one loop versus the printed formulas
def compare(kind, pairs):
    nd = ndep = 0
    ex = None
    for g1, g2 in pairs:
        new = {q: subst(el) for q, el in table(P, g1, g2).items()}
        old = {q: {m: {None: v} for (m, u), v in el.items() if u is None} for q, el in table(P0, g1, g2).items()}
        for q in set(new) | set(old):
            for mono in set(new.get(q, {})) | set(old.get(q, {})):
                if kind == 'i' and not (any(l[0][0] == 'F' for l in mono) and order(mono) == 1):
                    continue
                a, b = new.get(q, {}).get(mono, {}), old.get(q, {}).get(mono, {})
                if any(k is not None for k in a):
                    ndep += 1
                elif a.get(None, 0) != b.get(None, 0):
                    nd += 1
                    if ex is None:
                        ex = (g1, g2, [(l[0][0],) + l[0][1:] for l in mono], str(b.get(None, 0)), str(a.get(None, 0)))
    return nd, ndep, ex

labs4 = [(x, y) for x in range(4) for y in range(4) if 4 <= x + y]
EJ = [(('E', t), ('J', b, r)) for t in [(2, 2), (1, 3), (3, 1), (2, 3), (3, 2)] for r in [(0, 0), (0, 1), (1, 0)] for b in range(g.dim)
      if (t[0] + r[0], t[1] + r[1]) in ((2, 2), (2, 3), (3, 2))]
nd, ndep, ex = compare('j', EJ)
print(f"E J one loop, E label of degree >= 4: operator coefficients differing from printed j: {nd}; still depending on free parameters: {ndep}")
print("   example (E label, J colour/label, output, printed, covariant):", ex)
small = [(1, 1), (2, 0), (0, 2), (1, 0), (0, 1), (1, 2), (2, 1)]
JJ = [(('J', a, t), ('J', b, r)) for t in small for r in small for a in range(g.dim) for b in range(g.dim)
      if (t[0] + r[0], t[1] + r[1]) in ((2, 2), (2, 3), (3, 2))]
nd, ndep, ex = compare('i', JJ)
print(f"J J one-loop F term: operator coefficients differing from printed i: {nd}; depending on free parameters: {ndep}")
print("   example:", ex)

# 3. how much freedom is left in the two-loop Jt-only part of J J at total (2,2)
dirs = set()
vals = {}
for t in [(1, 1), (2, 0), (0, 2), (1, 2), (1, 0), (2, 1), (0, 1)]:
    r = (2 - t[0], 2 - t[1])
    for a, b in product(range(g.dim), repeat=2):
        for q, el in table(P, ('J', a, t), ('J', b, r)).items():
            for mono, row in subst({k: v for k, v in el.items() if all(l[0][0] == 'Jt' for l in k[0]) and len(k[0]) == 2}).items():
                dirs |= {k for k in row if k is not None}
                vals[(t, r, a, b, q, mono)] = row
print(f"J J two-loop Jt Jt terms at total (2,2): {len(vals)} non-zero operator coefficients, depending on {len(dirs)} free parameters")
pickle.dump(vals, open(sys.argv[1] + '.vals', 'wb'))

# 4. sl(3): decompose the two-loop simple-pole tensor on the five even tensors
if g.dim == 8:
    from assoc.csolve import solve_sparse
    ch = {ab: dict(lst) for ab, lst in g.chain(2).items()}
    lam2 = P.lam2
    print("C_(t,r) = 2h(c1 K^{de} + c2 K^{ed}) + lam2 (e1 I + e2 S + e3 G) on :dJt_d[0] Jt_e[0]:   (2h = 6, lam2 = -3)")
    for t in [(1, 1), (2, 0), (0, 2), (1, 2), (1, 0), (2, 1), (0, 1)]:
        r = (2 - t[0], 2 - t[1])
        rows = []
        for a, b, d, e in product(range(g.dim), repeat=4):
            mono = P.alg.sort([(('Jt', d, z), 1), (('Jt', e, z), 0)])
            # operator coefficient of this monomial; for d == e the two tensor slots coincide
            val = vals.get((t, r, a, b, 1, mono), {}).get(None, 0)
            row = {None: -val}
            for (dd, ee) in {(d, e)}:
                row['c1'] = 6 * ch.get((a, b), {}).get((dd, ee), 0)
                row['c2'] = 6 * ch.get((a, b), {}).get((ee, dd), 0)
                row['e1'] = lam2 * int(a == dd and b == ee)
                row['e2'] = lam2 * int(a == ee and b == dd)
                row['e3'] = lam2 * g.Kdn[a][b] * g.Kup[dd][ee]
            rows.append(row)
        s2, f2, bad2 = solve_sparse(rows)
        if bad2:
            print(f"   {t},{r}: not in the span of the five tensors")
        else:
            print(f"   {t},{r}: " + ", ".join(f"{n}={s2[n].get(None, 0) if n in s2 else 'free'}" for n in ('c1', 'c2', 'e1', 'e2', 'e3')))
