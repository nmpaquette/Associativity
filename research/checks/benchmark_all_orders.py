"""Benchmark the all-order scalar formulas for b_lambda, c_lambda against the direct recursion.

Source of the formulas: research/analytic work/bc_all_orders_scalar_solution_source.zip, entry point
research/bc_scalar_coefficients.py: coefficients(m, t, r, ks).  Unzip it somewhere and pass the
directory in the environment variable ALLORDERS (the extracted copy is not kept in the project).

Their claim, eqs. (bta-main) and (bc-main-c) of the note, units u^m:

  double pole  sum_{ordered k, D}  [ nu b_K K^D_ab + lam^2 sum_p p_p P_p^D + lam^2 sum_p q_p Q_p^D ]
               : Jt_{d1}[k1] ... Jt_{dm}[km] :
  simple pole  sum_{ordered k, D}  sum_i [ nu gamma_i K^{D[i]} + lam^2 p_{p;i} P_p^{D[i]} + lam^2 q_{p;i} Q_p^{D[i]} ]
               : dJt_{d1}[k1] Jt_{d2}[k2] ... :,       D[i] = (d2..di, d1, d_{i+1}..dm)

with nu = C_A - T(R), lam^2 = lambda_{g,R}^2 and
  P_p = K^{d1 e} K_ea^{d2..dp}  K^{d_{p+1} f} K_fb^{d_{p+2}..dm}
  Q_p = K_ab^{d1..dp}  K^{d_{p+1} e} K^{dm f} K_ef^{d_{p+2}..d_{m-1}}.

Both sides are collected into operators (monomials of commuting Jt's) and compared coefficient by
coefficient against Determiner.poles (the recursion behind api.poles) for the chosen theory.

    ALLORDERS=/path/to/extracted PYTHONPATH=. python3 research/checks/benchmark_all_orders.py [case ...]
    case = family:N:nf:m:t1,t2:r1,r2[:pairs]     e.g.  sl:3:0:2:2,1:1,2    sp:2:12:2:1,1:1,1:6
    (pairs = number of sampled colour pairs (a, b); default all)
"""
import os
import random
import sys
import time
from fractions import Fraction
from itertools import product

sys.path.insert(0, os.environ['ALLORDERS'])
from research.bc_scalar_coefficients import coefficients          # noqa: E402

from assoc.theory import Theory                                    # noqa: E402


def compositions(total, m):
    """ordered m-tuples of non-negative pairs summing to total"""
    if m == 1:
        yield (total,)
        return
    for x in range(total[0] + 1):
        for y in range(total[1] + 1):
            for rest in compositions((total[0] - x, total[1] - y), m - 1):
                yield ((x, y),) + rest


class Tensors:
    """K, P_p, Q_p of loop order m as sparse maps (a, b) -> {D: value}."""

    def __init__(self, g, m):
        self.g, self.m = g, m
        d = range(g.dim)
        self.K = {ab: dict(lst) for ab, lst in g.chain(m).items()}
        self.P = {}
        for p in range(1, m):
            left, right = g.jtensor(p), g.jtensor(m - p)
            self.P[p] = {(a, b): {dl + dr: vl * vr for dl, vl in left.get(a, ()) for dr, vr in right.get(b, ())}
                         for a in d for b in d}
        self.Q = {}
        for p in range(m - 1):
            n = m - p                                   # outputs in the output-only factor
            closed = {}                                 # K^{d e} K^{d' f} K_ef^{mid},  D = (d, mid, d')
            for (e, f), lst in g.chain(n - 2).items():
                for mid, v in lst:
                    for d1 in d:
                        if g.Kup[d1][e] == 0:
                            continue
                        for d2 in d:
                            if g.Kup[d2][f] == 0:
                                continue
                            key = (d1,) + mid + (d2,)
                            closed[key] = closed.get(key, 0) + g.Kup[d1][e] * g.Kup[d2][f] * v
            closed = {k: v for k, v in closed.items() if v}
            self.Q[p] = {ab: {dl + dr: vl * vr for dl, vl in lst for dr, vr in closed.items()}
                         for ab, lst in g.chain(p).items()}


def formula_poles(T, tens, m, t, r, a, b, lower_first=0, cache={}):
    """{1: simple, 2: double} as {sorted monomial: value} from the scalar formulas."""
    nu, lam = Fraction(T.nu), Fraction(T.lam_sq)
    total = (t[0] + r[0] - m, t[1] + r[1] - m)
    B, C = {}, {}
    if min(total) < 0 or min(sum(t), sum(r)) < m:
        return {1: C, 2: B}
    for ks in compositions(total, m):
        key = (m, t, r, ks, lower_first)
        if key not in cache:
            cache[key] = coefficients(m, t, r, ks, lower_first=lower_first)
        s = cache[key]
        # double pole
        terms = [(nu * s['B']['K'], tens.K.get((a, b), {}))]
        terms += [(lam * s['B']['P'][p], tens.P[p].get((a, b), {})) for p in range(1, m)]
        terms += [(lam * s['B']['Q'][p], tens.Q[p].get((a, b), {})) for p in range(m - 1)]
        for coef, ten in terms:
            if coef == 0:
                continue
            for D, v in ten.items():
                mono = tuple(sorted(((('Jt', D[i], ks[i]), 0) for i in range(m))))
                B[mono] = B.get(mono, 0) + coef * v
        # simple pole: derivative on the first output; tensor index list D[i]
        for i in range(1, m + 1):
            terms = [(nu * s['C']['K'][i], tens.K.get((a, b), {}))]
            terms += [(lam * s['C']['P'][p][i], tens.P[p].get((a, b), {})) for p in range(1, m)]
            terms += [(lam * s['C']['Q'][p][i], tens.Q[p].get((a, b), {})) for p in range(m - 1)]
            for coef, ten in terms:
                if coef == 0:
                    continue
                for Di, v in ten.items():
                    # Di = (d2..di, d1, d_{i+1}..dm)  ->  D = (d1, d2, ..., dm)
                    D = (Di[i - 1],) + Di[:i - 1] + Di[i:]
                    mono = tuple(sorted(((('Jt', D[j], ks[j]), 1 if j == 0 else 0) for j in range(m))))
                    C[mono] = C.get(mono, 0) + coef * v
    return {1: {k: v for k, v in C.items() if v}, 2: {k: v for k, v in B.items() if v}}


def recursion_poles(T, m, t, r, a, b):
    res = T._rec.poles(m, t, r, a, b)
    return {pole: {tuple(sorted(mono)): v for (mono, _), v in el.items()} for pole, el in res.items()}


def run(case):
    parts = case.split(':')
    fam, N, nf, m = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    t = tuple(int(x) for x in parts[4].split(','))
    r = tuple(int(x) for x in parts[5].split(','))
    T = Theory(N, nf=nf, family=fam, route='recursion')
    d = T.g.dim
    pairs = [(a, b) for a in range(d) for b in range(d)]
    if len(parts) > 6 and int(parts[6]) < len(pairs):
        pairs = random.Random(7).sample(pairs, int(parts[6]))
    tens = Tensors(T.g, m)
    t0 = time.time()
    stats = {1: [0, 0, 0], 2: [0, 0, 0]}                # compared, non-zero on either side, differing
    soft = 0
    first = None
    for a, b in pairs:
        ours = recursion_poles(T, m, t, r, a, b)
        theirs = formula_poles(T, tens, m, t, r, a, b)
        other = formula_poles(T, tens, m, t, r, a, b, lower_first=1)
        soft += other != theirs
        for pole in (1, 2):
            keys = set(ours[pole]) | set(theirs[pole])
            stats[pole][0] += len(keys)
            stats[pole][1] += sum(1 for k in keys if ours[pole].get(k, 0) or theirs[pole].get(k, 0))
            bad = [k for k in keys if ours[pole].get(k, 0) != theirs[pole].get(k, 0)]
            stats[pole][2] += len(bad)
            if bad and first is None:
                k = sorted(bad)[0]
                first = (a, b, pole, k, ours[pole].get(k, 0), theirs[pole].get(k, 0))
    ok = stats[1][2] == 0 and stats[2][2] == 0 and soft == 0
    print(f"{'ok  ' if ok else 'FAIL'} {case:32s} {T!r}: simple {stats[1][1]} coeffs, {stats[1][2]} differ; "
          f"double {stats[2][1]} coeffs, {stats[2][2]} differ; soft-choice mismatches {soft}; "
          f"{len(pairs)} colour pairs; {time.time() - t0:.0f}s", flush=True)
    if first:
        print("     first difference (a, b, pole, monomial, recursion, formula):", first, flush=True)
    return ok


if __name__ == '__main__':
    cases = sys.argv[1:] or ['sl:2:0:2:1,1:1,1', 'sl:2:0:2:2,0:0,2', 'sl:2:3:2:2,1:1,2', 'sl:3:0:2:1,1:1,1']
    results = [run(c) for c in cases]
    print(f"{sum(results)} of {len(results)} cases agree")
    sys.exit(0 if all(results) else 1)
