"""Order-by-order solution for the J J coefficients b and c from associativity and covariance.

This is the "solve for it" route, independent of the closed formulas of kpq.py and of the direct
recursion of determine.py; the three agree wherever they have been compared (docs/status.md).

``solve_order(g, N, totals, known)`` builds the algebra through order hbar^N with the closed
forms for f, a, i, j, g, h, k, l, the one-loop b, c, and ``known`` lower-order b, c; leaves
the order-N b and c unknown on all invariant tensors; imposes every J J J Jacobi identity
whose labels sum to one of ``totals`` and fibre-SL(2) covariance of J J; and solves exactly.

The unknowns live on a tensor basis that is redundant on operators (commuting Jt's), so
uniqueness is judged at operator level: ``operator_terms`` collects the order-N Jt-only part
of J_a[t] J_b[r] on monomials.
"""
import random
from fractions import Fraction
from itertools import product

from .linsolve import solve_sparse
from .paper import Paper, covariance_rows


def pairs_with_total(T):
    return [((x, y), (T[0] - x, T[1] - y)) for x in range(T[0] + 1) for y in range(T[1] + 1)]


def solve_order(g, N, totals, known=None, sample=None, seed=1, make=Paper, cov_totals=None,
                cov_top_only=False, **kw):
    """Returns (P, sol, free, inconsistent, nrows)."""
    P = make(g, N, known=known or {}, **kw)
    rnd = random.Random(seed)
    rows = []
    for T in totals:
        for t, r in pairs_with_total(T):          # here r = T - t is then split into r + s
            for r2, s in pairs_with_total(r):
                trip = list(product(P.gens('J', [t]), P.gens('J', [r2]), P.gens('J', [s])))
                if sample and len(trip) > sample:
                    trip = rnd.sample(trip, sample)
                rows += P.equations(trip)
    # covariance: all pairs (t, r) whose total has the same degree as one of the totals
    degs = sorted({T[0] + T[1] for T in (cov_totals or totals)})
    for d in degs:
        labs = [(x, y) for x in range(d + 1) for y in range(d + 1) if x + y <= d]
        for t, r in product(labs, labs):
            if sum(t) + sum(r) != d:
                continue
            prs = list(product(P.gens('J', [t]), P.gens('J', [r])))
            if sample and len(prs) > sample:
                prs = rnd.sample(prs, sample)
            for g1, g2 in prs:
                for (q, mono), row in covariance_rows(P, g1, g2):
                    # cov_top_only: keep only the covariance of the order-N Jt-only terms (the
                    # unknowns).  The lower orders already satisfy covariance (it was imposed when they were solved), so
                    # their tables are then not needed at the other label totals of this degree.
                    if cov_top_only and not (len(mono) == N and all(l[0][0] == 'Jt' for l in mono)):
                        continue
                    rows.append(row)
    sol, free, bad = solve_sparse(rows)
    return P, sol, free, bad, len(rows)


def operator_terms(P, sol, t, r, a, b, order=None):
    """{(pole, monomial): {None: const, free_key: coef}} for the order-N Jt-only terms of
    J_a[t] J_b[r] after substituting the solution."""
    order = P.N if order is None else order
    out = {}
    for q, el in P.alg._table(('J', a, t), ('J', b, r)).items():
        for (mono, u), v in el.items():
            if len(mono) != order or any(l[0][0] != 'Jt' for l in mono):
                continue
            row = out.setdefault((q, mono), {})
            form = {None: Fraction(1)} if u is None else (sol[u] if u in sol else {u: Fraction(1)})
            for fk, fv in form.items():
                row[fk] = row.get(fk, 0) + v * fv
    return {k: {x: y for x, y in row.items() if y != 0} for k, row in out.items()
            if any(y != 0 for y in row.values())}


def uniqueness(P, sol, T):
    """(number of non-zero operator coefficients, number depending on free parameters) over all
    splits and colours at label total T."""
    n = dep = 0
    for t, r in pairs_with_total(T):
        for a, b in product(range(P.g.dim), repeat=2):
            for row in operator_terms(P, sol, t, r, a, b).values():
                n += 1
                dep += any(k is not None for k in row)
    return n, dep


def known_from(sol, free, order):
    """The solved order-``order`` b, c as a ``known`` dict for the next order.  Free parameters
    are set to zero: legitimate only for totals where ``uniqueness`` reports no dependence
    (the free directions are then null on operators)."""
    out = {}
    for k, v in sol.items():
        if k[0] in ('b', 'c') and k[1] == order:
            c = v.get(None, 0)
            if c != 0:
                out[k] = c
    return out
