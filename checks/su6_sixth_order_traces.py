"""Do the sixth-order traces cancel? A check of arXiv:2412.17168v3.

    PYTHONPATH=. python3 checks/su6_sixth_order_traces.py        (from the repository root; under a second)

Only Python 3.10+ and the assoc package are required.  The theory is SU(6) with 8 flavours
F + F* and one flavour wedge^2 F + wedge^2 F*, which is not one of the theories set up in
assoc.theory.Theory; the script builds the representations and traces it needs itself.
Written by ChatGPT 6.3 Astra (OpenAI), independently of the rest of the package.

We evaluate the double contractions in (B.61) and the normal-ordering term
(B.62) with the actual trace in ad - 8(F + F*) - (wedge^2 F + wedge^2 F*).
Here lambda = 0. We use the raw contractions BEFORE pulling out lambda-hat^2
in the auxiliary theory of the paper. In particular the sign is (-1)^u.
All numbers printed are in units of (16 pi^2)^(-4).

The source uses only f. Independently we evaluate the proposed poles on
the same colours, summing over the distinct orderings of (d_i,k_i).
These are projections of the associativity equations. The general Jacobi
engine is not needed. All d_i denote UPPER output colours.
"""

from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import permutations, product
from math import factorial

from assoc import api

N = 6
I = range(1, N + 1)
ORDERS = list(permutations(range(4)))


# A sparse matrix is a tuple of (row, column, entry) triples.
def E(i, j):
    return ((i, j, 1),)


def compact(entries):
    return tuple(sorted((i, j, v) for (i, j), v in entries.items() if v))


def mul(a, b):
    out = defaultdict(int)
    for i, j, x in a:
        for h, k, y in b:
            if h == j:
                out[i, k] += x * y
    return compact(out)


def nest(a, ds):
    for d in ds:
        a = mul(a, d) + tuple((i, j, -v) for i, j, v in mul(d, a))
    return a


def tr(a):
    return sum(v for i, j, v in a if i == j)


@cache
def action(a, rep):
    if rep == 'F':
        return a
    out = defaultdict(int)
    for i, j, x in a:
        for k in I:
            if rep == 'ad':
                # The extra singlet in End(F) is annihilated.
                out[(i, k), (j, k)] += x
                out[(k, j), (k, i)] -= x
            elif rep == 'wedge':
                # Replace e_j by e_i in e_j wedge e_k, keeping the basis ordered.
                if k != j and k != i:
                    row = (min(i, k), max(i, k))
                    col = (min(j, k), max(j, k))
                    out[row, col] += x if (i < k) == (j < k) else -x
            else:
                raise ValueError(rep)
    return compact(out)


@cache
def trace(word, rep):
    a = action(word[0], rep)
    for x in word[1:]:
        a = mul(a, action(x, rep))
        if not a:
            return 0
    return tr(a)


@cache
def difference(word):
    # The dual acts by minus the transpose.
    def pair(rep):
        return trace(word, rep) + (-1)**len(word) * trace(word[::-1], rep)
    return trace(word, 'ad') - 8 * pair('F') - pair('wedge')


def sym6(word):
    return Q(sum(difference(p) for p in permutations(word)), factorial(6))


# 6 E_jj - 1, j=1,...,6. We divide the corresponding equations by 6.
DIAG = [tuple((i, i, 6 * (i == j) - 1) for i in I) for j in I]


@cache
def colour_factors(a, b, ds, n, d, u):
    a = nest(a, ds[:u])
    b = nest(b, ds[u+d-1:n-1][::-1])
    if not a or not b:
        return (0,) * 7
    inner = ds[n-1:][::-1]
    rest = (b,) + ds[u:u+d-1][::-1]
    ward = [Q(difference((a, c) + inner + rest)
              + difference((a,) + inner + (c,) + rest), 6) for c in DIAG]
    return (*ward, difference((a,) + inner + rest))


@cache
def modes(t, r, ks, n, d, u):
    q = 4 - n
    inner = ks[n-1:]
    total = tuple(q + sum(k[j] for k in inner) for j in (0, 1))
    unweighted = weighted = Q(0)
    for x in product(*(range(i + 1) for i in total)):
        y = (total[0] - x[0], total[1] - x[1])
        outer = ks[:u] + (x,) + ks[u:u+d-1] + (y,) + ks[u+d-1:n-1]
        v = (-1)**u * api.f(n, t, r, outer) * api.f(q, y, x, inner)
        unweighted += v
        weighted += (sum(y) - sum(x)) * v
    return unweighted, weighted


def check_primitive(cycle):
    # All six colours equal X. Only u=0 and d=n survive in (B.62).
    # With X^6 = 1 and all shorter power traces zero, this tests the
    # coefficient of tr_F X^6 separately from products of lower traces.
    X = sum(cycle, ())
    if any(trace((X,) * j, 'F') for j in range(1, 6)):
        raise AssertionError("A shorter fundamental trace survived")
    sixth = difference((X,) * 6)
    if sixth != 288:
        raise AssertionError(sixth)
    ks = ((0, 0),) * 3 + ((0, 1),)
    # The three (X,0) outputs coincide. Count each ordering only once.
    pieces = [
        sixth * sum(modes((4, 0), (0, 5), k, n, n, 0)[1]
                    for k in set(permutations(ks)))
        for n in range(1, 5)
    ]
    print("All colours equal X. Sixth trace difference =", sixth)
    print("  contact contributions at n = 1,2,3,4:", *pieces)
    if not all(pieces) or sum(pieces) != 0:
        raise AssertionError(pieces)
    print("  PASS: the four nonzero contributions sum to zero.")


def sources(a, b, ds, t, r, ks):
    rows = [[Q(0)] * 7 for _ in range(4)]
    for order in ORDERS:
        colours = tuple(ds[j] for j in order)
        labels = tuple(ks[j] for j in order)
        for n in range(1, 5):
            for d in range(1, n+1):
                for u in range(n-d+1):
                    w, v = modes(t, r, labels, n, d, u)
                    if w or v:
                        factors = colour_factors(a, b, colours, n, d, u)
                        for i, h in enumerate(factors):
                            rows[n-1][i] += (w if i < 6 else v) * h
    return tuple(map(sum, zip(*rows))), rows


def prediction(a, b, ds, t, r, ks):
    # Eq. (3.16). Only the single chain is predicted to survive.
    B, C = Q(0), [Q(0)] * 4
    for order in ORDERS:
        K = -tr(mul(nest(a, tuple(ds[j] for j in order)), b))
        if not K:
            continue
        labels = tuple(ks[j] for j in order)
        B += -12 * K * api.kpq(4, t, r, labels)['B']['K']
        for i, j in enumerate(order):
            # Eq. (3.17). api.kpq expects the differentiated mode first.
            marked = (labels[i],) + labels[:i] + labels[i+1:]
            C[j] += -12 * K * api.kpq(4, t, r, marked)['C']['K'][i+1]
    return B, C


def verify(word, t, r, ks):
    a, *ds, b = word
    measured, rows = sources(a, b, ds, t, r, ks)
    B, C = prediction(a, b, ds, t, r, ks)
    # The zero mode acts on E_ij by the difference of the two diagonal entries.
    expected = [Q(0)] * 6
    for generator, value in zip((a, *ds), (B, *C)):
        (i, j, _), = generator
        expected[i-1] += value
        expected[j-1] -= value
    contact = sum(t) * B - sum((sum(k) + 2) * c for k, c in zip(ks, C))
    if measured != (*expected, contact):
        raise AssertionError((word, t, r, ks, measured, (*expected, contact)))
    return measured, rows


def main():
    cycle = tuple(E(i, i % 6 + 1) for i in I)
    triangles = (E(1, 2), E(2, 3), E(3, 1), E(4, 5), E(5, 6), E(6, 4))
    h = DIAG[0]
    if difference((h, h)) != -12 * tr(mul(h, h)) or difference((h,) * 4):
        raise AssertionError("Check trace normalization and matter content")
    check_primitive(cycle)
    z, x, y = (0, 0), (1, 0), (0, 1)
    cases = [((4, 0), (0, 5), (z, z, z, y)),
             ((4, 0), (0, 4), (z, z, z, z)),
             ((3, 2), (2, 3), (z, x, z, y))]
    for word, target in [(cycle, Q(2, 5)), (triangles, Q(-1))]:
        sym = sym6(word)
        if sym != target:
            raise AssertionError((sym, target))
        print("One six-cycle" if word == cycle else "Two disjoint triangles")
        print("  sixth symmetrized trace difference =", sym)
        for t, r, ks in cases:
            measured, rows = verify(word, t, r, ks)
            print("  PASS", t, r, ks)
            if (t, r, ks) == cases[0]:
                print("    six zero-mode equations:", *measured[:6])
                print("    contact contributions at n = 1,2,3,4:", *(s[6] for s in rows))
                print("    contact sum:", measured[6])
                if word == cycle:
                    print("    b and four c's from successive partial sums:",
                          *(sum(measured[:i]) for i in range(1, 6)))
                if not any(s[6] for s in rows):
                    raise AssertionError("Vacuous contact check")


if __name__ == '__main__':
    main()
