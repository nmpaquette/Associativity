"""Exploratory: is the two-loop c_p a linear combination of 'split' f^(2) terms?

Features: one output label k_w is split as l1 + l2 and f^(2) is evaluated on the three labels
(l1, l2, other) in each of the three arrangements, summed over splits with weight 1 or
(beta(l1)+1)/(beta(k_w)+2); also the same with (t, r) exchanged.  Exact linear fit over the
whole table (zeros included).

    PYTHONPATH=. python3 research/checks/fit_c_two_loop.py
"""
import json
from fractions import Fraction as Fr
from itertools import product
from assoc.csolve import solve_sparse
from assoc.fcoeff import compositions, f
from assoc.solve import pairs_with_total

tab = json.load(open('data/c_table.json'))
data = {}
for e in tab['entries']:
    if e['m'] == 2:
        data[(tuple(e['t']), tuple(e['r']), e['p'], tuple(map(tuple, e['k'])))] = Fr(e['c'])
totals = [tuple(T) for T in tab['meta']['label_totals']['2']]
beta = lambda k: k[0] + k[1]


def features(t, r, ks):
    out = {}
    for w in (0, 1):
        kw, other = ks[w], ks[1 - w]
        for l1, l2 in compositions(kw, 2):
            for arr, seq in (('ab.', (l1, l2, other)), ('a.b', (l1, other, l2)), ('.ab', (other, l1, l2))):
                for wt, wv in (('1', Fr(1)), ('l1', Fr(beta(l1) + 1, beta(kw) + 2))):
                    for ex, (A, B) in (('tr', (t, r)), ('rt', (r, t))):
                        v = wv * f(2, A, B, seq)
                        if v != 0:
                            key = (w, arr, wt, ex)
                            out[key] = out.get(key, 0) + v
    # sub-maximal: f^(1)_(A,B)(l1, l2) f^(1)_(x,y)(window), l1 + l2 = k1 + k2 + (1,1)
    from assoc.fcoeff import f1
    tot = (ks[0][0] + ks[1][0] + 1, ks[0][1] + ks[1][1] + 1)
    for l1, l2 in compositions(tot, 2):
        for ex, (A, B) in (('tr', (t, r)), ('rt', (r, t))):
            fa = f(1, A, B, (l1, l2))
            if fa == 0:
                continue
            for wn, win in (('12', (ks[0], ks[1])), ('21', (ks[1], ks[0]))):
                for on, (x, y) in (('l2l1', (l2, l1)), ('l1l2', (l1, l2))):
                    fb = f(1, x, y, win)
                    if fb == 0:
                        continue
                    for wt, wv in (('1', Fr(1)), ('l1', Fr(beta(l1) + 1, beta(l1) + beta(l2) + 2))):
                        key = ('sub', wn, on, wt, ex)
                        out[key] = out.get(key, 0) + wv * fa * fb
    return out


def rows_for(p, tots):
    rows = []
    for T in tots:
        for t, r in pairs_with_total(T):
            if t == (0, 0) or r == (0, 0):
                continue
            for ks in compositions((T[0] - 2, T[1] - 2), 2):
                row = dict(features(t, r, ks))
                row[None] = -data.get((t, r, p, ks), Fr(0))
                rows.append((t, r, ks, row))
    return rows


import os
extra = "data/c_table_two_loop_extra.json"
NEW = []
if os.path.exists(extra):
    ex = json.load(open(extra))
    NEW = [tuple(T) for T in ex['meta']['label_totals']['2']]
    for e in ex['entries']:
        data[(tuple(e['t']), tuple(e['r']), e['p'], tuple(map(tuple, e['k'])))] = Fr(e['c'])

for p in (1, 2):
    old = rows_for(p, totals)
    sol, free, bad = solve_sparse([row for *_, row in old])
    print(f"c_{p}: fit on the ten original totals: {len(old)} points, {'NO exact fit' if bad else 'exact'}; "
          f"{len(sol)} weights determined, {len(free)} redundant")
    if bad or not NEW:
        continue
    w = {k: v.get(None, 0) for k, v in sol.items() if v.get(None, 0) != 0}
    new = rows_for(p, NEW)
    nz = sum(1 for *_, row in new if row[None] != 0)
    miss = sum(1 for t, r, ks, row in new if sum(w.get(k, 0) * v for k, v in row.items() if k is not None) + row[None] != 0)
    print(f"     representative (redundant weights = 0) on NEW totals {NEW}: {len(new)} points ({nz} non-zero), wrong: {miss}")
    sol2, free2, bad2 = solve_sparse([row for *_, row in old + new])
    print(f"     joint fit including the new totals: {'NO exact fit' if bad2 else 'exact'}; {len(sol2)} determined, {len(free2)} redundant")
    if not bad2:
        w2 = {k: v.get(None, 0) for k, v in sol2.items() if v.get(None, 0) != 0}
        print("     representative of the joint fit:")
        for k, v in sorted(w2.items(), key=repr):
            print(f"        {v} * {k}")
