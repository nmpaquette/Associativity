"""A four-loop control for SU(4) with eight fundamentals and one antisymmetric flavour.

    PYTHONPATH=. python3 checks/su4_marked_c.py        (from the repository root; about a minute)

Written by ChatGPT 6.3 Astra (OpenAI).

The first control uses total (4,4). For (4,5) take J_E41[0,1], J_E13[2,2],
J_E32[2,2]. The first two give J_E43[2,3] at tree level and [E41,E32] = 0.
The four-loop OPE of the last two
currents has only zero modes in its four-Jt term. Thus c with the
derivative on Jt[0,1] enters just through J_E43[2,3] J_E32[2,2].

We use the engine's unknown slots to follow changes to the four-loop
poles. This is exact since two four-loop changes cannot enter the same
term through four loops. None is the unmodified Jacobi identity. 'K'
gives the change for --break K. Slots 1 to 4 give the changes when we
multiply just one of the four marked c's by 11/10.
"""
from collections import defaultdict
from fractions import Fraction
from unittest.mock import patch

from assoc import kpq
from assoc.theory import from_spec


def check(inputs, total):
    T = from_spec('sl:4:asym')
    P = T._det.P(5)
    provider = P.bc_provider
    original = kpq._coefficients
    slots = range(1, 5)
    if T.lam_sq != 0 or T.nu != -12:
        raise AssertionError(T)

    def controls(n, t, r, a, b):
        poles = provider(n, t, r, a, b)
        if n != 4:
            return poles
        # With lambda = 0 both poles consist of the single chain alone.
        for terms in poles.values():
            terms.update({(mono, 'K'): v / 10 for (mono, _), v in terms.items()})

        if (t[0] + r[0], t[1] + r[1]) != (4, 5):
            return poles
        for i in slots:
            def one_mark(m, x, y, ks, i=i):
                # ks[0] is the differentiated mode, i its place on the chain.
                c = original(m, x, y, ks)['C']['K']
                delta = {j: v / 10 if i == j and ks[0] == (0, 1) else Fraction(0)
                         for j, v in c.items()}
                return {'B': {'K': 0}, 'C': {'K': delta}}

            with patch.object(kpq, '_coefficients', one_mark):
                simple = provider(n, t, r, a, b)[1]
            for (mono, _), v in simple.items():
                poles[1][mono, i] = v
        return poles

    P.bc_provider = controls
    print(f'Total {total}: {inputs}', flush=True)
    triple = [('J', T.generators.index(name), k) for name, k in inputs]
    changes = defaultdict(dict)
    for pq, el in P.alg.jacobi(*triple, 8).items():
        for (mono, slot), v in el.items():
            if slot is None or P.alg.w(mono) != 8:
                raise AssertionError((pq, mono, slot, v))
            if slot in slots:
                marked = [x[2] for x, d in mono if d]
                if pq != (1, 1) or marked != [(0, 1)]:
                    raise AssertionError((pq, mono, slot, v))
            changes[slot][pq, mono] = v

    print('Unmodified: 0 nonzero coefficients through four loops')
    print('K control:', len(changes['K']))
    if not changes['K']:
        raise AssertionError('K control did not detect a change.')
    if total == (4, 4):
        return

    rows = set().union(*(changes[i] for i in slots))
    together = sum(sum(changes[i].get(row, 0) for i in slots) != 0 for row in rows)
    print('Derivative on Jt[0,1], all four positions together:', together)
    print('One position at a time:', [len(changes[i]) for i in slots])
    if not together:
        raise AssertionError('The simultaneous change went undetected.')

    # Fix the derivative on Jt_E42[0,1]. The dual of H2 commutes with
    # E43 and the dual of H3 commutes with E32. All H3's therefore
    # precede the marked field on the chain and all H2's follow it.
    def letter(colour, k=(0, 0), d=0):
        return (('Jt', T.generators.index(colour), k), d)

    print('Change in the (1,1) Jacobi component, in units of (16 pi^2)^(-4)')
    print('Each column changes one marked c by 10%.')
    for i in slots:
        fields = ([letter('E42', (0, 1), 1)] + [letter('H3')] * (i - 1)
                  + [letter('H2')] * (4 - i))
        row = ((1, 1), tuple(sorted(fields, key=P.alg.lkey)))
        values = [changes[j].get(row, 0) for j in slots]
        print(f"{i-1} H3 and {4-i} H2:", *(str(v) for v in values))
        if [j for j in slots if values[j-1]] != [i]:
            raise AssertionError((row, values))
    print('PASS. All four positions can be distinguished for this triple.')


if __name__ == '__main__':
    check([('H3', (0, 1)), ('E34', (0, 3)), ('E12', (4, 0))], (4, 4))
    check([('E41', (0, 1)), ('E13', (2, 2)), ('E32', (2, 2))], (4, 5))
