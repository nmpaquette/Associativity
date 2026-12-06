"""The complete J J poles on named colour tensors, valid for every gauge algebra and matter content.

At m loops the Jt-only part of J_a[t](z) J_b[r](0) is

    nu * (scalar) * K  +  lambda^2 * sum_p (scalar) * P_p  +  lambda^2 * sum_p (scalar) * Q_p

with nu = C_A - T(R), lambda^2 the anomaly coefficient of paper eq. (2.10), K the chain of paper eq. (3.14) and
P_p, Q_p products of two chains (definitions at the top of assoc/kpq.py).  The scalars do not depend
on the theory.

    python examples/named_tensors.py
"""
from assoc import api
from assoc.theory import Theory

zero = (0, 0)

# two loops, t = r = (1,1), outputs Jt[0,0] Jt[0,0]
s = api.kpq(2, (1, 1), (1, 1), (zero, zero))
print("double pole:  K", s['B']['K'], " P_1", s['B']['P'][1], " Q_0", s['B']['Q'][0])
show = lambda d: {i: str(v) for i, v in d.items()}
print("simple pole:  K", show(s['C']['K']), " P_1", show(s['C']['P'][1]), " Q_0", show(s['C']['Q'][0]))

# the chain scalars at the minimal level, loop by loop:  b_K = -1/(6 (m-1)!)
for m in range(1, 6):
    s = api.kpq(m, (m, 0), (0, m), (zero,) * m)
    print(f"m = {m}:  b_K = {s['B']['K']},  c_K = {[str(v) for v in s['C']['K'].values()]}")

# contract with the tensors of a chosen theory: the same operators come out of the direct recursion
T = Theory(3)
formula = T.poles(2, (2, 1), (1, 2), 'E12', 'E21')
recursion = T.poles(2, (2, 1), (1, 2), 'E12', 'E21', route='recursion')
print("\nSU(3), two loops, J_E12[2,1] J_E21[1,2]:", len(formula[1]), "simple-pole and", len(formula[2]),
      "double-pole terms; formula == recursion:", formula == recursion)
