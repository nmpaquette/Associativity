# Status: what is established, how it was checked, what is open

This page says how far each formula in the package has been tested and what remains open. The
formulas themselves are in the [formula reference](coefficients/closed_form_coefficients_reference.pdf);
equation numbers below are the reference's. Every check named here is a script in
[`checks/`](../checks/README.md) or a test in `tests/`, and every comparison is
in exact rational arithmetic.

## The coefficients

| Coefficient | OPE | Formula | How it has been checked |
|---|---|---|---|
| f | J̃ J | (2.5), (2.10) | both lowering orders of the recursion agree; the J̃ J J associativity equation on 24,786 label sets through three loops; J̃ J J in the engine through two loops |
| a | J J → J J̃ᵐ | (3.2) | J J J and J̃ J J associativity through two loops (engine) |
| g, h₁, h₂ | J J → E J̃ᵐ | (3.3)–(3.5) | associativity and covariance at one loop (engine); at higher loops they enter the J J J identities checked for b, c below |
| k, l | F J | (3.6), (3.7) | F J J associativity and covariance at tree level and one loop |
| a∗, d∗, e∗, h∗ | matter | (3.11)–(3.14) | through two loops for sl(2) with N_f flavours (engine); at one loop for ∧²F ⊕ ∧²F∨ of sl(4) |
| i | J J → F J̃ᵐ | (4.2) | compatible with the fibre SL(2) through two loops; it enters every J J J identity checked for b, c below, including all terms that contain F |
| j | E J | (4.4)–(4.5) | compatible with the fibre SL(2) and E J J associative through two loops; uses f at physical labels only |
| b_λ, c_λ | J J → J̃ᵐ | Section 5 | see the next section |

Given the OPEs of the generators, the engine (`assoc/ope.py`) evaluates the associativity
equations, referred to in the code as Jacobi identities. The (p,q) component of `jacobi` is
obtained by inserting z₁^(q−1) z₂^(p−1) in the contour integrals of §3.1 of the paper, so that
(p,q) = (l+1,1) gives precisely eq. (3.1). In taking the OPE with a normal ordered product we use
Wick's theorem, including the double contractions as in the formula following eq. (3.2).

## The complete J J poles b_λ and c_λ

b_λ = b + λ̂²d (double pole) and c_λ = c + λ̂²e (simple pole) are the complete J̃-only terms of
J J. They live on three families of colour tensors: the chain K, multiplying ν = C_A − T(R), and
the chain products P_p and Q_p, multiplying λ². The code reaches them by three independent routes.

1. **Closed formulas** (`api.kpq`, `assoc/kpq.py`): Section 5 of the reference. Finite sums of
   products of f with rational weights, valid for any gauge algebra and matter content, at any
   loop order.
2. **Direct recursion** (`api.poles`, `assoc/determine.py`): the Jacobi identity of J[t], J[v],
   J[ε] with ε a unit label determines the poles of J[t] J[v + ε] from lower ones. Evaluated by
   the engine for a chosen gauge algebra. It uses a subset of the Jacobi identities, so on its own
   it gives the unique candidate, not a proof.
3. **Solving** (`assoc/solve.py`): leave b, c unknown on all invariant tensors, impose every J J J
   Jacobi identity at given label totals together with fibre-SL(2) covariance, and solve exactly.
   Slow, but it assumes nothing about the form of the answer.

### Where the formulas come from

They are derived in Appendix B.6 of the paper, which also explains why the collected b_λ, c_λ are
unique once the other coefficients and the one-loop normalisation are fixed. The reference writes
the same formulas with every sum and weight explicit. The scalars it lists are ordered
representatives: individual values can be redistributed among output orderings, and only the
operators, after the commuting outputs are collected, are unique.

### What the code checks

**The code evaluates the reference's formulas.** `reference_formulas.py` and
`reference_products.py` transcribe the formulas directly from the reference, independently of the
package, and compare.

| Formula | Loop orders | Comparisons | Result |
|---|---|---|---|
| f path sum (2.10) | 1–3 | 159 | equal |
| i (4.2) | 0–2 | 236 | equal |
| j (4.4)–(4.5) | 0–2 | 511 | equal |
| single-chain b (5.4) and c_s (5.10)–(5.11) | 1–4 | 1,060 | equal |
| short b₂,₀ (5.5) | 2–4 | 329 | equal |
| b₂,ₚ (5.8) | 2–4 | 1,383 | equal |
| b₁,ₚ (5.9) | 2–4 | 1,383 | equal |
| c₁,ₚ;ₛ and c₂,ₚ;ₛ (5.13)–(5.16) | 2–4 | 7,948 | equal |
| every number quoted in Section 6, and the paper's example (B.59), quoted below (5.9) | | 39 | equal |

**Formulas = direct recursion**, operator coefficient by operator coefficient: 379 coefficients
through three loops in sl(2) with N_f = 0, 2, 3, 8 and in sl(3) (`tests/test_kpq.py`), and 378
coefficients at five loops in sl(2) with N_f = 0 and 3 (`consistency_scan.py`, mode `rec`).

**Direct recursion = solving**: every coefficient through four loops in su(2), with matter, and
through three loops in sl(3) (`determine_validate.py`).

**Sufficiency.** `sufficiency.py` puts the formula values into the OPE table and evaluates the
complete J J J Jacobi identity: every component, every order up to m, for every label triple with
t + r + s = T. The formulas were derived from two components with one unit label, so everything
else is a test. b and c enter no other Jacobi identity. No non-zero coefficient was found.

| Theory | Loops | Label totals T | Colours |
|---|---|---|---|
| SU(2), axion only | 2 | (2,2) (2,3) (3,3) (4,4) (4,5) (5,5) | all |
| | 3 | (3,3) (3,4) (4,4) (4,5) (5,5) (5,6) (6,6) | all |
| | 4 | (4,4) (4,5) (5,5) (5,6) (6,6) | all |
| | 5 | (5,5) (5,6) | all |
| SU(2), N_f = 3 (with axion) | 2, 3 | (3,3) (4,4) (4,5) | all |
| | 4 | (4,4) (4,5) (5,5) | all |
| SU(2), N_f = 8 (no axion) | 2, 3 | (3,3) (4,4) (4,5) | all |
| | 4 | (4,4) (4,5) (5,5) | all |
| SU(3), axion only | 2 | (3,3) (3,4) (4,4) | 40 sampled per label triple |
| | 3 | (3,3) (3,4) (4,4) (4,5) | 40 sampled |
| | 4 | (4,4) (4,5) | 20 sampled |
| SU(3), N_f = 3 (with axion) | 2, 3 | (3,3) (3,4) (4,4) | 40 sampled |
| | 4 | (4,4) (4,5) | 20 sampled |
| Sp(2) + 12, SU(4) + 4, SO(8) | 2, 3 | (3,3) (3,4) | 12 sampled |
| SU(4), 8 flavours + one antisymmetric flavour (no axion) | 2, 3 | (3,3) (3,4) | 12 sampled |
| | 4 | (4,4) (4,5) | 12 sampled (504 and 684 triples) |

Negative controls: scaling one sector (K, P or Q) of the order-m formula by 11/10 produces
thousands of non-zero coefficients, all at order m. The exception is the K control in SU(3) with
N_f = 3, which passes as it must: C_A − T(R) = 0 there, so the K sector is absent. In SU(4) with
8 flavours and one antisymmetric flavour it is the other way round: λ² = 0, so the K control fails
(12,218 coefficients at two loops, 18,347 at three) and the P control passes.

Limits of this check: colours are sampled outside SU(2); one ordering of each label triple; at
four and five loops the label totals are the first one or two levels where the order-m poles
appear. It is strong evidence, not a proof.

**Identities behind the derivation** (`consistency_scan.py`): the chain Ward identity at general
labels (27 of 27 cases, two to six loops), and operator skew-symmetry and fibre-SL(2)
covariance of the assembled poles (80 of 80: sl(2) and sl(3) through five loops, Sp(2) and SO(8)
at three).

**Sixth-order traces at four loops** (`su6_sixth_order_traces.py`). At four loops the traces in the
associativity equations contain six generators, which the quartic anomaly condition does not
control by itself. This script tests them in SU(6) with 8 flavours F + F* and one flavour
∧²F + ∧²F*, where λ = 0 and ν = −12, so the formulas predict that only the single chain survives.
It builds the representations itself, evaluates the double contractions and the normal-ordering
term of paper eqs. (B.61), (B.62) with the actual traces using only f, and compares with the
single-chain b and c of `api.kpq`: the six zero-mode equations and the contact equation, for two
colour configurations (one six-cycle, two disjoint triangles) at three label sets each, all equal.
With all six colours equal, the four contributions to the sixth trace are separately non-zero and
sum to zero. The comparison fails if b, one c, or the three-loop f is rescaled by 11/10. It is
independent of the engine and of `Theory`, which has the same family as `Theory(N, matter='asym')`.

**SU(N) with 8 flavours and one antisymmetric flavour** (`tests/test_asym.py`). The matter is
R = 8 (F ⊕ F∨) ⊕ ∧²F ⊕ ∧²F∨. With the matrices of the representation, Tr_adj X⁴ − Tr_R X⁴ = 0 and
ν = −12 for N = 2, …, 7 (the test runs N ≤ 5). For N = 2 and N = 3 the J J and J̃ J OPEs are those of SU(2) with 8 flavours
and of SU(3) with 9, term by term. In SU(4): the open-index terms contracted with the theory's
tensors equal `Theory.ope` term by term, the matter-bilinear a∗ terms included; the one-loop
identities (M̃ M J), (M J J), (M̃ J J), (M M̃ J) hold for the fields of the antisymmetric flavour on
1,920 sampled triples, with the sign conventions fixed for fundamentals, and fail when any one of
the five signs is flipped; and the complete J J J identity holds through four loops (table above). At four loops and label
total (4,5), one of the four outputs J̃ of a c term carries the label (0,1) and the other three
(0,0), so the identity distinguishes the c with the derivative on that output from the c's with
the derivative on one of the others. The complete control was run at two
and three loops. At four loops (`su4_marked_c.py`) the K control was run on one triple at each
total and gives 183 non-zero coefficients at (4,4) and 1,260 at (4,5), all at four loops. For the
triple J_E41[0,1], J_E13[2,2], J_E32[2,2] at total (4,5), multiplying one of the four c's with the
derivative on J̃[0,1] by 11/10 gives 69, 104, 106 and 76 non-zero coefficients, and the
coefficients of the four operators ∂J̃_E42[0,1] (J̃_H3[0,0])^(i−1) (J̃_H2[0,0])^(4−i), i = 1, …, 4,
respond to the i-th of them alone. So the four marked coefficients are tested separately.
The same theory at N = 6 is the one of the sixth-order trace check.

**Other gauge algebras** (`validate_family_two_loop.py`): at two loops, t = (2,1), r = (1,2), the
two lowering directions of the recursion agree for Sp(2) + 12 fundamentals, SU(4) + 4 flavours,
SO(8) and SU(3), and disagree in every block for each control (wrong matter content, or a doubled
axion coupling). This is what `Theory.tested` records. It is a compatibility check on sampled
colour pairs.

## Structural results

- J[0] J[K] is tree-level without this being imposed.
- With matter, the one-loop b and c are the axion-only values times (2h∨ − T(R))/(2h∨).
- Through four loops at the lowest label total, full-length chains scale with ν and every other
  tensor with λ², exactly linearly in N_f (`matter_scan.py`, `four_loop_matter_scan.py`).
- b_λ and c_λ need the product tensors P_p, Q_p (for instance K_ab K^{de} at two loops), not only
  the chain K. This is a statement about the combinations b_λ = b + λ̂²d and c_λ = c + λ̂²e, which
  are what associativity determines; it says nothing about d and e separately.
- At ((m,0),(0,m)) with all outputs J̃[0]: b = −1/(6 (m−1)!) and the chain part of c is
  −[(m−2)(m+1)/2 + 2s]/(6 (m+1)!), checked through seven loops.
- When all outputs but one are J̃[0], the chain scalars reduce to a function of the degrees of t
  and r times a single SL(2) invariant. At two loops b and one of the two c's are rational in the
  degrees; the other c contains harmonic numbers (`reduced_coefficients.py`).

## Open

- **Sufficiency beyond the tested levels.** In code, the complete J J J Jacobi identity is tested
  only at the levels in the table above.
- **g, h₁, h₂, k, l beyond one loop** are tested only indirectly, through the J J J identities in
  which they appear.
- **The split of b_λ into b and d, and of c_λ into c and e.** Only the totals are determined. A
  separate meaning for b, d, c, e needs a definition first.
- **Simpler closed forms**: of f beyond the path sum (2.10), and of the remaining finite sums in
  Section 5.
- **Other theories**: exceptional gauge algebras, and matter other than copies of the defining
  representation and, for sl(N), the antisymmetric square, are not set up in `Theory`. The scalar
  formulas do not depend on the algebra; what is missing is the group theory and the anomaly
  bookkeeping. SU(N) with 8 flavours and one antisymmetric flavour is set up for every N
  (`Theory(N, matter='asym')`); beyond N = 3 it has been run through the engine only at N = 4.
- **Speed**: pure Python. The product scalars of `api.kpq` are practical through six loops (about
  9 s of table building per process, then one to two seconds per label set).

## Advice for anyone extending the checks

- Make sure a test reaches the loop order and the sector it claims to test. Labels that are too
  small make a test pass vacuously; a compatibility test at label total (2,2) cannot see the
  anomaly. Use a negative control.
- Compare tensors as operators. The tensor bases are redundant once the J̃'s commute, so scalar
  representatives can differ by terms that cancel after collection.
- When solving, lower-order b and c must be supplied as known: the engine drops products of two
  unknowns.
- Long engine runs for sl(3) take hours. Prefer `api.poles`, sampled colours, su(2), or sl(2) with
  matter.
