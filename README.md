# assoc — OPE coefficients of the all-orders chiral algebra for 4d form factors

Exact, arbitrary-loop OPE coefficients of the chiral algebra of
Fernández & Paquette, *Associativity is enough* (arXiv:2412.17168), together with a general
engine that checks associativity of the full algebra order by order in ħ.

Pure Python (3.10+), standard library only. All arithmetic is exact (`fractions.Fraction`).

**The formulas.** Every analytic expression this code evaluates is written out, in the paper's
notation, in the **[formula reference](docs/coefficients/closed_form_coefficients_reference.pdf)**
([guide and index](docs/coefficients/README.md), [LaTeX source](docs/coefficients/closed_form_coefficients_reference.tex)):
the gauge kernel f, the corrected i and j, the other coefficients built from f, and every tensor
family of the complete double and simple poles b_λ, c_λ of J J at any loop order.
[How the code maps to it](docs/coefficients/README.md#in-the-code).

## Install

```sh
pip install .            # from a clone of this repository; then `assoc ...` or `python -m assoc ...`
```

No dependencies. Without installing, run from the repository root (`python -m assoc ...`,
`PYTHONPATH=. python examples/quickstart.py`).

## Quick start

Choose a theory, then ask for the terms of any OPE at a given loop order:

```python
from assoc.theory import Theory

T = Theory(3)                 # SU(3) + axion;  Theory(2, nf=8): SU(2), 8 flavours, no axion
T.ope(('J', 'E12', (1, 1)), ('J', 'E21', (1, 1)), 2)
# -> {'prefactor': 'hbar^2', 'poles': {1: {monomial: Fraction, ...}, 2: {...}}}
```

```sh
python -m assoc ope 3 0 2 J:E12:1,1 J:E21:1,1        # N nf loops X Y
```

Every term of X(z) Y(0) at that order is returned in the paper's normalisation, by explicit colour
components in the basis `T.generators`: the J J̃ᵐ, F J̃ᵐ, E J̃ᵐ, matter and pure-J̃ terms (the full
b + λ̂²d and c + λ̂²e). Supported theories (`Theory(N, nf=None, family='sl'|'so'|'sp')`), with the
axion where needed:

| family | matter | anomaly-free when | λ² | ν = C_A − T(R) |
|---|---|---|---|---|
| sl(2), sl(3) | N_f flavours | any N_f ≤ 6 + N | 6 + N − N_f | 2N − 2N_f |
| sl(N ≥ 4) | N_f flavours | N_f = N | 6 | 0 |
| so(N ≥ 8) | N_f vectors | N_f = N − 8 | 3 | 6 |
| sp(N) | N_f fundamentals | N_f = 2N + 8 | 3 | −6 |

`T.tested` says whether the theory passed the two-loop compatibility check.

**Open colour indices: "what is the m-loop OPE of J[t] with J[r]?"** Without choosing a gauge
algebra, every term comes back as an evaluated coefficient times a named colour tensor times an
operator:

```sh
python -m assoc terms 3 "J[3,0] J[0,4]"
```

```text
J_a[3,0](z) J_b[0,4](0)  at 3 loops
hbar^3 / z^2
  [b on the chain K]
     nu * (-1/6)  K^{d1 d2 d3}_{ab}  :Jt_d1[0,0] Jt_d2[0,0] Jt_d3[0,1]:
     ...
  [b on Q_p]
    lam^2 * (1/12)  Q_1^{d1 d2 d3}_{ab}  :Jt_d1[0,0] Jt_d2[0,0] Jt_d3[0,1]:
     ...
lam-hat hbar^(7/2) / z^2
  [g: axion E]
    (1/6)  K^{d1 d2 d3}_{ab}  :E[0,1] Jt_d1[0,0] Jt_d2[0,0] Jt_d3[0,0]:
```

Here ν = C_A − T(R) and lam² = λ²_{g,R} are the only theory-dependent numbers; add `--theory sl:3`
(or `so:10`, `sp:2`, `sl:2:8`) or `--nu 6 --lam2 9` to have them multiplied in, `--matter` for the
matter-bilinear terms, `--json` for machine-readable output. Pairs: J J, J̃ J, E J, F J. In Python:
`assoc.symbolic.ope_terms(3, ('J', (3, 0)), ('J', (0, 4)))` and `assoc.symbolic.show(...)`.
Contracting these terms with a theory's tensors reproduces `T.ope` term by term (tested).

**Named tensors, all loop orders.** The complete J̃-only poles of J J are also available as scalars
on three universal tensor families, valid for any algebra and matter (no colour components):

```python
api.kpq(2, (1, 1), (1, 1), ((0, 0), (0, 0)))
# {'B': {'K': 1/12, 'P': {1: -1/6}, 'Q': {0: -1/36}},                    double pole
#  'C': {'K': {1: 1/36, 2: 1/18}, 'P': {1: {1: -1/4, 2: 1/12}}, 'Q': {0: {1: -1/72, 2: -1/72}}}}
T.poles(2, (1, 1), (1, 1), 'E12', 'E21')      # the same, contracted with T's tensors, as operators
```

K (the chain of eq. (3.14)) multiplies ν; the chain products P_p and Q_p multiply λ². Definitions
and index conventions are at the top of `assoc/kpq.py`. `Theory` uses these formulas by default
(`route='formula'`); `route='recursion'` uses the direct recursion instead, which is slower and
agrees wherever compared.

The theory-independent scalar coefficients are also available directly:

```python
from assoc import api

api.f(2, (1, 1), (1, 1), ((0, 0), (0, 0), (0, 0)))     # Fraction(1, 12)
api.i(1, (1, 1), (1, 1), ((0, 0), (0, 0)))             # Fraction(-2, 3)
api.nonzero("a", 1, (2, 1), (1, 1))                    # {ks: [parts...]} for every non-zero entry
api.STATUS["j"]                                        # how far this formula has been checked
```

```python
# full J_a[t] J_e[r] poles (all colour tensors) at any loop order; here su(2), four loops
api.poles("su2", 4, (4, 0), (0, 4), 0, 0)             # {1: simple pole, 2: double pole}
api.poles("sl2", 2, (1, 1), (1, 1), 0, 1, nf=8)       # with matter: 8 flavours, no axion
```

```sh
python -m assoc f 2 1,1 1,1 0,0 0,0 0,0 --float      # one value; labels written t1,t2
python -m assoc poles su2 3 3,0 0,3 0 1              # full poles of J_0[3,0] J_1[0,3] at three loops
python -m assoc kpq 3 3,0 0,3 0,0 0,0 0,0            # named-tensor scalars (K, P, Q) at three loops
python -m assoc list i 1 1,1 1,2                     # all non-zero entries, as JSON
python -m assoc status                               # status of every coefficient
```

Worked examples: `examples/quickstart.py` and `examples/named_tensors.py`.

## Conventions

- **Units.** Every value is a rational number in units of u^m, u = 1/(16π²):
  paper value = returned value × (16π²)^(−m). `api.to_float(value, m)` converts.
- **Labels.** t = (t¹, t²) with non-negative integers; `ks` is a tuple of such pairs.
  For f, the first subscript is the label of J̃ and the second that of J.
- **Colour tensors.** K^{d₁…dₙ}_{ab} is the chain of eq. (3.14), with K^d_{ab} = −f_ab^d and
  the empty chain −K_ab; tree level is the m = 0 member of every family, with f⁽⁰⁾ = −1.
- **λ̂.** λ̂² = −λ²/(48π²), with Tr_adj X⁴ − Tr_R X⁴ = λ² (tr_fund X²)².
- The table at the top of `assoc/api.py` lists, for each coefficient, the colour tensor,
  the operator and the power of ħ it multiplies.

## Status of the coefficients

| Coefficient | OPE | Status |
|---|---|---|
| f | J̃ J | reference eqs. (2.5), (2.10); validated through two loops (associativity), eq. (3.16) on 24,786 instances |
| a | J J → J J̃ᵐ | reference eq. (3.2); validated through two loops |
| i | J J → F J̃ᵐ | **corrected**: the fibre-SL(2)-covariant expression, reference eq. (4.2); checked at m = 1, 2, 3. The printed (B.13)–(B.15) is `api.i(..., printed=True)` |
| g, h₁, h₂ | J J → E J̃ᵐ | reference eqs. (3.3)–(3.5); validated at one loop; higher m as printed, not yet checked |
| k, l | F J | reference eqs. (3.6), (3.7); validated at m = 0, 1 |
| j | E J | **corrected**: the canonical fibre-SL(2)-covariant expression, reference eqs. (4.4)–(4.5), built from physical f only; checked at one loop (covariance, E J J associativity, an independent kernel). The printed (B.12) is `api.j(..., printed=True)`: same operator for E labels of degree ≤ 3, non-covariant from degree 4 |
| b, d | J J double pole | **full tensor b_λ = b + λ̂²d at any loop order, algebra and matter: `api.poles`** (direct recursion from associativity, `assoc/determine.py`). Equals the engine's solution of the complete Jacobi + covariance system through four loops in su(2), with matter, and in sl(3). The analytic form is `api.kpq` (next row but one). `api.b` is only the chain scalar of §3.2 (right at one loop) |
| c, e | J J simple pole | **full tensor c_λ = c + λ̂²e: `api.poles`**, same status. The analytic form at every loop order is `api.kpq`. `api.c` is an older two-loop closed form of the chain part, found by fitting; it equals the all-order formula (reference eq. (5.17)) at two loops and is kept for comparison. `data/c_table.json` tabulates m = 2, 3 |
| b_K, p_p, q_p and their c counterparts | J J on K, P, Q | **all loop orders, any algebra and matter: `api.kpq`** (`assoc/kpq.py`): the formulas of Section 5 of the reference (tensor decomposition (5.2); b (5.4); b₁,ₚ (5.12), (5.15); b₂,ₚ (5.10); c (5.17)–(5.26)). Equal to `api.poles` on every operator coefficient in 101 of 101 cases through four loops (sl(2), sl(3), Sp(2), SU(4), SO(8); resonant cases included). Its K part reproduces the fitted two-loop `api.c` and the two- and three-loop tables exactly |
| a∗, d∗, e∗, h∗ | matter | validated through two loops for sl(2) with N_f (F + F̄) |

Things established with the general engine, beyond the individual formulas:

- The two-loop c equation carries the j-terms with the sign of (B.44), not (B.40).
- With matter, one-loop b and c are the axion-only values times (2h∨ − T(R))/(2h∨).
- With fibre-SL(2) covariance imposed (corrected i and j), two loops is associative in
  su(2) and sl(3), J[0] J[K] is tree-level without being imposed, and the two-loop J̃J̃
  terms of J J at label total (2,2) are unique. d and e are non-zero and need the tensor
  K_ab K^{de} in addition to those of (B.38).

## Layout

| Path | Contents |
|---|---|
| `assoc/api.py` | the public interface (scalar coefficients, `STATUS`) |
| `assoc/__main__.py` | command line |
| `assoc/fcoeff.py`, `assoc/coeffs.py` | closed forms: f, i, j, b |
| `assoc/symbolic.py` | OPEs with open colour indices: coefficient × named tensor × operator; text output |
| `assoc/kpq.py` | all-order scalars of the full J J poles on the tensors K, P, Q; operator assembly |
| `assoc/theory.py`, `assoc/determine.py` | choose a theory and get OPEs; direct recursion for the J J poles |
| `assoc/ope.py` | general engine: normal-ordered products, OPE poles, Jacobi identities for any chiral algebra given by generator OPEs |
| `assoc/paper.py`, `assoc/matter.py` | the paper's algebra (gauge, axion and matter sectors) as input for the engine; fibre-SL(2) covariance |
| `assoc/algebra.py`, `assoc/csolve.py` | Lie-algebra data; exact linear solving; the hand-derived two-loop system |
| `tests/` | regression suite |
| `examples/` | short runnable examples |
| `data/` | tabulated chain coefficients c_p at two and three loops |
| `docs/coefficients/` | **the formula reference** (PDF, LaTeX source, guide): every coefficient in the paper's notation |
| `research/checks/` | research scripts behind the statements above; see `research/checks/README.md` |
| `research/engine/` | logs of the long validation runs |
| `research/HANDOFF.md` | working notes: state of the project and open questions |

## Tests

```sh
python3 tests/run_all.py
```

About 30 seconds, no dependencies. It covers the f kernel, the engine (su(2) current algebra
and its Sugawara stress tensor), the public API against the engine's independently assembled
OPEs (about 93,000 terms through two loops), and the physics results listed above.

## Solving for unknown coefficients

`assoc.paper.Paper(g, N, mode=...)` builds the algebra through order ħ^N with chosen
coefficients left unknown; `Paper.equations(triples)` returns the Jacobi identities as linear
equations and `assoc.csolve.solve_sparse` solves them exactly (modular elimination, rational
reconstruction, then exact verification against every equation).
`research/checks/covariant_two_loop.py` is the worked example.

## Known limitations

- **Status of the all-order b and c.** The formula reference (its Section 7) states a conditional
  theorem: given the known-sector identities (those of f, of the matter coefficients and of the
  corrected i, j, some of which are conjectural at all orders), the collected b_λ, c_λ satisfy the
  associativity equations for every third-current label. The derivation is in longer notes that
  are not in this repository. Independently of that, the code derives the same values from a
  subset of the Jacobi identities (`api.poles`) and checks the complete J J J Jacobi identity
  (every component, every order) with the engine: sl(2) with N_f = 0 through
  five loops, sl(2) with N_f = 3, 8 and sl(3) with N_f = 0, 3 through four loops, Sp(2) + 12,
  SU(4) + 4 and SO(8) through three loops, at the label totals listed in `research/HANDOFF.md`
  section 5f (`research/checks/sufficiency.py`). Beyond those levels the code has not tested it.
- Only the collected b_λ = b + λ̂²d and c_λ = c + λ̂²e are determined; no separate values are
  assigned to the diagrammatic b, d or c, e.
- The sl(3) runs sample colour components rather than using all of them.
- The transformation law of the axion towers E, F under the fibre SL(2) is assumed linear.
- Pure Python: f and the scalar coefficients are fast; large associativity solves take minutes.
- `api.kpq`: the chain (K) scalars are cheap at any practical loop order. The product (P, Q) scalars
  build a table of diagram weights once per loop order and process (0.6 s at five loops, about 14 s
  and 200 MB at six) and then cost a few tenths of a second per label set at five loops, one to
  two seconds at six.

## Citing

If you use this code, please cite V. E. Fernández and N. M. Paquette, *Associativity is enough: an
all-orders 2d chiral algebra for 4d form factors*, arXiv:2412.17168 (see `CITATION.cff`).

## Licence

MIT; see `LICENSE`.
