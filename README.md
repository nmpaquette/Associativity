# assoc — OPE coefficients of the all-orders chiral algebra for 4d form factors

Exact, arbitrary-loop OPE coefficients of the chiral algebra of
Fernández & Paquette, *Associativity is enough* (arXiv:2412.17168), together with a general
engine that checks associativity of the full algebra order by order in ħ.

Pure Python (3.10+), standard library only. All arithmetic is exact (`fractions.Fraction`).

**The formulas.** Every analytic expression this code evaluates is written out, in the paper's
notation, in the **[formula reference](docs/coefficients/closed_form_coefficients_reference.pdf)**
([guide and index](docs/coefficients/README.md), [LaTeX source](docs/coefficients/closed_form_coefficients_reference.tex)):
the gauge kernel f, the axion coefficients i and j, the other coefficients built from f, and every
tensor family of the complete double and simple poles b_λ, c_λ of J J at any loop order.
[How the code maps to it](docs/coefficients/README.md#in-the-code). These are the formulas of the
paper, written with every sum and boundary case explicit; the code implements them exactly.

**How far it has been checked** is in [docs/status.md](docs/status.md).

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
b + λ̂²d and c + λ̂²e). Supported theories (`Theory(N, nf=None, family='sl'|'so'|'sp', matter='fund'|'asym')`), with the
axion where needed:

| family | matter | anomaly-free when | λ² | ν = C_A − T(R) |
|---|---|---|---|---|
| sl(2), sl(3) | N_f flavours | any N_f ≤ 6 + N | 6 + N − N_f | 2N − 2N_f |
| sl(N ≥ 4) | N_f flavours | N_f = N | 6 | 0 |
| so(N ≥ 8) | N_f vectors | N_f = N − 8 | 3 | 6 |
| sp(N) | N_f fundamentals | N_f = 2N + 8 | 3 | −6 |
| sl(N), `matter='asym'` | 8 flavours and one antisymmetric flavour | every N | 0 | −12 |

`T.tested` says whether the theory passed the two-loop compatibility check.

The last row is a family that needs no axion at any N: SU(N) with R = 8 (F ⊕ F∨) ⊕ ∧²F ⊕ ∧²F∨, for
which λ² = 0 and ν = −12, so the E and F terms are absent and b, c live on the single chain K.

```python
T = Theory(4, matter='asym')                      # command line: --theory sl:4:asym
T.ope(('J', 'E12', (2, 1)), ('J', 'E21', (1, 2)), 2)
T.matter_labels                                   # ['F1_1', ..., 'Fb8_4', 'A9_1_2', ..., 'Ab9_3_4']
T.ope(('Mt', 'Ab9_1_2', (1, 1)), ('M', 'A9_1_3', (1, 0)), 1)
```

```sh
python -m assoc ope --theory sl:4:asym 2 J:E12:2,1 J:E21:1,2        # loops X Y
```

The matter indices are named: `F3_2` and `Fb3_2` are the components e₂ of F and of F∨ in flavour 3,
`A9_1_2` and `Ab9_1_2` are e₁∧e₂ of ∧²F and its dual basis vector (flavour 9); `T.matter_index`
gives the position. For N = 2 and N = 3 the family is SU(2) with 8 flavours and SU(3) with 9, which
are in the rows above, and the OPEs agree. Building sl(N) takes about ten seconds at N = 6; the
open-index output described next needs only ν and λ² and is immediate for any N.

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
(or `so:10`, `sp:2`, `sl:2:8`, `sl:6:asym`) or `--nu 6 --lam2 9` to have them multiplied in, `--matter` for the
matter-bilinear terms, `--json` for machine-readable output. In a theory without the axion (λ² = 0,
for example `sl:2:8`) the terms with E or F, whose overall factor is λ̂, are left out. Pairs: J J, J̃ J, E J, F J. In Python:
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

K (the chain of paper eq. (3.14)) multiplies ν; the chain products P_p and Q_p multiply λ². They are
the two tensor structures in paper eq. (3.16), reference eq. (5.2): for m outputs,

    P_p = K^{d₁e} K_{ea}^{d₂…d_p} · K^{d_{p+1}f} K_{fb}^{d_{p+2}…d_m}             p = 1, …, m−1
    Q_p = K_{ab}^{d₁…d_p} · K^{d_{p+1}e} K^{d_m f} K_{ef}^{d_{p+2}…d_{m−1}}       p = 0, …, m−2

In P_p the two currents a and b sit on different chains, with p outputs on the first; in Q_p they
sit on the same chain with p outputs, and the remaining outputs form a closed chain. The same
definitions, with the index conventions for the simple pole, are at the top of `assoc/kpq.py`. `Theory` uses these formulas by default
(`route='formula'`); `route='recursion'` uses the direct recursion instead, which is slower and
agrees wherever compared.

The theory-independent scalar coefficients are also available directly:

```python
from assoc import api

api.f(2, (1, 1), (1, 1), ((0, 0), (0, 0), (0, 0)))     # Fraction(1, 12)
api.i(1, (1, 1), (1, 1), ((0, 0), (0, 0)))             # Fraction(-2, 3)
api.nonzero("a", 1, (2, 1), (1, 1))                    # {ks: [parts...]} for every non-zero entry
api.STATUS["j"]                                        # where the formula is, and how it was checked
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

Worked examples, each run as `PYTHONPATH=. python examples/NAME.py` from the repository root:

| Example | Shows |
|---|---|
| `quickstart.py` | choose a theory and read off an OPE by colour components |
| `ope_question.py` | an OPE with open colour indices, with and without a theory's numbers |
| `select_terms.py` | pick particular terms out of an OPE, and how they collapse to one number per operator in a chosen theory |
| `named_tensors.py` | the all-loop J J poles as scalars on the tensors K, P, Q |

## Conventions

**Units.** Every returned value is an exact rational with the loop factor removed. With
u = 1/(16π²) and m the loop order:

| Returned value | Paper's value |
|---|---|
| any coefficient, except the line below | value × uᵐ  (`api.to_float(value, m)`) |
| a scalar on P_p or Q_p: the P and Q entries of `api.kpq`, shown as `lam^2 * (value)` by `terms` | b₁,ₚ, b₂,ₚ, c₁,ₚ;ₛ, c₂,ₚ;ₛ = value × (−3 uᵐ⁻¹) |

The second line is there because the code writes these terms as λ² × value × uᵐ, while the paper
writes them as λ̂² × scalar, with λ̂² = −λ²u/3. The two are the same operator coefficient. Here λ²
is defined by Tr_adj X⁴ − Tr_R X⁴ = λ² (tr_fund X²)², paper eq. (2.10).

**Labels.** t = (t¹, t²) with non-negative integers; `ks` is a tuple of such pairs. For f, the
first subscript is the label of J̃ and the second that of J.

**Colour tensors.** K^{d₁…dₙ}_{ab} is the chain of paper eq. (3.14), with K^d_{ab} = −f_ab^d and
the empty chain −K_ab. The chain products P_p, Q_p are defined under [Quick start](#quick-start).
Tree level is the m = 0 member of every family, with f⁽⁰⁾ = −1.

**Everything else.** The table at the top of `assoc/api.py` lists, for each coefficient, the
colour tensor, the operator and the power of ħ it multiplies.

## Status of the coefficients

The "Reference" column gives equation numbers of the formula reference, the "Paper" column those of
the paper. `python -m assoc status` prints the status of each coefficient, and
[docs/status.md](docs/status.md) has the details and the open questions.

| Coefficient | OPE | Reference | Paper | Code |
|---|---|---|---|---|
| f | J̃ J | (2.5), (2.10) | (3.44), (3.46) | `api.f` |
| a | J J → J J̃ᵐ | (3.2) | Section 3.2 | `api.a` |
| g, h₁, h₂ | J J → E J̃ᵐ | (3.3)–(3.5) | Section 3.2 | `api.g`, `api.h1`, `api.h2` |
| k, l | F J | (3.6), (3.7) | Section 3.2 | `api.k`, `api.l` |
| a∗, d∗, e∗, h∗ | matter | (3.11)–(3.14) | Section 3.2, (3.13) | inside `Theory.ope` |
| i | J J → F J̃ᵐ | (4.2) | Section 3.2, App. B.4 | `api.i` |
| j | E J | (4.4)–(4.5) | Section 3.2, App. B.3 | `api.j` |
| b_λ, c_λ: decomposition on K, P_p, Q_p | J J → J̃ᵐ, double and simple pole | (5.2) | (3.16), (3.17) | `Theory.poles` (operators) |
| b on the chain K | double pole | (5.3)–(5.4) | (B.50)–(B.51) | `api.kpq(...)['B']['K']` |
| b₁,ₚ on P_p | double pole | (5.9) | (B.60) | `api.kpq(...)['B']['P'][p]` |
| b₂,ₚ on Q_p | double pole | (5.8); p = 0 also (5.5) | (B.65) | `api.kpq(...)['B']['Q'][p]` |
| c_s on the chain K | simple pole | (5.10)–(5.11) | (B.50)–(B.52) | `api.kpq(...)['C']['K'][s]` |
| c₁,ₚ;ₛ on P_p | simple pole | (5.13) | (B.64) | `api.kpq(...)['C']['P'][p][s]` |
| c₂,ₚ;ₛ on Q_p | simple pole | (5.15)–(5.16) | (B.66)–(B.69) | `api.kpq(...)['C']['Q'][p][s]` |
| c_λ with the derivative on the first output | simple pole | (5.18)–(5.19) | (B.70) | `Theory.poles` |
| the same poles, component by component | | direct recursion from associativity | | `api.poles` |

b_λ = b + λ̂²d and c_λ = c + λ̂²e are the complete J̃-only poles; only these totals are determined.

## Layout

| Path | Contents |
|---|---|
| `docs/coefficients/` | **the formula reference** (PDF, LaTeX source, guide): every coefficient in the paper's notation |
| `docs/status.md` | what is established, how it was checked, what is open |
| `assoc/api.py` | the public interface (scalar coefficients, `kpq`, `poles`, `STATUS`) |
| `assoc/__main__.py` | command line |
| `assoc/fcoeff.py`, `assoc/coeffs.py` | f; i and j |
| `assoc/kpq.py` | all-order scalars of the complete J J poles on the tensors K, P, Q; operator assembly |
| `assoc/theory.py` | choose a theory and get OPEs by colour components |
| `assoc/symbolic.py` | OPEs with open colour indices: coefficient × named tensor × operator; text output |
| `assoc/ope.py` | general engine: normal-ordered products, OPE poles, Jacobi identities for any chiral algebra given by generator OPEs |
| `assoc/paper.py`, `assoc/matter.py` | this chiral algebra (gauge, axion and matter sectors) as input for the engine; fibre-SL(2) covariance |
| `assoc/determine.py`, `assoc/solve.py` | the complete J J poles by direct recursion, and by solving the Jacobi identities |
| `assoc/algebra.py`, `assoc/linsolve.py` | Lie-algebra data; exact linear solving |
| `tests/` | regression suite |
| `examples/` | short runnable examples |
| `checks/` | the scripts behind the checks in `docs/status.md`; see `checks/README.md` |
| `checks/logs/` | logs of the long validation runs |

## Tests

```sh
python3 tests/run_all.py
```

About 30 seconds, no dependencies. It covers the f kernel, the engine (su(2) current algebra
and its Sugawara stress tensor), the public API against the engine's independently assembled
OPEs (about 93,000 terms through two loops), the K, P, Q formulas against independent
transcriptions of the reference and against the direct recursion, and associativity and
fibre-SL(2) covariance through two loops.

## Solving for unknown coefficients

The engine can also be used to *find* coefficients. `assoc.paper.Paper(g, N, mode=...)` builds the
algebra through order ħ^N with chosen coefficients left unknown (`mode={'i': 'free'}`, say; the
two-loop and higher b, c are unknown unless supplied); `Paper.equations(triples)` returns the
Jacobi identities as linear equations and `assoc.linsolve.solve_sparse` solves them exactly
(modular elimination, rational reconstruction, then exact verification against every equation).
`checks/two_loop_solve.py` is the worked example.

## Known limitations

- **How far the all-order b and c are tested.** The formulas are derived in Appendix B.6 of the
  paper. Independently of that derivation, the code obtains the same values numerically from a
  subset of the Jacobi identities (`api.poles`) and checks the complete J J J Jacobi identity
  (every pole component through the stated loop order, for each triple tested) with the engine:
  sl(2) with N_f = 0 through five loops; sl(2) with N_f = 3, 8, sl(3) with N_f = 0, 3, and SU(4)
  with 8 flavours and one antisymmetric flavour through four loops; Sp(2) + 12, SU(4) + 4 and
  SO(8) through three loops, at the label totals listed in [docs/status.md](docs/status.md). Beyond
  those levels the code has not tested it.
- Only the collected b_λ = b + λ̂²d and c_λ = c + λ̂²e are determined; no separate values are
  assigned to the diagrammatic b, d or c, e.
- Beyond sl(2), these runs sample colour components rather than using all of them.
- Pure Python: f and the scalar coefficients are fast; large associativity solves take minutes.
- `api.kpq`: the chain (K) scalars are cheap at any practical loop order. The product (P, Q) scalars
  build a table of diagram weights once per loop order and process (0.4 s at five loops, about 9 s
  and 40 MB at six) and then cost a few tenths of a second per label set at five loops, one to
  two seconds at six.

## Citing

If you use this code, please cite V. E. Fernández and N. M. Paquette, *Associativity is enough: an
all-orders 2d chiral algebra for 4d form factors*, arXiv:2412.17168 (see `CITATION.cff`).

## Acknowledgements

The code was written with coding assistance from Claude (Anthropic), using Claude Code. ChatGPT
6.2–6.3 (OpenAI), through the ChatGPT for Academic Researchers program, assisted by finding useful
equivalent presentations of the formulas and helping to subject them to numerous checks.

## Licence

MIT; see `LICENSE`.
