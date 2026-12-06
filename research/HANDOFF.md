# Handoff: all-orders chiral algebra coefficients (arXiv:2412.17168)

Written 2026-11-30 to continue this work in a new conversation. **The analytic state of the art
is `docs/coefficients/closed_form_coefficients_reference.pdf` (added 2026-12-06, section 5g
below); where an older statement in this note disagrees with it, the reference wins.** Read this first, then
`README.md` (package overview) and `research/checks/README.md` (index of research scripts).

## 1. Where things stand

**Goal.** Exact OPE coefficients of the Fernández–Paquette chiral algebra at any loop order,
above all the J J poles b and c, and a public package that lets a user pick an anomaly-free
theory and get coefficients at chosen loop order and labels.

**Scheme now in use ("covariant scheme").**
- f, a, g, h₁, h₂, k, l: as printed in §3.2.
- i and j: **corrected** fibre-SL(2)-covariant closed forms (reference eqs. (4.2), (4.4)–(4.5);
  originally `research/analytic work/i_replacement_paper_notation.tex`, `j_replacement_paper_notation.tex`). The printed (B.13)–(B.15) and (B.12) break the linear
  fibre SL(2) (i from one loop; j from E labels of degree 4) and were the cause of every
  "J[0] is not tree-level" puzzle.
- b, c (full tensors b + λ̂²d, c + λ̂²e): determined, not assumed. d and e are non-zero and need
  tensors beyond (B.38) (e.g. K_ab K^{de}).

**Three independent routes to b and c, all in exact agreement where compared.**
1. *Engine*: all J J J Jacobi identities + fibre-SL(2) covariance, b and c on all invariant
   tensors (`assoc/ope.py`, `assoc/paper.py`, `assoc/solve.py`). Slow, but the full check.
2. *Direct recursion* (`assoc/determine.py`, `api.poles`): Jacobi of (J[t], J[v], J[ε]) with ε a
   unit label; any algebra and matter; seconds. A necessary condition (unique candidate).
3. *Analytic formulas*: the all-order scalars on K, P, Q of the formula reference, Section 5
   (`assoc/kpq.py`, `api.kpq`); earlier, sl(3)-specific evaluators in `research/analytic work/`.

**Established results.**
- j-terms of the two-loop c equation carry the sign of (B.44), not (B.40).
- Other errata: last sign of the B.3.1 scalar equation; (C.7) needs 1/(k!k!l!l!); edge labels of E
  need the continued f in the *printed* j (moot with the corrected j); sub-maximal terms of the
  printed b need (−1)^(m−n+1).
- J[0] J[K] is tree-level automatically in the covariant scheme.
- Associativity confirmed by the engine: su(2) through four loops (minimal level (4,4)); sl(3)
  through three loops (total (3,3)); sl(2) with N_f flavours at two and three loops.
- Through four loops at the minimal level: full-length chains scale with ν = C_A − T(R), every
  other tensor with λ̂², exactly linearly in N_f (matter scans in sl(2), N_f = 0,1,2,3,4,5,8).
- Chain coefficients: all orders by reference eq. (5.14) (`kpq.c_K`). Earlier: one loop
  (t²r¹ − t¹r²)/12; a two-loop closed form found by fitting (`api.c`), which equals (5.14); tables at two and three loops in
  `data/c_table.json`. Minimal-level pattern for the full-length chains of c_λ at ((m,0),(0,m)):
  −[(m−2)(m+1)/2 + 2p]/(m+1)! (checked against m = 1,2,3,4,5,7 of the analytic note).

## 2. Code map

| Path | Role |
|---|---|
| `assoc/api.py`, `assoc/__main__.py` | public scalar API, `api.poles`, CLI (`python -m assoc ...`) |
| `assoc/theory.py` | `Theory(N, nf=None, family='sl'|'so'|'sp')`, `T.ope(X, Y, m)` — the public "Option 1" interface |
| `assoc/kpq.py` | **Option 2**: all-order scalars of the full J J poles on K, P, Q (`api.kpq`), operator assembly `kpq.operators`; default route of `Theory` |
| `assoc/determine.py` | direct recursion for the full J J poles (`Theory(route='recursion')`, `api.poles`); independent check of kpq |
| `assoc/ope.py`, `paper.py`, `matter.py`, `solve.py` | general OPE engine; the paper's algebra; matter; order-by-order solver |
| `assoc/fcoeff.py`, `coeffs.py` | f; i, j (corrected and printed); printed b; two-loop c |
| `assoc/algebra.py`, `csolve.py` | sl(N), so(n), sp(N), su(2)-ε; `quartic_anomaly`; exact linear solvers |
| `tests/run_all.py` | regression suite, ~22 s, no dependencies |
| `research/checks/` | research scripts (see `research/checks/README.md`; several newer ones are not yet indexed there) |
| `data/` | `c_table*.json`; `research/engine/` cached engine solutions and logs |
| `research/analytic work/` | the parallel analytic effort (see §5) |

Run tests: `python3 tests/run_all.py`. Memory notes for the assistant are in the project memory
(`associativity-project.md`), which records every decision and finding in order.

## 3. Public-facing checklist (unfinished)

Decision taken: ship **Option 1** first (explicit colour components for a chosen theory);
**Option 2** (coefficients on named tensors valid for all N) later or as an alternative.

Done:
- [x] `Theory` object with a *computed* anomaly rule; `T.ope` returns every term of J J, J̃ J, E J,
      F J, M J, M̃ J, M̃ M at a given loop order in the paper's normalisation; CLI; tests; README.
- [x] sl(N) with fundamental flavours; so(n) with vectors; sp(N) with fundamentals.

To do:
- [x] **Two-loop compatibility of the new families** (`research/checks/validate_family_two_loop.py`,
      `research/engine/log_validate_two_loop.txt`): at t = (2,1), r = (1,2) the two lowering directions
      agree for Sp(2) + 12 fundamentals, SU(4) + 4 flavours, SO(8) (axion only) and SU(3), and
      disagree in 6 of 6 blocks for every control (wrong matter content, or doubled axion
      coupling). This confirms the computed anomaly rule in each family. SO(8) took 4.5 hours.
      Still to do: set `tested` from this, add a (fast) regression test, and note that it is a
      compatibility check on sampled colour pairs, not a full Jacobi solve. The same test at label
      total (2,2) is blind to the anomaly — do not rely on it.
- [x] **Anomaly rule confirmed by the user (2026-11-30).** Computed exactly:
      Tr_adj X⁴ = α Tr_def X⁴ + β K², with α = 2N (sl(N≥4)), n − 8 (so(n)), 2N + 8 (sp(N)); so
      N_f = N flavours, n − 8 vectors, 2N + 8 fundamentals. The user's own result agrees:
      N_f = D⁽⁴⁾(Ad)/D⁽⁴⁾(F) = N − 8 (so(N)), 2N + 8 (sp(N)), λ² = 3 in both. The earlier pasted
      table (n − 2, 2N + 2) was the quadratic ratio D⁽²⁾(Ad)/D⁽²⁾(F) = C_A, not the flavour count.
      `Theory.tested` now marks the theories that passed the two-loop compatibility check.
- [ ] Exceptional algebras (one-dimensional quartic invariants: axion alone, any matter) and
      other representations (spinors, adjoint, several irreps; Okubo's K(R), D⁽⁴⁾(R)).
- [ ] Matter scalars a∗, d∗, e∗, h∗ as direct `api` functions (they are inside `T.ope` already).
- [ ] Speed at larger N and loop order (pure Python; the pure-J̃ terms of J J are the slow part).
- [x] **Option 2 ported (2026-11-30)**: `assoc/kpq.py` re-implements the scalar formulas of
      `research/analytic work/bc_all_orders_scalar_solution_source.zip` on our f and corrected j (equal to the
      original evaluator on every scalar at 198 label points, m ≤ 4, both soft choices). `api.kpq`,
      `python -m assoc kpq`, `Theory.scalars`, `Theory.poles(route=...)`, `g.ptensor`, `g.qtensor`;
      `Theory` now defaults to `route='formula'` (T.ope identical on both routes where compared;
      sl(3) three-loop T.ope: 0.1 s vs 130 s). `tests/test_kpq.py`. The K scalars reproduce the
      fitted two-loop `api.c` (1688 values) and `data/c_table.json` at two and three loops (906
      entries) exactly, so the chain part of c now has a derived all-order formula.
      Still open here: speed beyond ~6 loops (see 5e; the diagram count grows ~10× per loop), a
      simplified closed form of the weights, so/sp options in the CLI `ope` command.
- [ ] Packaging: name, licence, `pyproject.toml`, git repository (the user said to do git "later
      after more progress"), examples, citation.
- [ ] Separate the public package from research material; add `research/checks/README.md` entries for the
      newer scripts; main guards on check scripts; retire or rewrite `research/archive/REVIEW_BRIEF.md` and the old
      review zip (both predate the covariance findings).
- [ ] Mathematica notebook for readers (wanted from the start; `wolframscript` is installed).

## 4. Broader open work

- **Proof status.** The formula reference (Section 7) states a conditional theorem: given the
  known-sector identities (f, matter, corrected i, j; conjectural at all orders where not proved),
  the collected b_λ, c_λ satisfy associativity for every third-current label. Its derivation is in
  the longer notes, not in the repository. In code, `api.poles` is a necessary condition and the
  complete J J J identity is checked at the levels of §5f (through five loops in sl(2)).
- **g, h, k, l** beyond low order are tested only indirectly (consistency of the b, c solves).
- **Closed forms.** Settled as finite sums: Section 5 of the reference gives b_λ and c_λ at every
  loop order (benchmarked, ported as `assoc/kpq.py`). Still open: simpler closed forms of the
  product word weights, and of f itself beyond the path sum (2.10).
- **b/d and c/e split.** Only the totals are intrinsic (the reference assigns no separate values
  and does not claim d = e = 0). The matter scans separate a ν-part and a
  λ̂²-part empirically; the analytic notes argue a formal split fails when the axion source is
  switched off. Needs a definition before any claim about d, e separately.
- **Fibre SL(2) on E, F** is assumed linear; the quantum law is not derived.
- **Five loops and beyond** at the minimal level (tests of the analytic m = 5, 7 tensors) and
  non-minimal three-loop tables are now cheap with `api.poles` but not run.
- **sl(3) at three loops beyond total (3,3)** with the engine was started and stopped (hours).
- **Paper revision.** The analytic notes propose replacement text for §3.2, B.3, B.4, B.6.

## 5. The `research/analytic work/` folder

| File | Content | Status here |
|---|---|---|
| `i_replacement_paper_notation.tex`, `i_all_orders_associativity.*` | corrected i, with proof | implemented (`coeffs.i_covariant`), checked m = 1,2,3 |
| `j_replacement_paper_notation.tex` (+ `j_repair.py` beside it) | corrected j | implemented (`coeffs.bj_covariant`), checked m = 1,2 |
| `bc_analytic_formulas_paper_notation.tex`, `associativity_bc_analytic_handoff.zip` | determining formula for c_λ; minimal tensors m = 2,3,4,5,7 | agrees with engine at 2, 3 loops (sl(3)) and m = 4 (sl(2) scan); ported as `assoc/determine.py` |
| `full_b_double_pole_source.zip` | direct transfer formula for b_λ | agrees with engine; ported; universal two-loop tensor in `api.b_lambda_minimal2` |
| `b_tensor_decomposition_and_chain_source.zip` | **not opened yet** | — |
| `bc_all_orders_scalar_solution_source.zip` | **new: explicit all-order scalar formulas for b_λ, c_λ on K, P, Q tensor families**; entry point `research/bc_scalar_coefficients.py: coefficients(m, t, r, ks)`; K family × ν, P and Q families × λ² | **benchmarked 2026-11-30 (`research/checks/benchmark_all_orders.py`, logs `research/engine/log_benchmark_all_orders_*.txt`): equals `Determiner.poles` on every operator coefficient of both poles in 101 of 101 cases** — sl(2) N_f = 0,2,3,8 at two and three loops and N_f = 0,3 at four loops (non-minimal labels included), sl(3) N_f = 0,3 at two loops, sl(3) at three loops and at four loops minimal (sampled colours), Sp(2)+12, SU(4)+4, SO(8) at two loops and Sp(2)+12 at three (sampled colours). 30 resonant P scalars covered; both soft choices agree; scaling any one K, P or Q scalar by 1.1 breaks it. Not yet ported. |

Their sl(3) basis order is E12, E21, E13, E31, E23, E32, H1, H2; ours is E12, E13, E21, E23, E31,
E32, H1, H2 (index map [0,2,1,4,3,5,6,7]). Their evaluators were read and scanned before being run
unchanged; extracted copies are not kept in the project.

## 5a. Consistency scan and closed-form hunt (2026-11-30, late)

- `research/checks/consistency_scan.py` (logs `research/engine/log_scan_*.txt`): all checks pass.
  Chain Ward identity at general labels (contact built as the quadratic-trace analogue of the
  product contact; its sources reproduce b_K and every gamma_i): 27 of 27 cases, m = 2..5 at 26
  label pairs incl. non-minimal, m = 6 minimal. P sector (resonant numerator zero, soft path =
  Ward quotient off resonance, both soft choices): 27 of 27, m = 2..6. Operator skew-symmetry and
  D+/D- covariance of the assembled poles: 80 of 80 (sl(2) N_f = 3 through five loops; sl(3)
  through five loops, Sp(2)+12 and SO(8) at three loops, sampled colours). Formula = recursion at
  five loops: sl(2) (5,0),(0,5) passes (71 s); two N_f = 3 five-loop cases may still have been
  running when this was written (see log_scan_rec5.txt).
- Closed form: the permutation sums in b_K, c_K do NOT collapse to a sum over descent counts (each
  permutation evaluates f at different arguments; the weights are Eulerian-idempotent coefficients,
  i.e. the canonical Lie projection of the wheel word). The productive route is fibre-SL(2)
  reduction: `research/checks/reduced_coefficients.py`. With all outputs but one equal to Jt[0,0] the
  invariant is unique (m contractions of t with r) and the scalar is a function of the degrees
  T, R only. Two loops: b_K and the derivative-on-k coefficients are rational functions of T, R
  (formulas in the script); the derivative-on-Jt[0] coefficient contains harmonic numbers H_R.
  So c has no purely rational closed form in the degrees. Next: general T for the harmonic one,
  three loops, and outputs with two non-trivial labels (several invariants; needs a basis choice).

## 5b. Packaging (2026-11-30, late)

Done: layout split (package `assoc/`, `tests/`, `examples/`, `data/` tables at the root; everything
else under `research/`: `checks/`, `engine/` (logs and caches, was `data/engine/`), `analytic work/`,
`archive/` (stale review brief, old bundles, audit report), the paper PDF, this file);
`pyproject.toml` (name `assoc`, version 0.1.0, MIT, console script `assoc`), `LICENSE`,
`CITATION.cff`, `.gitignore`, two examples, README install/citing sections. `pip install .` into a
fresh venv works; CLI and examples run from outside the project. Local git repository on branch
`main`, no remote. Not in git (ignored, kept on disk): `research/archive/`, `research/analytic work/`,
the paper PDF, `*.pkl` caches. Run research scripts as `PYTHONPATH=. python3 research/checks/<name>.py`.
Open: whether the analytic notes go into the repository (README and docstrings point to them);
author list / copyright holder (currently N. M. Paquette only); a remote; main guards on check
scripts; Mathematica notebook; so/sp in the CLI `ope` command.

## 5c. Open-index OPE output (2026-11-30, late)

`assoc/symbolic.py` + `python -m assoc terms m "X[t] Y[r]"`: every m-loop term of J J, Jt J, E J, F J
as coefficient x named tensor (K, P_p, Q_p, J, G) x operator, theory-independent (nu, lam^2 symbolic
or substituted via --theory / --nu --lam2). `contract(terms, T, a, b)` reproduces `T.ope` term by
term (tests/test_symbolic.py: 6403 terms incl. matter a_*). Not covered: M J, Mt J, Mt M pairs; tree
level of J J.

## 5d. Fast chain scalars (2026-11-30, late)

`research/analytic work/C_CLOSED_FORM_AGENT_PACKAGE.zip` (same K/P/Q formulas; its P, Q values are -3
times ours because it strips lam-hat^2 u^(m-1)): ported its closed factorial marked weight and its
one-pass chain evaluation as `kpq._closed_weights`, `kpq._chain_core`; `b_K`, `c_K` now use them.
The old term-by-term code stays as `_b_K_reference`, `_chain_marked_reference` (cross-check in
tests/test_kpq.py: 29,367 local weights for L <= 6 checked once, L <= 5 in the suite). Chain alone:
five loops 5x faster, minimal level at seven loops 0.3 s and eight loops 2.8 s. The P/Q sectors are
unchanged and are now the whole cost. Its `reference/bc_paper_editor.tex` is draft paper text for
b, c; `reference/bc_compatibility_proofs.tex` has partial proofs and the list of open identities.

## 5e. Fast P/Q sectors (2026-12-01)

`kpq._tables(m)` builds, in one pass over the signed colour words of every f^(n) f^(m-n) diagram,
the integer weights of that diagram in every forest the P and Q scalars use (contact forests and
all Z-gap forests; label independent, sparse: about a quarter non-zero). `kpq._diagram_vector`
holds the diagram values at one label set as integers over a common denominator (values cached by
actual labels, so permuted label sets share them), and `_source`, `_contact` are integer dot
products. The term-by-term definitions stay as `_source_reference`, `_contact_reference`
(`_source_weight`, `_contact_weight`). The resonant soft path keeps its formula but iterates only
over the non-zero weights (`_soft_weights`). Checked: all 30,816 weights at m <= 4 equal the old
ones, 432 forest sums at m = 2..4 equal, full `coefficients` equal at three five-loop label sets.
Timing: five loops 0.6 s once then 0.05-0.4 s per label set (was 6 s, then 2 s); six loops 13.5 s
once (185 MB) then 0.7-2 s per label set (not practical before). What is left at six loops is
split between the resonant soft path and filling the diagram vectors for the m relocated label
sets of the simple pole (these are permutations of one vector; not exploited). Tables could be
cached on disk; not done. A closed form of the weights (as found for the chain) is not known.

## 5f. Sufficiency check (2026-12-05)

`research/checks/sufficiency.py` puts the K/P/Q values of b and c into the OPE table at every
order 2..m (`Theory._det.P(m + 1)`) and evaluates the complete J J J Jacobi identity, all
components (p, q), all orders <= m, for every label triple t + r + s = T (one ordering,
t <= r <= s; `--all-orderings` for the rest). The formulas were derived from the (1,1) and (1,2)
components with one unit label, so everything else here is a test. b and c enter no other Jacobi
triple. Result: no non-zero coefficient anywhere.

| Theory | loops | label totals T | colours |
|---|---|---|---|
| SU(2), axion only | 2 | (2,2) (2,3) (3,3) (4,4) (4,5) (5,5) | all |
| | 3 | (3,3) (3,4) (4,4) (4,5) (5,5) (5,6) (6,6) | all |
| | 4 | (4,4) (4,5) (5,5) (5,6) (6,6) | all |
| | 5 | (5,5) (5,6) | all |
| SU(2), N_f = 3 (+ axion) | 2, 3 | (3,3) (4,4) (4,5) | all |
| | 4 | (4,4) (4,5) (5,5) | all |
| SU(2), N_f = 8 (no axion) | 2, 3 | (3,3) (4,4) (4,5) | all |
| | 4 | (4,4) (4,5) (5,5) | all |
| SU(3), axion only | 2 | (3,3) (3,4) (4,4) | 40 sampled per label triple |
| | 3 | (3,3) (3,4) (4,4) (4,5) | 40 sampled |
| | 4 | (4,4) (4,5) | 20 sampled |
| SU(3), N_f = 3 (+ axion) | 2, 3 | (3,3) (3,4) (4,4) | 40 sampled |
| | 4 | (4,4) (4,5) | 20 sampled |
| Sp(2) + 12, SU(4) + 4, SO(8) | 2, 3 | (3,3) (3,4) | 12 sampled |

Negative controls (`--break K|P|Q` scales one sector of the order-m formula by 11/10): 7,000 to
81,000 non-zero coefficients, all at order m, in SU(2) (N_f = 0, 3, 8) at three and four loops,
SU(3) at three loops, and the P sector of the three other families. The K control passes in
SU(3) with N_f = 3, as it must: C_A - T(R) = 0 there, so the K sector is absent. (The control
has to patch `kpq._coefficients`, which `operators` calls; patching `coefficients` does nothing.)

Limits: sampled colours outside SU(2); one label ordering; the top label totals at four and
five loops are the first one or two levels where the order-m poles appear. Not a proof. Logs:
`research/engine/log_sufficiency_*.txt`. Longest runs: SU(3) N_f = 3, four loops, (4,5): 55 min;
SU(2) four loops (6,6): 42 min.

## 5g. Formula reference (2026-12-06)

`docs/coefficients/` holds the user's formula reference (PDF, self-contained LaTeX, README with
the equation index): every coefficient in the paper's notation, with u^m inside the coefficients
and λ̂² extracted from the product scalars. The user maintains it; it is the best current analytic
statement and is linked from the top of the main README. `research/checks/reference_formulas.py`
transcribes its formulas independently and compares them with the package: the path sum (2.10)
for f, i (4.2), j (4.4)–(4.5) with physical f only, the short b₂,₀ formula (5.5) against the Q₀
scalar at m = 2..4, and all 38 numbers of its Section 6; everything agrees. Conversion:
reference product scalars (units u^(m−1), multiplying λ̂²) = −3 × the package's P, Q scalars
(units u^m, multiplying λ²). The remaining Section 5 formulas are what `assoc/kpq.py` implements
(equation map in its docstring). Not in the package: the path-sum form of f (the code uses the
equivalent memoised recursion) and (5.5) (the code uses the general b₂,ₚ formula).

**Revision 2 (same day).** Sections 5.3 and 5.5 were rewritten: the sums over insertion positions
of Z are done in closed form, leaving two weights per contraction, ω (5.6, factorials of descent
counts) and ρ (5.7, descent counts and two position comparisons); the contact is β(y) − β(x); the
resonant b₁,ₚ path has at most m − p − 1 loop-lowering steps, with the unit-weight translations
summed. Equation numbers above are revision 2's. `research/checks/reference_products.py`
transcribes all of it independently of `kpq.py` and compares with `api.kpq` (counts in its output;
all equal at two, three and four loops, including the PDF's exceptional example
b₁,₂⁽⁴⁾ = u³/600). **Ported the same day.** `kpq._tables` now holds, for each paired contraction (n, a, d, π) and
each forest, the integer numerators of Σ sign·ω (contact, dotted with the β(y) − β(x)-weighted
diagram values) and of Σ sign·ω·ρ(α) for each chain and α (prefix sums of insertion gaps);
`_gaps` returns differences of prefixes, so `_p_direct`, `_p_marked`, `_q_marked`, `q_Q` are
unchanged. Relation to the old quantities: prefix of gap sources = (−1)^m/3 · Σ sign ω ρ(α) · ff,
contact = (−1)^m/3 · Σ sign ω (β(y) − β(x)) ff. Checked: 304 label points at m = 2..6 (both
lowering choices) identical to the pre-port code; `tests/test_kpq.py` compares every gap source
and contact with the term-by-term `_source_reference`, `_contact_reference`. Six loops: tables
9 s and 40 MB (was 13.5 s, 185 MB), 0.6–1.5 s per label set. The resonant path (`_p_word`,
`_forcing`, `_transitions`) was left as it was: it is the same finite sum as (5.11)–(5.13) with
equal states merged level by level; `consistency_scan.py` also uses it off resonance, where its
axion term is needed. Possible further gain there: for the placement D = A the two soft
orientations have equal weights (5.11).

## 6. Suggested next steps, in order

1. Set `Theory.tested` from the two-loop compatibility results (all four theories passed, all
   controls failed) and add a fast regression test at t = (2,1), r = (1,2) (Sp(2) or SU(3)).
   (Steps 2 and 3 below are done: benchmark passed 101/101, port is `assoc/kpq.py`.)
2. Open `bc_all_orders_scalar_solution_source.zip` and `b_tensor_decomposition_and_chain_source.zip`;
   benchmark the scalar formulas against `data/c_table.json`, `api.poles` (sl(2) with N_f, sl(3),
   Sp(2), SU(4)) at two, three and four loops, including non-minimal labels.
3. If they pass, port them as Option 2 (`api` scalars on K, P, Q) and use them to speed up
   `Theory.ope`.
4. Resolve the anomaly-rule question with the user; then exceptional algebras / other irreps.
5. Packaging and clean-up; git when the user says so.

## 7. Pitfalls learned the hard way

- Check that a test reaches the loop order and the sector it claims (labels too small ⇒ vacuous;
  a compatibility test at total (2,2) cannot see the anomaly). Use negative controls.
- A fit on low label totals may not pin the weights; validate on totals outside the fit.
- Compare tensors at operator level: tensor bases are redundant on commuting J̃'s, and scalar
  representatives differ by terms that cancel after collection.
- Different sl(3) basis orderings between codebases.
- The engine drops products of two unknowns: lower-order b, c must be supplied as known.
- Long sl(3) engine runs take hours in pure Python; prefer `api.poles`, sampled colours, su(2),
  or sl(2) with matter.
- Background jobs slow the test suite (it is ~22 s when nothing else runs).
