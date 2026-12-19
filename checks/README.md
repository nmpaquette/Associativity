# Check scripts

These are the scripts behind the statements in [`docs/status.md`](../docs/status.md). Run any
of them from the project root:

```sh
PYTHONPATH=. python3 checks/<name>.py
```

Each script's docstring gives its arguments. They are scripts, not modules: most run on import.
The quick regression tests are in `tests/`; logs of the long runs are in `checks/logs/`. Scripts that take a cache directory (`three_loop.py`, `four_loop.py`, `determine_validate.py`) store solved systems there as `.pkl` files, which are not tracked; `checks/cache/` is the conventional place.

## The formulas against the reference

| Script | What it does |
|---|---|
| `reference_formulas.py` | transcribes the reference's formulas independently of the package and compares: f path sum (2.10), i (4.2), j (4.4)–(4.5), single-chain b (5.4) and c_s (5.10)–(5.11), short b₂,₀ (5.5), and every number of Section 6 |
| `reference_products.py` | the same for the product families: the weights ω (5.6) and ρ (5.7), b₂,ₚ (5.8), b₁,ₚ (5.9), c₁,ₚ;ₛ and c₂,ₚ;ₛ (5.13)–(5.16); optional argument: highest loop order (default 4) |

## Associativity of the complete J J poles

| Script | What it does |
|---|---|
| `sufficiency.py` | puts the K, P, Q values of b, c into the OPE table and evaluates the complete J J J Jacobi identity, every pole component through the specified loop order for each triple tested; `--break K\|P\|Q` is the negative control; `--cache-limit` bounds the memory (a few GB by default). Theories: `sl:3`, `sl:2:8`, `so:8`, `sp:2:12`, and `sl:4:asym` for SU(4) with 8 flavours and one antisymmetric flavour |
| `consistency_scan.py` | identities behind the formulas at chosen loop orders and labels: chain Ward identity, operator skew-symmetry, fibre-SL(2) covariance, formula = recursion |
| `determine_validate.py` | the direct recursion (`assoc/determine.py`) against exact solutions of the complete J J J + covariance systems |
| `su4_marked_c.py` | four-loop negative controls for `sl:4:asym` on one triple at each of the totals (4,4) and (4,5), and a test that each of the four marked c's is seen separately: for J_E41[0,1], J_E13[2,2], J_E32[2,2], rescaling one marked c changes the coefficient of exactly one of four chosen operators |
| `su6_sixth_order_traces.py` | self-contained four-loop check that builds its own representations: SU(6) with 8 flavours and one antisymmetric flavour, where λ = 0 (the family `Theory(N, matter='asym')`). Evaluates the double contractions and the normal-ordering term of paper eqs. (B.61), (B.62) with the actual sixth-order traces, using only f, and compares with the single-chain b, c on the same colours |
| `validate_family.py`, `validate_family_two_loop.py` | Sp, SO and SU(N ≥ 4): one-loop associativity on sampled colours; two-loop compatibility with controls that fail for anomalous matter content |

## The engine, order by order

| Script | What it does |
|---|---|
| `engine_tree.py` | tree level: Jacobi identities for all triples |
| `engine_one_loop.py` | one loop: all triples with at least two J's; solves for b, c and compares with the closed one-loop values |
| `engine_matter.py` | matter sector at one loop; the colour factor 2h∨ − T(R) |
| `two_loop_solve.py` | worked example of solving for unknown coefficients: two-loop b, c (and optionally i, j) from associativity and covariance |
| `three_loop.py`, `four_loop.py` | the same at three loops, and at four loops at label total (4,4) |

## Dependence on the matter content, and closed forms

| Script | What it does |
|---|---|
| `matter_scan.py` | two and three loops in sl(2) with N_f flavours: chains scale with ν, everything else with λ² |
| `four_loop_matter_scan.py` | the same at four loops, label total (4,4), from the direct recursion |
| `reduced_coefficients.py` | chain scalars with all outputs but one equal to J̃[0]: closed forms in the degrees at two loops (rational, and one with harmonic numbers) |
