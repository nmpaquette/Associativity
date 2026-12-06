# Research scripts

Run any of these from the project root: `PYTHONPATH=. python3 research/checks/<name>.py`.
They are scripts, not modules: most execute on import. The maintained regression tests are
in `tests/`.

## Current (corrected i, covariant scheme)

| Script | What it shows |
|---|---|
| `engine_tree.py`, `engine_one_loop.py` | tree level and one loop: all triples associative; one-loop b, c of the paper |
| `engine_matter.py` | matter sector, one loop; colour factor 2h∨ − T(R) |
| `sl2_covariance.py` | which printed coefficients respect fibre SL(2) |
| `covariant_one_loop.py` | one loop with i free and covariance imposed |
| `covariant_two_loop.py`, `covariant_report.py` | two loops with only covariant terms (flags `jfree`, `icov`); operator-level report |
| `corrected_i.py`, `corrected_i_three_loop.py` | tests of the corrected i at m = 1, 2, 3 |
| `consistency_scan.py` | higher-loop scan of the identities the all-orders note leaves unproved (chain Ward identity, resonant P, soft choices) plus operator skew-symmetry, covariance and formula = recursion; logs `research/engine/log_scan_*.txt` |
| `reduced_coefficients.py` | fibre-SL(2)-reduced chain scalars: two-loop closed forms in the degrees (rational, and one with harmonic numbers) |
| `benchmark_all_orders.py` | the all-order scalar formulas for b_λ, c_λ on K, P, Q (`research/analytic work/bc_all_orders_scalar_solution_source.zip`, unzipped to `$ALLORDERS`) against the direct recursion, operator by operator, for any `Theory` |
| `reference_formulas.py` | the formula reference `docs/coefficients/` against the package: f path sum (2.10), i (4.2), j (4.4)–(4.5), short b₂,₀ (5.5), and every number of its Section 6 |
| `reference_products.py` | the product formulas of the reference, revision 2, transcribed independently: b₂,ₚ (5.8), b₁,ₚ (5.10), exceptional b₁,ₚ (5.11)–(5.13), c₁,ₚ;ₛ (5.17), c₂,ₚ;ₛ (5.19)–(5.20), against `api.kpq` at two to four loops |
| `sufficiency.py` | the K/P/Q values of b, c satisfy the complete J J J Jacobi identity (all components, all orders) through 5 loops in sl(2), 4 in sl(3), 3 in Sp(2), SU(4), SO(8); controls with one sector scaled fail |

## Paper audit (appendix formulas as printed)

| Script | What it shows |
|---|---|
| `appendix_audit.py` | line-by-line numerical check of appendices B and C |
| `conventions.py` | the chain tensor (3.14), tree level, the B.3.1 scalar equation |
| `b40_literal.py`, `b44_literal.py` | (B.40) and (B.44) coded literally; they differ in the j-terms |
| `engine_vs_hand.py` | the engine agrees with the hand-derived system with the (B.44) sign |
| `edge_labels.py`, `ejj.py`, `_ejj.py` | E J J associativity; edge labels of E need the continued f |
| `jtilde_jj.py`, `f_content_jjj.py` | J̃ J J and the F-sector of J J J at tensor level |
| `two_loop.py`, `three_loop_b.py` | hand-derived two- and three-loop systems against (B.41), (B.42) and b |

## Historical (printed i and j held fixed)

These document how the non-covariance of the printed i and j was found. They are pinned to
the printed i (`PRINTED = {'i': 'paper'}`) so their numbers still reproduce; their conclusions
about a double pole in J[0] J[2,2] are superseded by the covariant scheme.

| Script | What it showed |
|---|---|
| `engine_loop.py`, `engine_two_loop.py` | two-loop J J J inconsistent with J[0] tree-level in the printed basis |
| `engine_matter_two_loop.py` | the obstruction is absent with matter only (no axion) |
| `soft_invariant.py` | the J[0] J[2,2] double pole is exactly proportional to λ̂² |
| `soft_sl3.py`, `compare_handoff.py` | sl(3) fixes ρ = −2/3, σ = 1/12; comparison with an external two-loop fit |
| `sl3_basis.py`, `sl3_soft.py`, `sl3_two_loop.py` | earlier fits with the hand-derived system |
