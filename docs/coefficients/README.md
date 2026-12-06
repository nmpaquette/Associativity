# Closed-form OPE coefficients

**Companion formula reference for Fernández–Paquette, [arXiv:2412.17168](https://arxiv.org/abs/2412.17168).**  
Reference revision 2 — 6 December 2026.

This reference collects the gauge kernel $f$, the corrected canonical $i,j$, all tensor families of the total $b_\lambda,c_\lambda$, and the remaining known coefficients expressed through $f$. It retains the paper's component modes, ordered color tensors, invariant forms, pole factors, and hatted axion coupling. Every auxiliary sum and boundary prescription needed to evaluate the formulas is included.

- **[Read the formula reference (PDF)](closed_form_coefficients_reference.pdf)** — 23 pages, with a clickable formula index and PDF bookmarks.
- **[Edit the self-contained LaTeX source](closed_form_coefficients_reference.tex)** — no external input files or custom style files.

The PDF is the maintained mathematical reference. This README provides navigation and the essential evaluation conventions; keeping the long formulas in one source avoids competing copies.

## Formula index

Equation and page numbers below refer to the companion PDF, not the paper. A concordance with the paper appears on pages 22–23. When consulting v2, its printed page numbers are two less than the PDF viewer's page numbers.

| Coefficient or convention | Reference equations | PDF pages |
| --- | --- | --- |
| Modes, tensor conventions, support, external OPE factors | Section 1 | 2–3 |
| Gauge tree and one-loop kernel | (2.3)–(2.5) | 4 |
| Finite all-loop expression for $f^{(m)}$ | (2.7)–(2.10) | 4–5 |
| $a,g,h_1,h_2,k,l$ | (3.2)–(3.7) | 6 |
| Ordinary matter $a^*,d^*,e^*,h^*$ | (3.11)–(3.14), with tree conventions (3.8)–(3.10) | 6–7 |
| Corrected $i^{(m)}$ | (4.1)–(4.2) | 8 |
| Corrected $j^{(m)}$ and degree-one boundary | (4.3)–(4.5) | 9 |
| Full tensor decomposition of $b_\lambda^{(m)}$ | (5.2) | 10 |
| Single-chain scalar $b^{(m)}$ | (5.3)–(5.4) | 11 |
| Short direct formula for $b_{2,0}^{(m)}$ | (5.5) | 12 |
| Two numerical weights $\omega,\rho$ and a worked three-loop summand | (5.6)–(5.7) | 13 |
| Every $b_{2,p}^{(m)}$ | (5.8) | 14 |
| $b_{1,p}^{(m)}$ when $\Delta_p\ne0$ | (5.9)–(5.10) | 14 |
| $b_{1,p}^{(m)}$ when $\Delta_p=0$ | (5.11)–(5.13) | 15–16 |
| Every derivative mark of the single-chain $c_s^{(m)}$ | (5.14)–(5.15) | 17 |
| Product tensors and all $c_{1,p;s}^{(m)},c_{2,p;s}^{(m)}$ | (5.16)–(5.21) | 17–20 |
| Full $c_\lambda^{(m)}$ with the first output differentiated | (5.22)–(5.23) | 20 |
| Evaluation order and scalar/tensor checks | Section 6 | 21–22 |
| Mathematical scope and paper concordance | Section 7 | 22–23 |

## What changed in revision 2

Section 5.3 now begins with the short $b_{2,0}$ formula. The regular product coefficients are direct sums of $f^{(n)}f^{(m-n)}$ with only two shared rational weights: $\omega$ is a factorial expression in descent counts, and $\rho$ consists of descent counts and two position comparisons. A worked three-loop term shows how to read them.

The insertion-position sums have been evaluated exactly. The separate $e_U,R_{U|V},r_{U|V},a_{U|V}$ definitions and inserted lists $U_h,V_h$ have been eliminated. Pairing the two contraction orientations also reduces the full conformal contact to the explicit factor $\beta(y)-\beta(x)$ in the direct sum. Every outer and inner $f$ argument is displayed.

Section 5.5 uses these same two weights. All $c_{2,p;s}$ are direct $ff$ sums; no substitution of a separate $b_{2,p}$ expression is needed. The $c_{1,p;s}$ formula retains the evaluated $b_{1,p}$ where required, so it continues to apply on the exceptional locus.

For exceptional $b_{1,p}$, the unit-weight translations have been summed explicitly. The remaining path has at most $m-p-1$ steps, each lowering the loop order. When $m-p=1$, there is no remaining path. The two soft orientations of its source also combine into one word and the common factorial weight. This is an exact rearrangement of the established answer; the zero of $\Delta_p$ is still treated by its explicit finite prescription.

## Essential conventions

### Physical normalization

Modes are the paper's pairs of nonnegative integers. Write $\mathbf1=(1,1)$ and $\beta(k)=k^1+k^2$. The pair $(n,n)$, sometimes denoted simply by $n$ in the paper, is written explicitly when this avoids confusion.

The physical gauge kernel already contains its loop factor:

$$
u=\frac{1}{16\pi^2},\qquad
f^{(m)}=u^m\,\overline f^{(m)}.
$$

Here the overline is only an explanation of loop stripping; it is not a new coefficient used in the PDF. **Do not multiply a physical $f^{(m)}$ by $u^m$ again.** No extra mode-factorial rescaling is made.

The paper's axion normalization is retained:

$$
\widehat\lambda_{\mathfrak g,R}
=\frac{\lambda_{\mathfrak g,R}}{(2\pi i)\sqrt{12}},
\qquad
\widehat\lambda_{\mathfrak g,R}^{\,2}
=-\frac{\lambda_{\mathfrak g,R}^{\,2}}{48\pi^2}.
$$

The single-chain $b,c$ scalars contain $u^m$. Their product-family scalars contain $u^{m-1}$ and multiply the displayed $\widehat\lambda_{\mathfrak g,R}^{\,2}$. The tables in Section 1 list the remaining external factors of $\hbar$, the pole, and the single axion coupling. Those factors are not silently absorbed into a scalar coefficient.

### Ordered outputs and color tensors

Parentheses specify scalar mode coefficients; square brackets with color indices specify full tensors. A Lie-algebra structure constant $f_{ab}{}^c$ is distinct from a scalar mode kernel $f^{(m)}_{(t,r)}$.

Treat output slots as distinct labels throughout every finite sum, including when two slots have equal modes. There is no additional $m!$ or repeated-mode factorial. For bosonic $\widetilde J$ outputs, collect equal normal products only after matching their modes, colors, and derivative marks. In the matter formulas retain the displayed $M,\widetilde M$ ordering and the paper's fixed tree-vertex orientation.

### Support and boundaries

For $f$ and the remaining ordinary families, the total output mode is $t+r-m\mathbf1$. For $i,j$ it is $t+r-(m+1)\mathbf1$. The total $b,c$ have $m$ outputs; the other families listed in the reference have $m+1$ outputs. Section 1 specifies which outputs are colorless or are matter fields.

Each shifted physical kernel is zero if a physical mode has a negative component, the output count is wrong, or conservation fails. Apply those guards before factorial evaluation. Auxiliary prefix labels and signed word weights are not physical modes. The tower has no $E[0,0]$. The degree-one $j$ boundary, the exceptional $b_1$ case $\Delta_p=0$, and the degree branches in $c$ are explicit prescriptions; no limit of a singular quotient is required.

### Total $b,c$ and the derivative mark

The reference gives the **collected** $b_\lambda,c_\lambda$ and includes their single-chain and both product tensor families. It does not assign a unique value to the original diagrammatic $b/d$ or $c/e$ split, and it does not infer $d=e=0$.

For $c$, the temporary label $s$ marks which output is differentiated; it is not the mode of a third input current. Retain that mark until the final relocation in (5.22)–(5.23), which restores the paper's differentiated-first-output convention. The conformal contact is included. Local total derivatives are retained.

## How the finite evaluation works

1. Check the modes and support. Use $f^{(0)}=-1$ on support and the factorial one-loop kernel in (2.4)–(2.5).
2. For $m\ge1$, evaluate (2.10): every path has exactly $m-1$ transitions and ends at a one-loop kernel, so each term contains exactly $m$ one-loop factors. This is a finite unrolling of the physical gauge recurrence. It does not require the separate Wigner-symbol phase conventions.
3. Evaluate the corrected $i,j$ and the remaining coefficient families from $f$ using Sections 3–4.
4. Evaluate the single-chain $b$ and both product families. The regular products use the two weights in (5.6)–(5.7). When $\Delta_p=0$, use the finite expression with at most $m-p-1$ loop-lowering steps in (5.13).
5. Evaluate every marked $c$ coefficient using the same two weights, including the full conformal contact, and perform the final derivative relocation once.
6. Assemble the displayed color tensors and external OPE factors, then collect the output normal products.

The corrected $i,j$ enter the associativity identities underlying the $b,c$ derivation. Their contributions have already been reduced to the known $f$ kernels in the final evaluation formulas. No linear system for unknown $b$ or $c$ remains to be solved at evaluation time.

## Scope and checks

The reference uses the paper's simple gauge algebras and self-dual matter representations with its symmetric invariant pairing, anomaly condition, and fixed trace normalization. The all-order $b,c$ compatibility result is **conditional on the full known-sector identities**: the gauge/$f$ identities, their one-current normal-product consequences, the specified ordinary-matter module and preservation identities, and the corrected $i,j$ identities. Subject to those inputs, it covers every physical third-current mode, including nonzero modes. Uniqueness concerns the collected OPE with the known sectors and one-loop normalization fixed; ordered arrays can retain coordinate redundancies. No general SDGR completion is asserted.

Section 6 provides tree signs, one-loop checks, all-order scalar checks, a complete two-loop tensor example, and a nonminimal two-loop check. The checks include the hatted coupling, product tensor structures, and the multiplicity from relocating derivative marks.

For this reference, the finite all-loop $f$ expression was checked in exact arithmetic on 215 supported cases at $m=1,2,3,4$, using both coordinate lowering orders: **430 exact agreements** with the established scalar evaluator. These checks validate transcription, signs, and normalization; they are not a new proof of the all-order known-sector input identities. The compiled reference was checked for resolved cross-references, embedded fonts, page bounds, and readable equations on all pages.

Revision 2 was additionally checked against the original exact evaluators: 212 regular-$b$ comparisons, 32 final marked-$c$ comparisons, 104 exceptional-source comparisons, and 104 regrouped-path comparisons passed. The insertion-prefix identity was proved by descent counting and independently verified on all anchored permutations for list lengths 2 through 7. A nonzero exceptional example included in the PDF is

$$
 \underset{((2,3),(3,2))}{\overset{(4)}{b_{1,2}}}\bigl(0,(1,0),0,(0,1)\bigr)
 =\frac{u^3}{600}.
$$

This check includes a nonzero contribution from a loop-lowering step. The scope and hatted normalization are unchanged.

## Build and maintenance

Place the PDF, TeX source, and this README together in the repository, for example under `docs/coefficients/`. Build with a standard LaTeX distribution providing `geometry`, `fontenc`, `lmodern`, `amsmath`, `amssymb`, `mathtools`, `microtype`, `longtable`, `booktabs`, `array`, `xcolor`, and `hyperref`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error closed_form_coefficients_reference.tex
pdflatex -interaction=nonstopmode -halt-on-error closed_form_coefficients_reference.tex
```

Maintain formulas in the TeX source, rebuild the PDF, and update this README's page/equation index if numbering changes. Record substantive mathematical changes separately from typography. Preserve the normalization, ordering, exceptional-case prescriptions, and scope statement whenever a formula is revised.

The reference is self-contained for evaluation. Its final section identifies the paper locations and the longer corrected axion, editor, and compatibility notes that contain the derivations; those notes are not build dependencies.

## In the code

The package `assoc` evaluates these formulas in exact rational arithmetic. Two conventions differ
from the reference and nothing else does:

- **Loop factors are stripped.** Every returned value is the coefficient divided by $u^m$.
- **Product scalars multiply $\lambda^2$, not $\widehat\lambda^{\,2}$.** Since
  $\widehat\lambda^{\,2}=-\lambda^2u/3$, a product scalar $X$ of the reference in units of
  $u^{m-1}$ appears in the code as $-X/3$.

| Reference | Code |
| --- | --- |
| $f^{(m)}$, (2.5), (2.10) | `api.f` (`assoc/fcoeff.py`; the recursion that (2.10) unrolls) |
| $a,g,h_1,h_2,k,l$, (3.2)–(3.7) | `api.a`, `api.g`, `api.h1`, `api.h2`, `api.k`, `api.l` |
| $a^*,d^*,e^*,h^*$, (3.11)–(3.14) | inside `Theory.ope` (`assoc/matter.py`) |
| $i^{(m)}$, (4.2) | `api.i` |
| $j^{(m)}$, (4.4)–(4.5) | `api.j` |
| $b$, $b_{1,p}$, $b_{2,p}$, (5.4), (5.8)–(5.13) | `api.kpq(...)['B']`: `'K'`, `'P'[p]`, `'Q'[p]` |
| $c_s$, $c_{1,p;s}$, $c_{2,p;s}$ at the relocated modes $\mathbf k^{[s]}$, i.e. the terms of (5.23) | `api.kpq(...)['C']`: `'K'[s]`, `'P'[p][s]`, `'Q'[p][s]` |
| $b_\lambda$, $c_\lambda$ contracted with a chosen theory's tensors | `Theory.poles`, `Theory.ope` |

`research/checks/reference_formulas.py` transcribes (2.10), (4.2), (4.4)–(4.5), the single-chain
(5.4) and (5.14)–(5.15), and (5.5) independently of the package and compares them with it, together
with every number in Section 6. `research/checks/reference_products.py` does the same for the
product formulas (5.6)–(5.13) and (5.16)–(5.21), at two to four loops.
`research/checks/sufficiency.py` checks the complete $JJJ$ Jacobi identity with the Section 5
values in the engine. The results of all three are in [`docs/status.md`](../status.md).
