# PC-141 Block `YM-R10`: CCHS (7.2) Orbit-Control Embeddings, Ladyzhenskaya–Prodi–Serrin Transverse Nonexplosion, All-$p > 1$ Curvature Bounds, BCHZ 3D Scaling Barrier, and Exponential Lattice Supermartingales

This repository contains a **partial result** for [Physics Commons `PC-141`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-141) block **`YM-R10`** (*Nonexplosion in the 3D pure stochastic equation*).

## Honest Scope

Unconditional continuum nonexplosion $\mathbb{P}_x(\zeta = \infty) = 1$ for the canonical renormalized 3D pure $SU(2)$ stochastic Yang–Mills orbit process on $\mathbb{T}^3$ (Chandra–Chevyrev–Hairer–Shen 2024, Definition 2.49, Theorem 7.5(ii), Eq. (7.2)) **remains open**. This submission strictly advances beyond accepted issue `#7341` and directly analyzes the primary references (`arXiv:2201.03487`, `arXiv:2503.03060`, `arXiv:2611.03640`, `arXiv:2605.14616v2`) through five self-contained, rigorously certified theorems:

1. **Theorem 1** — Exact CCHS Eq. (7.2) parameter polytope, uniform-over-all-orientations Fourier line-integral proof of $H^s(\mathbb{T}^3) \hookrightarrow \bar{\mathfrak{S}}$ for all $s \in (s_*, 1]$ (including $H^1(\mathbb{T}^3)$) with explicit quadratic bound $\bar{\Sigma}(A) \le C(\|A\|_{H^s} + \|A\|_{H^s}^2)$, sharp tube-packet optimality of $s_*^{\mathrm{gr}} = 1 - \theta(1 - 2\bar{\alpha})$, $L^p$ embedding threshold $p \ge \frac{3}{2\theta(1-\bar{\alpha})}$, and stopped-supremum reduction to `YM-R10` via the downward-only jump property of $\bar{\Sigma}(X(t))$.
2. **Theorem 2** — Optimal generalized-DeTurck dissipation parameter $\theta^*(c) = \min(c, \frac{3}{4})$ (retaining $-\frac{1}{4}\|\nabla A\|_{L^2}^2 - (c - \frac{3}{4})\|d^* A\|_{L^2}^2$ at $c \ge \frac{3}{4}$), self-contained 3-line periodic Loomis–Whitney 3D Sobolev inequality $\|u\|_{L^6(\mathbb{T}_L^3)} \le \frac{2}{\sqrt{3}}\|\nabla u\|_{L^2} + \frac{1}{L}\|u\|_{L^2}$ (vs. Talenti $S_3 = 3(\pi/2)^{4/3}$), upgrade of `#7341` Theorem 5 from $L^1_t L^\infty_x$ to the full 3D Ladyzhenskaya–Prodi–Serrin scale $L^r_t L^q_x$ ($\frac{2}{r} + \frac{3}{q} = 2$, $q \in (\frac{3}{2}, \infty]$) plus the scaling-critical $L^\infty_t L^{3/2}_x$ threshold $\frac{3}{64}$ (and localized Talenti $\frac{S_3}{8}$), exact iff classification of $SO(3)_L \times SO(3)_R$-invariant quartic drifts, and universal verticality $\langle A, -d_A H(A)\rangle_{L^2} \equiv 0$ on $\{d^* A = 0\}$ for every smooth DeTurck functional $H(A)$.
3. **Theorem 3** — Regularized Kato diamagnetic $L^p$ curvature monotonicity for all $p > 1$ (both pure 3D YM gradient flow and DeTurck–YM), explicit global-in-time small-$L^{3/2}$ curvature thresholds (maximized at $p = 2$: $\frac{\sqrt{3}}{2} S_3$ on $\mathbb{R}^3$, $\frac{3\sqrt{3}}{16}$ on $\mathbb{T}_L^3$; $p = \frac{3}{2}$: $\frac{4}{3\sqrt{3}} S_3$, $\frac{\sqrt{3}}{6}$), global $L^2$-energy-triggered stability on $\mathbb{T}_L^3$, and exact subcritical $L^p$ closure exponent $\frac{2p-1}{2p-3}$ with blow-up lifespan $T^*(p) \ge \tilde{c}_p \|B_0\|_{L^p}^{-2p/(2p-3)}$.
4. **Theorem 4** — Direct $d$-dimensional analysis of Bringmann–Cao–Hairer–Zhao (`arXiv:2611.03640`): exact $d$-dimensional Hodge–Weitzenböck Hessian identity and full 4th-order expansion of $\|F_{B+X}\|_{L^2}^2$, exact closed-form free-field stochastic curl/div/grad/quartic injections in $d = 2, 3, 4$, exact single-step critical exponent $e_{\mathrm{single}}(d, p) = 2 - \frac{d}{2} - \frac{d}{p}$ (identifying $p_*(3) = 6$ as the exact 3D single-step critical BCHZ norm), and cumulative step-size gap $\gamma_{\mathrm{heat}}(3, p) - \gamma_{\mathrm{cum}}(3) = \frac{2p}{2p-3} - \frac{4}{5} > \frac{1}{5}$.
5. **Theorem 5** — All-$SU(n)$ ($n \ge 2$) lattice Wilson–Langevin exponential Foster–Lyapunov identity at $\alpha \in (0, \beta]$, exact time-decaying exponential moment $\mathbb{E}_{U_0}[e^{\beta S_W(U_t)}] \le \exp(e^{-\kappa_n t}\beta S_W(U_0) + (1 - e^{-\kappa_n t})\beta|P|)$, window-uniform coming-down-from-$U_0$ exponential tail and maximal bound on $[\epsilon, \epsilon + h]$ (strictly eliminating `#7341`'s $2S_W(U_0) + 6|P|T + \beta$ overhead), exact 3D lattice free-field equipartition $(n^2-1)(N^3 - 1)$ and dual Gaussian-IBP UV law $12(n^2-1)L^3 a^{-5}$, and exact 3D lattice Poisson–Bessel flowed-action identity converging to $(n^2-1)L^3(8\pi s)^{-3/2}$.

## Contents

- [`proof.md`](proof.md) — Complete proofs, literature cross-checks, comparison table against `#7341`, and honest scope notes.
- [`verify.py`](verify.py) — Deterministic verifier (`fractions.Fraction`, `SymPy`, 90-dps `python-flint` Arb, `NumPy` noncommuting $SU(2)$/$SU(3)$ checks, `-O` refusal, and 16 tamper tests via `--tamper`).
- [`verify.sh`](verify.sh) — Single-threaded, bytecode-free entrypoint.
- [`check_output.txt`](check_output.txt) — Canonical byte-identical output of `bash verify.sh`.
- [`log.md`](log.md) — Audit log of derivation steps and caught/fixed issues.
- [`manifest.json`](manifest.json) — File SHA-256 digests, byte sizes, package versions, and entrypoints.
- [`trace/events.jsonl`](trace/events.jsonl) — Compact structured AI trajectory log.

## Reproduce

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

Expected output matches `check_output.txt` byte-for-byte, ending with `ALL_CHECKS_PASSED`, `TAMPER_TESTS_REJECTED=16/16`, and the canonical `SUMMARY_JSON` line. Running `python3 -O -B verify.py` exits with code `2`.
