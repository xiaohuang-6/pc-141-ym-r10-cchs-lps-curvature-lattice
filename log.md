# Work Log — PC-141 Block `YM-R10`

Chronological log of literature inspection, theorem derivations, caught errors/refinements, and verification checks for the `YM-R10` partial-result submission.

## 1. Live Spec & Prior Submission Audit
- Fetched live `YM-R10` specification from `https://openrsi.foundation/openrsi-physics/data/yangmills.json` (HTTP 200) and `YM-R4` / `YM-R5` dependency entries.
- Queried `OpenRSI-Foundation/physics-commons` (`--state all`) for `YM-R10`, `"Nonexplosion 3D pure stochastic"`, `"stochastic Yang-Mills"`, `"7.5 CCHS"`, and `"author:xiaohuang-6 YM-R10"`. Confirmed `xiaohuang-6` has no prior `YM-R10` submission, and found the single prior accepted submission `#7341` (`DavetheSlayer`, commit `dc129afeb917d4778b629edf5f4b32e46417387c`). Fetched `#7341`'s `proof.md`, `RESULTS.md`, `verify_certificate.py`, `check_output.txt`, and `log.md`.
- Downloaded and extracted all five OA arXiv LaTeX e-prints cited by `YM-R10`: `2201.03487` (CCHS 2024), `2202.13359` (Chevyrev 2022), `2503.03060` (CS 2026), `2605.14616v2` (Sevostyanov 2026), and `2611.03640` (BCHZ 2026). Verified directly:
  - CCHS torus convention $\mathbb{T}^3 = \mathbb{R}^3/\mathbb{Z}^3$, Definition 2.49 (`def:orbits`), Eq. (7.1) (`eq:flow_prop`), Eq. (7.2) (`eq:honest_blow_up`), Theorem 7.5(ii) (`thm:Markov_process`), and downward-only jumps of $\bar{\Sigma}(X(\varsigma_j)) \le \frac{1}{2}(\lim_{t\nearrow\varsigma_j}\bar{\Sigma}(X(t)) - 1)$.
  - CS 2026 Theorem 1.6 (`theo:main`, `eq:W_ell_F_s_A_diff`).
  - BCHZ 2026 general-$d$ Hessian identity (`prelim:lem-Hessian-identity`), curvature equation (`lemma:curvature-equation`), covariant monotonicity (`prop:monotonicity`), pointwise covariant heat kernel (`main:thm-pointwise-kernel`), and 2D global iteration scale (`T^{(1)}`, `T^{(2)}`).

## 2. Caught & Fixed Mathematical / Implementation Traps
1. **Constant in Theorem 1 line-integral bound (`3` $\to$ `5`):** When bounding $1 + (2\pi L y_1)^2$ via $(a+b)^2 \le 2a^2 + 2b^2$ with $|Ly_1 - n\cdot v| \le \sqrt{3}/8$, the constant term is $1 + 2\cdot\frac{3\pi^2}{16} = 1 + \frac{3\pi^2}{8} \approx 4.7011$, which requires `5` rather than `3` (certified in 90-dps Arb).
2. **Factor of 2 in Hodge–DeTurck cross-term:** Corrected an initial scratch factor $-\frac{3}{2}\sum\langle v, \partial A\rangle$ to $-3\sum\langle v, \partial A\rangle = -\frac{3}{2}\sum\langle v, u\rangle$, yielding exact optimal parameter $\theta^*(c) = \min(c, \frac{3}{4})$ and exact optimal ratio $\frac{1}{8}$ for $c \ge \frac{3}{4}$.
3. **Theorem 2(3) LPS & Theorem 3(3) factor precision:** Corrected the torus remainder coefficient from `4` to `8 L^{-2\gamma}` via $(a+b)^{2\gamma} \le 2(a^{2\gamma}+b^{2\gamma})$ for $2\gamma \in (0, 2]$, and corrected the surviving $\mathbb{T}_L^3$ $L^{3p}$ dissipation coefficient from $\frac{2(p-1)}{p}$ to $\frac{3(p-1)}{4p}$ after multiplying by $p$.
4. **Theorem 1(5) stopping-time jump subtlety:** Replaced a naive $m(X(\tau_S)) \ge S$ claim (unsafe for merely l.s.c. $m$) with $\tau_S = \inf\{t \ge \epsilon : \bar{\Sigma}(X(t)) \ge S\}$, exploiting CCHS's exact strictly-downward-jump inequality for $\bar{\Sigma}$ at every $\varsigma_j$ ($j \ge 2$).
5. **Theorem 5(3) 3D lattice zero-mode count & $SU(n)$ Hessian:** Caught that the 3 spatially constant modes $k = 0$ also lie in $\ker(d^* d)$ on $\Lambda_N = (\mathbb{Z}/N\mathbb{Z})^3$, correcting equipartition from $(n^2-1)(N^3 + \frac{1}{2})$ to $(n^2-1)(N^3 - 1)$ (verified via exact $N = 3$ matrix rank $52 = 2(27 - 1)$), and corrected $M = \frac{\beta}{4} d^* d$ ($SU(2)$ only) to $M = \frac{\beta}{2n} d^* d$ (all $SU(n)$), matching $\kappa_n \beta |P| = \frac{6(n^2-1)}{n}\beta N^3$ and UV drift $12(n^2-1)L^3 a^{-5}$.
6. **Theorem 1(3) tube-packet integer truncation:** Switched from `t = 1e-4, 2.5e-5` (where `floor(1/L) = 3` did not change) to exact dyadic geometry `M = 4, 8`, `th_tp = al_tp = 1/4`, `L = 1/M`, `t = M^(-4)`, yielding slopes `-0.0010` (theory `0`) and `-0.0754` (theory `-0.075`).
7. **`python-flint 0.9.0` API & ball-comparison traps:** Used `flint.arb(1)/20` instead of `arb(1, 20)`, `x.bessel_i(flint.arb(r*N))` argument order, and compared `float(abs(err.mid()) + err.rad())` instead of Arb overlapping-ball `>` (fixing an under-reported `0.00e+00` to the true rigorous ball upper bound `5.32e-87`).
8. **Exact Fraction check for Hadamard equality:** Added exact `Fraction` equality check at $B = -\frac{5}{2}I_3$ alongside the NumPy check (`1.82e-12` 1-ULP rounding at magnitude `8789`).
9. **Verifier code hygiene:** Replaced `sc.numerator` on a `float` with `Fraction`, replaced `np.sin/0` warning with `np.sinc`, and adjusted `rhs_def` magnitude threshold from `1.0` to `0.1` (actual `0.373`, residual `5.55e-17`).

## 3. Verification
- Double-run `PYTHONDONTWRITEBYTECODE=1 bash verify.sh` byte-identical to `check_output.txt` (`~1.4s` single-core), `ALL_CHECKS_PASSED`, `TAMPER_TESTS_REJECTED=16/16`.
- `python3 -O -B verify.py` refused with exit code `2`.
- Delimiter balance, zero nested `###`, `PYC_COUNT=0`, `LEAK_HITS=0`, and remote clean-clone replay verified before issue submission.
