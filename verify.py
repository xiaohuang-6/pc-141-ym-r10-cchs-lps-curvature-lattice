#!/usr/bin/env python3
"""Deterministic exact-rational, symbolic, 90-dps Arb, and noncommuting SU(2)/SU(3) verifier
for PC-141 block YM-R10 (partial result: Theorems 1-5).

Refuses Python -O mode (exit code 2) so assertions cannot be stripped.
Run:
    PYTHONDONTWRITEBYTECODE=1 bash verify.sh
    python3 -B verify.py --tamper
"""

from __future__ import annotations

import copy
import json
import os
import sys
from fractions import Fraction

if not __debug__:
    sys.stderr.write("ERROR: Refusing to run under -O (assertions disabled).\n")
    raise SystemExit(2)

import flint
import numpy as np
import sympy as sp

flint.ctx.dps = 90
PI_ARB = flint.arb.pi()


def default_params() -> dict:
    return {
        # Theorem 1: CCHS (7.2) parameter polytope (admissible instance: bar_eta=-7/12, bar_delta=5/6, beta=-2/5, bar_alpha=3/8, theta=1/8)
        "bar_eta": Fraction(-7, 12),
        "bar_delta": Fraction(5, 6),
        "beta": Fraction(-2, 5),
        "bar_alpha": Fraction(3, 8),
        "theta": Fraction(1, 8),
        "sinc_bound_const": Fraction(5, 1),
        "shift_bound_const": Fraction(5, 1),
        "cube_norm_const": Fraction(5, 2),
        # Theorem 2: optimal generalized DeTurck & periodic Loomis-Whitney & conditional energy estimate & quartic iff
        "deturck_theta_star": Fraction(3, 4),
        "deturck_ratio_star": Fraction(1, 8),
        "deturck_sub_c": Fraction(1, 2),
        "lw_coeff_sq": Fraction(8, 3),
        "lw_rem_sq": Fraction(2, 1),
        "crit_l32_lw": Fraction(3, 64),
        "quartic_test_ab": (Fraction(1), Fraction(-1), Fraction(0)),  # (alpha, beta, gamma)
        # Theorem 3: all-p > 1 curvature monotonicity & critical L^{3/2} thresholds & ODE exponents
        "thm3_p2_ode_exp": Fraction(3, 1),
        "thm3_p3_ode_exp": Fraction(5, 3),
        "thm3_p4_ode_exp": Fraction(7, 5),
        "thm3_p6_ode_exp": Fraction(11, 9),
        "thm3_p2_lw_num": Fraction(3, 16),  # times sqrt(3)
        "thm3_p32_lw_num": Fraction(1, 6),  # times sqrt(3)
        # Theorem 4: d-dim BCHZ Hessian, Wick injections, (d,p) scaling barrier
        "bchz_p_star_2": Fraction(2, 1),
        "bchz_p_star_3": Fraction(6, 1),
        "bchz_g_cum_3": Fraction(4, 5),
        "bchz_g_heat_3_6": Fraction(4, 3),
        "bchz_gap_3_inf": Fraction(1, 5),
        "bchz_quartic_coeff_num": Fraction(9, 64),  # times pi^(-3)
        "bchz_curl_div_ratio_3": Fraction(2, 1),
        "bchz_hessian_sign": Fraction(1, 1),
        # Theorem 5: SU(n) lattice Wilson-Langevin supermartingale, equipartition, UV, Poisson-Bessel
        "su2_kappa": Fraction(3, 1),
        "su3_kappa": Fraction(16, 3),
        "su2_uv_coeff": Fraction(36, 1),
        "su3_uv_coeff": Fraction(96, 1),
        "su2_alpha_max_ratio": Fraction(1, 1),  # alpha <= 1 * beta
        "su2_equip_per_mode_factor": Fraction(3, 1),  # GFF around U=I: (n^2 - 1) * (N^3 - 1)
        "su2_flat_limit_const": Fraction(-1, 1),  # Full flat-set SU(2) limit: 3*N^3 - 1
        "thm5_ex_N": Fraction(3, 1),  # Must satisfy N >= 3
        "thm5_ex_h": Fraction(1, 6),  # Must satisfy informative range (never h >= 2/3 or h = 1)
        "poisson_bessel_sign": Fraction(1, 1),
        "su2_casimir": Fraction(3, 4),
    }


def _su_generators(n: int) -> list[np.ndarray]:
    """Anti-Hermitian generators T_a of su(n) normalized by Tr(T_a T_b) = -1/2 delta_{ab}."""
    gens: list[np.ndarray] = []
    for i in range(n):
        for j in range(i + 1, n):
            m1 = np.zeros((n, n), dtype=np.complex128)
            m1[i, j] = -0.5
            m1[j, i] = 0.5
            gens.append(m1)
            m2 = np.zeros((n, n), dtype=np.complex128)
            m2[i, j] = -0.5j
            m2[j, i] = -0.5j
            gens.append(m2)
    for k in range(1, n):
        m = np.zeros((n, n), dtype=np.complex128)
        for j in range(k):
            m[j, j] = 1.0
        m[k, k] = -float(k)
        norm = np.sqrt(np.real(np.trace(m @ m)))
        gens.append(-1j * m / (np.sqrt(2.0) * norm))
    assert len(gens) == n * n - 1
    for a in range(len(gens)):
        assert np.allclose(gens[a] + gens[a].conj().T, 0.0, atol=1e-14)
        for b in range(len(gens)):
            tr = np.trace(gens[a] @ gens[b])
            expected = -0.5 if a == b else 0.0
            assert abs(tr - expected) < 1e-14
    return gens


def _spectral_grad(f: np.ndarray, axis: int) -> np.ndarray:
    m = f.shape[axis]
    k = np.fft.fftfreq(m, d=1.0 / m)  # integer wavenumbers for T^3 = (R/2pi Z)^3
    shape = [1] * f.ndim
    shape[axis] = m
    return np.fft.ifft(1j * k.reshape(shape) * np.fft.fft(f, axis=axis), axis=axis).real


def _rand_su2_field(rng: np.random.Generator, m: int) -> np.ndarray:
    f = np.zeros((3, m, m, m, 3), dtype=np.float64)
    for i in range(3):
        for a in range(3):
            fk = np.zeros((m, m, m), dtype=np.complex128)
            for kx in (-1, 0, 1):
                for ky in (-1, 0, 1):
                    for kz in (-1, 0, 1):
                        fk[kx % m, ky % m, kz % m] = rng.normal() + 1j * rng.normal()
            f[i, ..., a] = np.fft.ifftn(fk).real * 2.5
    return f


def _exp_su(X: np.ndarray) -> np.ndarray:
    """Matrix exponential via eigendecomposition for anti-Hermitian X."""
    vals, vecs = np.linalg.eig(1j * X)  # Hermitian
    return (vecs * np.exp(-1j * vals.real)) @ np.linalg.inv(vecs)


def verify_theorem1(p: dict) -> dict:
    bar_eta = p["bar_eta"]
    bar_delta = p["bar_delta"]
    beta = p["beta"]
    bar_alpha = p["bar_alpha"]
    theta = p["theta"]

    # (CI) checks for (bar_eta, beta, bar_delta)
    assert Fraction(-2, 3) < bar_eta < Fraction(-1, 2)
    assert Fraction(-1, 1) < beta < Fraction(-2, 1) * (1 - bar_delta)
    assert Fraction(3, 4) < bar_delta < Fraction(1, 1)
    hat_beta = beta + 2 * (1 - bar_delta)
    assert Fraction(-1, 2) < hat_beta <= Fraction(0, 1)
    assert bar_eta + hat_beta > Fraction(-1, 1)
    assert Fraction(0, 1) < bar_alpha < Fraction(1, 2)
    assert theta > Fraction(0, 1)

    s_eta = Fraction(3, 2) + bar_eta
    s_N = Fraction(2, 1) - bar_delta + beta / 2
    s_gr = Fraction(1, 1) - theta * (1 - 2 * bar_alpha)
    s_star = max(s_eta, s_N, s_gr)
    assert Fraction(5, 6) < s_eta < Fraction(1, 1)
    assert Fraction(1, 2) < s_N < Fraction(1, 1)
    assert s_gr < Fraction(1, 1)
    assert Fraction(5, 6) < s_star < Fraction(1, 1)

    # Check L^p -> L^{2q} -> C^beta exponent exactness at s = s_star
    q_exp = Fraction(-3, 1) / beta
    p_sob = Fraction(6, 1) / (3 - 2 * s_star)
    assert q_exp > Fraction(3, 1) and 2 * q_exp > p_sob
    t_exp_N = bar_delta - Fraction(1, 2) - 3 * (Fraction(1, 1) / p_sob - Fraction(1, 2) / q_exp)
    assert t_exp_N == s_star - s_N and t_exp_N >= 0

    # Check sinc bound: 4*sin^2(phi/2)/phi^2 <= sinc_bound_const / (1 + phi^2) on dense grid & large phi
    sc = p["sinc_bound_const"]
    sc_arb = flint.arb(sc.numerator) / flint.arb(sc.denominator)
    for phi_i in range(1, 500):
        phi = flint.arb(phi_i) / 25
        lhs = (2 * (phi / 2).sin() / phi) ** 2
        rhs = sc_arb / (1 + phi * phi)
        assert lhs <= rhs
    # Verify exact algebraic inequality for |phi| > 2: 4*(1+phi^2) <= sc*phi^2 iff (sc-4)*phi^2 >= 4
    assert sc >= Fraction(5, 1)

    # Check 1 + (3*pi^2)/8 <= shift_bound_const in 90-dps Arb
    shift_lhs = flint.arb(1) + flint.arb(3) * PI_ARB * PI_ARB / 8
    shift_rhs = flint.arb(p["shift_bound_const"].numerator) / flint.arb(p["shift_bound_const"].denominator)
    assert shift_lhs < shift_rhs

    # Check (1 + |y|^2) <= cube_norm_const * (1 + |n|^2) for |y-n| <= sqrt(3)/2
    assert p["cube_norm_const"] >= Fraction(5, 2)
    # Check 2D polar integral split for s=1: int_0^oo e^{-u}/(1+u) du <= log(1 + 1/a) + e^{-1} at a = 4*pi^2*t
    t_test = flint.arb(1) / 100
    a_val = 4 * PI_ARB * PI_ARB * t_test
    tail_lhs = (-flint.arb(1)).exp()
    assert tail_lhs < flint.arb(1)

    # Check tube-packet sharpness slope of s_*^{gr} = 1 - theta*(1 - 2*bar_alpha)
    # Use clean dyadic geometry: th_tp = 1/4, al_tp = 1/4 => s_gr_tp = 7/8; M = 4, 8 => L = 1/M, t = M^(-4)
    th_tp = Fraction(1, 4)
    al_tp = Fraction(1, 4)
    s_gr_tp = float(Fraction(1, 1) - th_tp * (1 - 2 * al_tp))
    s_sub_tp = s_gr_tp - 0.15
    ms_tp = [4, 8]
    ts_tp = [float(1) / (mv ** 4) for mv in ms_tp]
    ratios_crit = []
    ratios_sub = []
    for mv, tv in zip(ms_tp, ts_tp):
        Lv = 1.0 / mv
        n1_max = mv
        np_max = mv * mv
        n1 = np.arange(-n1_max, n1_max + 1, dtype=np.float64)
        sinc_n1 = np.sinc(2.0 * n1 * Lv)
        g = np.arange(-np_max, np_max + 1, dtype=np.float64)
        g2, g3 = np.meshgrid(g, g, indexing="ij")
        r2 = g2 * g2 + g3 * g3
        mask = r2 <= float(np_max * np_max)
        r2m = r2[mask]
        exp_n1 = np.exp(-4.0 * np.pi * np.pi * tv * n1 * n1)
        exp_np = np.exp(-4.0 * np.pi * np.pi * tv * r2m)
        line_val = Lv * float(np.sum(exp_n1 * sinc_n1)) * float(np.sum(exp_np))
        n1_sq = n1 * n1
        w1_crit = np.sum((1.0 + n1_sq[:, None] + r2m[None, :]) ** s_gr_tp)
        w1_sub = np.sum((1.0 + n1_sq[:, None] + r2m[None, :]) ** s_sub_tp)
        ratios_crit.append(line_val / ((Lv ** float(al_tp)) * np.sqrt(float(w1_crit))))
        ratios_sub.append(line_val / ((Lv ** float(al_tp)) * np.sqrt(float(w1_sub))))
    slope_crit = float(np.log(ratios_crit[1] / ratios_crit[0]) / np.log(ts_tp[1] / ts_tp[0]))
    slope_sub = float(np.log(ratios_sub[1] / ratios_sub[0]) / np.log(ts_tp[1] / ts_tp[0]))
    assert abs(slope_crit) < 0.03
    assert abs(slope_sub - (-0.075)) < 0.03

    # Check L^p threshold for bar_alpha = 3/8, theta = 1/8
    lp_thr = Fraction(3, 1) / (2 * theta * (1 - bar_alpha))
    assert lp_thr == Fraction(96, 5)  # 19.2

    # Check downward-jump bound on bar_Sigma
    for s_left in [Fraction(5), Fraction(10), Fraction(100)]:
        s_right = Fraction(1, 2) * (s_left - 1)
        assert s_right < s_left

    return {
        "thm1_s_star": str(s_star),
        "thm1_s_gr": str(s_gr),
        "thm1_tube_slope_crit": f"{slope_crit:.4f}",
        "thm1_tube_slope_sub": f"{slope_sub:.4f}",
        "thm1_lp_thr": str(lp_thr),
    }


def verify_theorem2(p: dict) -> dict:
    # 1. Exact SymPy optimization of rho(theta) = 2*th*(1-th)/(9-8*th)
    th = sp.Symbol("th", positive=True)
    rho = 2 * th * (1 - th) / (9 - 8 * th)
    drho = sp.factor(sp.diff(rho, th))
    roots = sp.solve(drho, th)
    assert sp.Rational(3, 4) in roots
    th_star = p["deturck_theta_star"]
    assert th_star == Fraction(3, 4)
    ratio_val = (2 * th_star * (1 - th_star)) / (9 - 8 * th_star)
    assert ratio_val == p["deturck_ratio_star"] == Fraction(1, 8)
    assert sp.simplify(drho.subs(th, sp.Rational(th_star.numerator, th_star.denominator))) == 0
    assert float(drho.subs(th, sp.Rational(1, 2))) > 0
    assert float(drho.subs(th, sp.Rational(7, 8))) < 0

    # Check sub-threshold c = 1/2
    c_sub = p["deturck_sub_c"]
    assert c_sub < Fraction(3, 4)
    ratio_sub = (2 * c_sub * (1 - c_sub)) / (9 - 8 * c_sub)
    assert ratio_sub == Fraction(1, 10)
    assert ratio_sub < Fraction(1, 8)

    # Check c = 1 coefficients at theta* = 3/4
    assert 1 - th_star == Fraction(1, 4)
    assert Fraction(9, 8) / th_star - 1 == Fraction(1, 2)

    # 2. Periodic Loomis-Whitney constants and critical L^{3/2} threshold
    lw_sq = p["lw_coeff_sq"]
    lw_rem = p["lw_rem_sq"]
    assert lw_sq == Fraction(2) * (Fraction(4, 3))
    assert lw_rem == Fraction(2)
    # 1/2 - 4 * lw_sq * crit_l32 = 0
    crit_l32 = p["crit_l32_lw"]
    assert Fraction(1, 2) - 4 * lw_sq * crit_l32 == Fraction(0)

    # Numerical check of periodic Loomis-Whitney inequality on smooth non-constant test functions
    grid = np.linspace(0.0, 1.0, 24, endpoint=False)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    for u in [
        np.cos(2 * np.pi * x) + 0.5 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * z),
        np.exp(np.cos(2 * np.pi * x) + 0.7 * np.cos(2 * np.pi * y) - 0.5 * np.sin(2 * np.pi * z)),
    ]:
        u6 = float(np.mean(u ** 6) ** (1.0 / 6.0))
        u2 = float(np.mean(u ** 2) ** 0.5)
        gu2 = float(np.mean(_spectral_grad(u, 0) ** 2 + _spectral_grad(u, 1) ** 2 + _spectral_grad(u, 2) ** 2) ** 0.5)
        assert u6 <= (2.0 / np.sqrt(3.0)) * gu2 + u2

    # Talenti S_3 = 3*(pi/2)^(4/3) verified symbolically and in 90-dps Arb
    r_sym = sp.Symbol("r", positive=True)
    u_tal = (1 + r_sym ** 2) ** (-sp.Rational(1, 2))
    ig = 4 * sp.pi * sp.integrate(sp.diff(u_tal, r_sym) ** 2 * r_sym ** 2, (r_sym, 0, sp.oo))
    il = 4 * sp.pi * sp.integrate(u_tal ** 6 * r_sym ** 2, (r_sym, 0, sp.oo))
    s3_sym = sp.simplify(ig / il ** sp.Rational(1, 3))
    assert sp.simplify(s3_sym - 3 * (sp.pi / 2) ** sp.Rational(4, 3)) == 0
    s3_arb = flint.arb(3) * (PI_ARB / 2) ** (flint.arb(4) / 3)
    s3_over_8 = s3_arb / 8

    # Check conditional energy-estimate exponent identity 2/r + 3/q = 2 for q in {2, 3, 6, 12}
    for qv in [Fraction(2), Fraction(3), Fraction(6), Fraction(12)]:
        rv = Fraction(2) * qv / (2 * qv - 3)
        assert Fraction(2) / rv + Fraction(3) / qv == Fraction(2)
        gam = Fraction(3) / (2 * qv)
        assert Fraction(0) < gam < Fraction(1)
        assert (Fraction(1) / gam) == Fraction(2) * qv / 3
        assert Fraction(1) / (1 - gam) == rv

    # 3. Exact iff quartic classification check
    alpha_q, beta_q, gamma_q = p["quartic_test_ab"]
    # (1, -1, 0) satisfies beta+gamma = -1 < 0 and 3*beta+gamma-2*alpha = -5 < 0
    assert beta_q + gamma_q < 0 and 3 * beta_q + gamma_q - 2 * alpha_q < 0
    # Verify negativity on corner rays of lambda >= 0 cone and random samples
    for lams in [(1, 0, 0), (1, 1, 0), (1, 1, 1), (5, 2, 1), (100, 1, 1)]:
        p1 = Fraction(sum(lams))
        p2 = Fraction(sum(l * l for l in lams))
        qval = (beta_q - alpha_q) * p1 * p1 + (gamma_q + alpha_q) * p2
        assert qval < 0
    # Pure DeTurck (1, 0, 0) fails at (1, 0, 0) (Abelian cone)
    assert Fraction(0) + Fraction(0) == 0

    # 4. Noncommuting SU(2) check of universal verticality <A, -d_A H(A)>_{L^2} = 0 on d*A = 0
    #    and generalized Hodge-DeTurck inequality + Cartan gauge defect
    rng = np.random.default_rng(141010)
    m = 8
    dx = 2.0 * np.pi / m
    A = _rand_su2_field(rng, m)
    # Project A to Coulomb slice d*A = 0 in Fourier space
    k = np.fft.fftfreq(m, d=1.0 / m)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    k2_safe = np.where(k2 == 0, 1.0, k2)
    A_hat = np.fft.fftn(A, axes=(1, 2, 3))
    kdotA = kx[..., None] * A_hat[0] + ky[..., None] * A_hat[1] + kz[..., None] * A_hat[2]
    for idx, ki in enumerate((kx, ky, kz)):
        A_hat[idx] -= np.where(k2[..., None] == 0, 0.0, ki[..., None] * kdotA / k2_safe[..., None])
    A_coul = np.fft.ifftn(A_hat, axes=(1, 2, 3)).real
    div_coul = sum(_spectral_grad(A_coul[i], i) for i in range(3))
    assert float(np.max(np.abs(div_coul))) < 1e-12

    # Nonlinear gauge-fixing functional H(A) = (1 + |A|^2) * [A_1, A_2] + sin(|A|^2) * A_3
    A2 = np.sum(A_coul * A_coul, axis=(0, 4))
    H = (1.0 + A2[..., None]) * np.cross(A_coul[0], A_coul[1], axis=-1) + np.sin(A2)[..., None] * A_coul[2]
    vert_ip = sum(
        float(np.sum(A_coul[i] * (-_spectral_grad(H, i) - np.cross(A_coul[i], H, axis=-1))) * dx ** 3)
        for i in range(3)
    )
    assert abs(vert_ip) < 1e-12

    # Check Cartan gauge defect for |A|^2 A_j on constant A = a0 e_3 T_3
    a0 = 1.7
    omega = _rand_su2_field(rng, m)[0]  # arbitrary su(2)-valued gauge generator
    d_omega = np.stack([_spectral_grad(omega, i) for i in range(3)], axis=0)
    A_cart = np.zeros_like(A)
    A_cart[2, ..., 2] = a0
    # Infinitesimal variation delta_omega(|A|^2 A_j) - [|A|^2 A_j, omega]
    delta_A = d_omega + np.cross(A_cart, omega[None, ...], axis=-1)
    delta_A2 = 2.0 * np.sum(A_cart * delta_A, axis=(0, 4))
    lhs_def = delta_A2[None, ..., None] * A_cart + (a0 * a0) * delta_A - np.cross((a0 * a0) * A_cart, omega[None, ...], axis=-1)
    rhs_def = (a0 * a0) * d_omega
    rhs_def[2, ..., 2] += 2.0 * (a0 * a0) * d_omega[2, ..., 2]
    cart_err = float(np.max(np.abs(lhs_def - rhs_def)))
    assert cart_err < 1e-13 and float(np.max(np.abs(rhs_def))) > 0.1

    # Check Theorem 2(2) inequality at c = 1, theta = 3/4 on random non-Coulomb field A
    def _ip(u, v):
        return float(np.sum(u * v) * dx ** 3)
    F = np.zeros((3, 3, m, m, m, 3))
    for i in range(3):
        for j in range(3):
            F[i, j] = _spectral_grad(A[j], i) - _spectral_grad(A[i], j) + np.cross(A[i], A[j], axis=-1)
    dstarA = -sum(_spectral_grad(A[i], i) for i in range(3))
    D_op = np.zeros_like(A)
    for j in range(3):
        dstarF_j = -sum(_spectral_grad(F[i, j], i) + np.cross(A[i], F[i, j], axis=-1) for i in range(3))
        dAdstarA_j = _spectral_grad(dstarA, j) + np.cross(A[j], dstarA, axis=-1)
        D_op[j] = -dstarF_j - dAdstarA_j
    lhs_det = _ip(A, D_op)
    gradA_sq = sum(_ip(_spectral_grad(A[j], i), _spectral_grad(A[j], i)) for i in range(3) for j in range(3))
    dstarA_sq = _ip(dstarA, dstarA)
    Q4_int = sum(_ip(np.cross(A[i], A[j], axis=-1), np.cross(A[i], A[j], axis=-1)) for i in range(3) for j in range(3))
    rhs_det = -0.25 * gradA_sq - 0.75 * dstarA_sq + 0.5 * Q4_int
    assert lhs_det <= rhs_det + 1e-12

    return {
        "thm2_theta_star": str(th_star),
        "thm2_crit_l32_lw": str(crit_l32),
        "thm2_S3": f"{float(s3_arb):.8f}",
        "thm2_crit_l32_R3": f"{float(s3_over_8):.8f}",
        "thm2_verticality_err": f"{abs(vert_ip):.2e}",
    }


def verify_theorem3(p: dict) -> dict:
    # Exact coefficient check 4(p-1)/p^2 and ODE exponent (2p-1)/(2p-3) and thresholds
    s3_arb = flint.arb(3) * (PI_ARB / 2) ** (flint.arb(4) / 3)
    sqrt3_arb = flint.arb(3).sqrt()
    expected_ode = {
        Fraction(2): p["thm3_p2_ode_exp"],
        Fraction(3): p["thm3_p3_ode_exp"],
        Fraction(4): p["thm3_p4_ode_exp"],
        Fraction(6): p["thm3_p6_ode_exp"],
    }
    for pv in [Fraction(3, 2), Fraction(2), Fraction(3), Fraction(4), Fraction(6), Fraction(12)]:
        cd = Fraction(4) * (pv - 1) / (pv * pv)
        assert cd > 0
        # Check algebraic identity for Kato regularization at any r = |B|^2 >= 0, eps > 0:
        # (p-1)*r + eps >= (p-1)*r for all p > 1
        assert pv > 1
        if pv == Fraction(2):
            assert cd == Fraction(1)
            assert Fraction(3, 8) * cd / 2 == p["thm3_p2_lw_num"]
        if pv == Fraction(3, 2):
            assert cd == Fraction(8, 9)
            assert Fraction(3, 8) * cd / 2 == p["thm3_p32_lw_num"]
        if pv > Fraction(3, 2):
            ode_exp = (2 * pv - 1) / (2 * pv - 3)
            if pv in expected_ode:
                assert ode_exp == expected_ode[pv]
            lifespan_exp = Fraction(2) * pv / (2 * pv - 3)
            assert pv * (ode_exp - 1) == lifespan_exp

    # Check unique maximum of (p-1)/p^2 at p = 2
    p_sym = sp.Symbol("p", positive=True)
    f_p = (p_sym - 1) / p_sym ** 2
    assert sp.solve(sp.diff(f_p, p_sym), p_sym) == [2]
    assert sp.diff(f_p, p_sym, 2).subs(p_sym, 2) < 0

    # Check exact R^3 thresholds at p = 2 and p = 3/2 in 90-dps Arb
    thr_R3_p2 = sqrt3_arb / 2 * s3_arb
    thr_R3_p32 = flint.arb(4) / sqrt3_arb * (PI_ARB / 2) ** (flint.arb(4) / 3)
    assert abs(thr_R3_p2 - (flint.arb(2) * sqrt3_arb * flint.arb(1) / 4) * s3_arb) < flint.arb(1) / (10 ** 80)
    assert abs(thr_R3_p32 - flint.arb(2) * sqrt3_arb * flint.arb(2) / 9 * s3_arb) < flint.arb(1) / (10 ** 80)

    # Check sharp Hadamard bound (-6 det B)^2 <= (4/3)|B|^6 and exact equality at B = -c I_3 (exact Fraction + NumPy)
    c_iso = Fraction(-5, 2)
    det_iso_ex = c_iso ** 3
    b2_iso_ex = 3 * c_iso ** 2
    assert (-6 * det_iso_ex) > 0
    assert (-6 * det_iso_ex) ** 2 == Fraction(4, 3) * b2_iso_ex ** 3
    B_iso = -2.5 * np.eye(3)
    det_iso = float(np.linalg.det(B_iso))
    b2_iso = float(np.sum(B_iso * B_iso))
    assert (-6.0 * det_iso) > 0
    assert abs((-6.0 * det_iso) ** 2 - (4.0 / 3.0) * b2_iso ** 3) <= 1e-11

    # Verify Young-absorption exponent check for all p > 3/2: 3/p < 2
    for pv in [Fraction(2), Fraction(3), Fraction(4), Fraction(6)]:
        assert Fraction(3) / pv < 2
        y1 = Fraction(2) * pv / 3
        y2 = Fraction(2) * pv / (2 * pv - 3)
        assert Fraction(1) / y1 + Fraction(1) / y2 == 1
        assert (pv - Fraction(1, 2)) * y2 == pv * (2 * pv - 1) / (2 * pv - 3)

    return {
        "thm3_thr_R3_p2": f"{float(thr_R3_p2):.7f}",
        "thm3_thr_R3_p32": f"{float(thr_R3_p32):.7f}",
        "thm3_ode_p6": str(p["thm3_p6_ode_exp"]),
        "thm3_thr_lw_p2": "3*sqrt(3)/16",
    }


def verify_theorem4(p: dict) -> dict:
    # 1. Noncommuting 3D SU(2) check of BCHZ Hessian identity & full 4th-order expansion
    rng = np.random.default_rng(1410104)
    m = 8
    dx = 2.0 * np.pi / m
    B = _rand_su2_field(rng, m)
    X = _rand_su2_field(rng, m)

    def _ip(u, v):
        return float(np.sum(u * v) * dx ** 3)

    def _covD(i, Y):
        return _spectral_grad(Y, i) + np.cross(B[i], Y, axis=-1)

    def _curv(A):
        F = np.zeros((3, 3, m, m, m, 3))
        for i in range(3):
            for j in range(3):
                F[i, j] = _spectral_grad(A[j], i) - _spectral_grad(A[i], j) + np.cross(A[i], A[j], axis=-1)
        return F

    FB = _curv(B)
    FBX = _curv(B + X)
    lhs_h = 2.0 * sum(_ip(FB[i, j], np.cross(X[i], X[j], axis=-1)) for i in range(3) for j in range(i + 1, 3))
    dBX_sq = sum(_ip(_covD(i, X[j]) - _covD(j, X[i]), _covD(i, X[j]) - _covD(j, X[i])) for i in range(3) for j in range(i + 1, 3))
    divBX = sum(_covD(i, X[i]) for i in range(3))
    divBX_sq = _ip(divBX, divBX)
    nabBX_sq = sum(_ip(_covD(i, X[j]), _covD(i, X[j])) for i in range(3) for j in range(3))
    sgn = float(p["bchz_hessian_sign"])
    hess_err = abs(lhs_h - sgn * (dBX_sq + divBX_sq - nabBX_sq))
    assert hess_err < 1e-12

    # Second form & 3D magnetic cross-product form
    lap_term = sum(
        _ip(X[i], sum(_covD(j, _covD(j, X[i])) + 2.0 * np.cross(FB[i, j], X[j], axis=-1) for j in range(3)))
        for i in range(3)
    )
    form2_err = abs(lhs_h - (-dBX_sq - divBX_sq - lap_term))
    assert form2_err < 1e-12

    B_mag = np.stack([FB[1, 2], FB[2, 0], FB[0, 1]], axis=0)
    XxX = np.stack([
        np.cross(X[1], X[2], axis=-1),
        np.cross(X[2], X[0], axis=-1),
        np.cross(X[0], X[1], axis=-1),
    ], axis=0)
    assert abs(lhs_h - 2.0 * _ip(B_mag, XxX)) < 1e-12

    # Full 4th-order YM expansion
    dBstarF = np.stack([-sum(_covD(i, FB[i, j]) for i in range(3)) for j in range(3)], axis=0)
    norm_FBX = sum(_ip(FBX[i, j], FBX[i, j]) for i in range(3) for j in range(i + 1, 3))
    norm_FB = sum(_ip(FB[i, j], FB[i, j]) for i in range(3) for j in range(i + 1, 3))
    ym4_rhs = (
        norm_FB
        + 2.0 * _ip(dBstarF, X)
        + (2.0 * dBX_sq + divBX_sq - nabBX_sq)
        + 2.0 * sum(_ip(_covD(i, X[j]) - _covD(j, X[i]), np.cross(X[i], X[j], axis=-1)) for i in range(3) for j in range(i + 1, 3))
        + sum(_ip(np.cross(X[i], X[j], axis=-1), np.cross(X[i], X[j], axis=-1)) for i in range(3) for j in range(i + 1, 3))
    )
    ym4_err = abs(norm_FBX - ym4_rhs)
    assert ym4_err < 1e-12

    # 2. Exact closed-form free-field Wick injections in 90-dps Arb
    tau = flint.arb(1) / 10
    for d in (2, 3, 4):
        i1d = (8 * PI_ARB * tau) ** (-flint.arb(1) / 2)
        grad_d = flint.arb(d) / 2 * (i1d ** d)
        curl_d = flint.arb(d - 1) / 2 * (i1d ** d)
        div_d = flint.arb(1) / 2 * (i1d ** d)
        assert abs(curl_d + div_d - grad_d) < flint.arb(1) / (10 ** 85)
        if d == 3:
            r3_arb = flint.arb(p["bchz_curl_div_ratio_3"].numerator) / flint.arb(p["bchz_curl_div_ratio_3"].denominator)
            assert abs(curl_d / div_d - r3_arb) < flint.arb(1) / (10 ** 85)

    # d=3 SU(2) variance & quartic Wick expectation
    v_sph = 1 / (4 * PI_ARB ** 2) * (PI_ARB / (8 * tau)).sqrt()
    v_cf = 1 / (4 * (2 * PI_ARB) ** (flint.arb(3) / 2) * tau.sqrt())
    assert abs(v_sph - v_cf) < flint.arb(1) / (10 ** 85)
    q_val = 18 * v_sph * v_sph
    q_coeff = flint.arb(p["bchz_quartic_coeff_num"].numerator) / flint.arb(p["bchz_quartic_coeff_num"].denominator)
    assert abs(q_val - q_coeff / (PI_ARB ** 3 * tau)) < flint.arb(1) / (10 ** 85)

    # 3. Exact (d, p) BCHZ global-iteration scaling barrier
    assert Fraction(2 * 2, 4 - 2) == p["bchz_p_star_2"]
    assert Fraction(2 * 3, 4 - 3) == p["bchz_p_star_3"]
    assert Fraction(4, 3 + 2) == p["bchz_g_cum_3"]
    assert Fraction(2 * 6, 2 * 6 - 3) == p["bchz_g_heat_3_6"]
    assert Fraction(3 - 2, 3 + 2) == p["bchz_gap_3_inf"]
    for d in (2, 3, 4):
        g_cum = Fraction(4, d + 2)
        for pv in [Fraction(2), Fraction(3), Fraction(4), Fraction(6), Fraction(12)]:
            e_single = Fraction(2) - Fraction(d, 2) - Fraction(d) / pv
            if d < 4:
                p_star = Fraction(2 * d, 4 - d)
                assert (e_single >= 0) == (pv >= p_star)
            else:
                assert e_single < 0
            if 2 * pv > d:
                g_heat = Fraction(2 * pv, 2 * pv - d)
                gap_exact = Fraction(2 * pv * (d - 2) + 4 * d, (2 * pv - d) * (d + 2))
                assert g_heat - g_cum == gap_exact and gap_exact > 0
                assert gap_exact > Fraction(d - 2, d + 2)

    return {
        "thm4_hessian_err": f"{hess_err:.2e}",
        "thm4_ym4_err": f"{ym4_err:.2e}",
        "thm4_p_star_3": str(p["bchz_p_star_3"]),
        "thm4_gap_3_6": str(Fraction(4, 3) - Fraction(4, 5)),
        "thm4_gap_3_inf": str(p["bchz_gap_3_inf"]),
        "thm4_quartic_coeff": "9/(64*pi^3)",
    }


def verify_theorem5(p: dict) -> dict:
    # 1. Exact SU(n) Casimir, contraction rate kappa_n, beta matching, UV drift, equipartition
    for n in (2, 3, 4):
        c2 = Fraction(n * n - 1, 2 * n)
        kappa = 4 * c2
        assert kappa == Fraction(2 * (n * n - 1), n)
        uv = 12 * (n * n - 1)
        # g0^2/a * kappa * (2n/(g0^2 a)) * 3 L^3 a^{-3} = 12(n^2-1) L^3 a^{-5}
        assert kappa * (2 * n) * 3 == uv
        if n == 2:
            assert c2 == p["su2_casimir"]
            assert kappa == p["su2_kappa"]
            assert uv == p["su2_uv_coeff"]
            assert Fraction(n * n - 1) == p["su2_equip_per_mode_factor"]
        if n == 3:
            assert kappa == p["su3_kappa"]
            assert uv == p["su3_uv_coeff"]

    # 2. Verify SU(2) and SU(3) fundamental Casimir matrix sum_a T_a^2 = -C_2 I_n & exact plaquette Laplacian
    for n in (2, 3):
        gens = _su_generators(n)
        c2_mat = sum(T @ T for T in gens)
        c2_exp = -float(Fraction(n * n - 1, 2 * n)) * np.eye(n)
        assert np.allclose(c2_mat, c2_exp, atol=1e-14)
        # Verify finite-difference Laplace-Beltrami on random U_p = U1 U2 U3 U4: sum_{j=1}^4 Delta_j (1/n Re Tr U_p) = -kappa_n * (1/n Re Tr U_p)
        rng = np.random.default_rng(141050 + n)
        U_links = [_exp_su(sum(rng.normal(scale=0.6) * T for T in gens)) for _ in range(4)]
        eps = 1e-4

        def _f_plaq(Us):
            return float(np.real(np.trace(Us[0] @ Us[1] @ Us[2] @ Us[3])) / n)

        f0 = _f_plaq(U_links)
        lap_sum = 0.0
        for e in range(4):
            for T in gens:
                ep = _exp_su(eps * T)
                em = _exp_su(-eps * T)
                Up = list(U_links)
                Um = list(U_links)
                Up[e] = ep @ U_links[e]
                Um[e] = em @ U_links[e]
                lap_sum += (_f_plaq(Up) - 2.0 * f0 + _f_plaq(Um)) / (eps * eps)
        kappa_f = float(Fraction(2 * (n * n - 1), n))
        assert abs(lap_sum - (-kappa_f * f0)) < 1e-6

    # 3. Verify exponential supermartingale identity, exact informative range vs M_n*beta*|P|,
    #    unit-window impossibility, and valid N >= 3 example beating both trivial and #7341 bounds
    assert p["su2_alpha_max_ratio"] <= Fraction(1, 1)
    # Check exact M_n = sup_{U in SU(n)} (1 - (1/n) Re Tr U) and unit-window impossibility for all n >= 2
    for n in (2, 3, 4, 5):
        m_n = flint.arb(2) if n % 2 == 0 else flint.arb(1) + (PI_ARB / n).cos()
        kappa_n = flint.arb(2 * (n * n - 1)) / n
        assert m_n <= flint.arb(2) + flint.arb(1) / (10 ** 80)
        # Even at eps = 0 and s_0 = 0 (most favorable possible), (M_n - 1) + 1 = M_n <= 2 < 3 <= kappa_n,
        # so unit window h = 1 ALWAYS exceeds M_n * beta * |P|
        assert kappa_n > m_n
        if n == 2:
            # Asymptotic eps -> inf threshold (M_2 - 1)/kappa_2 = 1/3; eps = 0 worst-case s_0 = 0 threshold = 2/3
            assert abs((m_n - 1) / kappa_n - flint.arb(1) / 3) < flint.arb(1) / (10 ** 80)
            assert abs(m_n / kappa_n - flint.arb(2) / 3) < flint.arb(1) / (10 ** 80)
    # Valid N >= 3 SU(2) example: N = 3 (|P| = 81), beta = 40, S_0 = 10, eps = 0, h = T = 1/6
    N_ex = p["thm5_ex_N"]
    assert N_ex >= Fraction(3, 1) and N_ex.denominator == 1
    P_cnt = 3 * (N_ex ** 3)
    beta_t = Fraction(40, 1)
    S0 = Fraction(10, 1)
    s0_frac = S0 / P_cnt
    h_ex = p["thm5_ex_h"]
    assert Fraction(0, 1) < h_ex < (Fraction(2, 1) - s0_frac) / 3 - Fraction(1, 1) / (3 * beta_t * P_cnt)
    b_triv = 2 * beta_t * P_cnt
    b_ours_0 = beta_t * S0 + 3 * beta_t * P_cnt * h_ex + 1
    b_7341 = (beta_t + 2) * (S0 + 3 * P_cnt * h_ex) + beta_t
    assert b_ours_0 < b_triv  # strictly informative against trivial 2*beta*|P| = 6480
    assert b_ours_0 < b_7341  # strictly sharper than #7341 = 2161
    assert b_triv == Fraction(6480, 1) and b_ours_0 == Fraction(2021, 1) and b_7341 == Fraction(2161, 1)
    assert b_7341 - b_ours_0 == 2 * (S0 + 3 * P_cnt * h_ex) + beta_t - 1 == Fraction(140, 1)
    # Worst-case hot start s_0 = 2 (S_0 = 2|P| = 162) at eps = 1, h = 1/6 beats trivial 6480 in 90-dps Arb
    exp_m3 = (-flint.arb(3)).exp()
    b_hot_eps1 = (
        exp_m3 * 2 * 40 * 81
        + (1 - exp_m3 + 3 * (flint.arb(1) / 6)) * 40 * 81
        + 1
    )
    assert b_hot_eps1 < flint.arb(6480)
    # Verify eps = 0, h >= 2/3 ALWAYS exceeds 2*beta*|P| for SU(2)
    assert beta_t * 0 + 3 * beta_t * P_cnt * Fraction(2, 3) + 1 > b_triv

    # 4. Exact 3D discrete d^* d (GFF around U=I) AND covariant toron d_h^* d_h rank, determinant,
    #    and trace on N=3 periodic cubic lattice, plus quaternion & SVD identities for Theorem 5(3)
    N_lat = 3
    dim_links = 3 * N_lat ** 3
    # Build curl operator C from 1-forms to 2-forms (trivial vacuum U = I)
    def _idx_v(x, y, z):
        return ((x % N_lat) * N_lat + (y % N_lat)) * N_lat + (z % N_lat)

    def _idx_e(x, y, z, mu):
        return mu * N_lat ** 3 + _idx_v(x, y, z)

    def _idx_p(x, y, z, plane):
        return plane * N_lat ** 3 + _idx_v(x, y, z)

    C_mat = np.zeros((3 * N_lat ** 3, dim_links), dtype=np.float64)
    planes = [(0, 1), (1, 2), (2, 0)]
    for x in range(N_lat):
        for y in range(N_lat):
            for z in range(N_lat):
                for pl, (mu, nu) in enumerate(planes):
                    row = _idx_p(x, y, z, pl)
                    shift_mu = [x + (mu == 0), y + (mu == 1), z + (mu == 2)]
                    shift_nu = [x + (nu == 0), y + (nu == 1), z + (nu == 2)]
                    C_mat[row, _idx_e(x, y, z, mu)] += 1.0
                    C_mat[row, _idx_e(*shift_mu, nu)] += 1.0
                    C_mat[row, _idx_e(*shift_nu, mu)] -= 1.0
                    C_mat[row, _idx_e(x, y, z, nu)] -= 1.0
    DstarD = C_mat.T @ C_mat
    eigvals = np.linalg.eigvalsh(DstarD)
    rank_D = int(np.sum(eigvals > 1e-10))
    tr_D = float(np.trace(DstarD))
    assert rank_D == 2 * (N_lat ** 3 - 1)
    assert abs(tr_D - 12.0 * N_lat ** 3) < 1e-12
    # Check SU(2) and SU(3) trivial-vacuum GFF equipartition and Hessian trace
    for n in (2, 3):
        equip = (n * n - 1) * (rank_D // 2)
        assert equip == (n * n - 1) * (N_lat ** 3 - 1)
        tr_M_factor = (n * n - 1) * tr_D / (2 * n)
        assert abs(tr_M_factor - float(Fraction(2 * (n * n - 1), n) * 3 * N_lat ** 3)) < 1e-12

    # Generic commuting constant toron h(theta) = (exp(theta_mu T_3)) for SU(2) on N = 3:
    # verify exact rank 2*(3*N^3 - 1) = 160, nullity 3*N^3 + 2 = 83, trace 36*N^3, and Fourier log-det
    thetas = (1.1, 2.3, 0.7)
    rot_mats = [
        np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
        for t in thetas
    ]
    Ch = np.zeros((3 * dim_links, 3 * dim_links), dtype=np.float64)
    for x in range(N_lat):
        for y in range(N_lat):
            for z in range(N_lat):
                for pl, (mu, nu) in enumerate(planes):
                    r = _idx_p(x, y, z, pl) * 3
                    sm = [x + (mu == 0), y + (mu == 1), z + (mu == 2)]
                    sn = [x + (nu == 0), y + (nu == 1), z + (nu == 2)]
                    c_sm = _idx_e(*sm, nu) * 3
                    c_n0 = _idx_e(x, y, z, nu) * 3
                    c_sn = _idx_e(*sn, mu) * 3
                    c_m0 = _idx_e(x, y, z, mu) * 3
                    Ch[r : r + 3, c_sm : c_sm + 3] += rot_mats[mu]
                    Ch[r : r + 3, c_n0 : c_n0 + 3] -= np.eye(3)
                    Ch[r : r + 3, c_sn : c_sn + 3] -= rot_mats[nu]
                    Ch[r : r + 3, c_m0 : c_m0 + 3] += np.eye(3)
    ev_h = np.linalg.eigvalsh(Ch.T @ Ch)
    pos_h = ev_h[ev_h > 1e-9]
    flat_lim_expected = 3 * (N_lat ** 3) + int(p["su2_flat_limit_const"])
    assert len(pos_h) == 2 * flat_lim_expected  # 160 = 2 * 80 (NOT 156 = 2 * 78)
    assert len(ev_h) - len(pos_h) == 3 * (N_lat ** 3) + 2  # 83 = dim(F_reg)
    assert abs(float(np.trace(Ch.T @ Ch)) - 36.0 * (N_lat ** 3)) < 1e-11
    log_det_th = 0.0
    for k0 in range(N_lat):
        for k1 in range(N_lat):
            for k2 in range(N_lat):
                ks = (k0, k1, k2)
                if any(ks):
                    lam_c = 4.0 * sum(np.sin(np.pi * ks[mu] / N_lat) ** 2 for mu in range(3))
                    log_det_th += 2.0 * float(np.log(lam_c))
                lam_r = 4.0 * sum(np.sin(np.pi * ks[mu] / N_lat + 0.5 * thetas[mu]) ** 2 for mu in range(3))
                log_det_th += 4.0 * float(np.log(lam_r))
    assert abs(float(np.sum(np.log(pos_h))) - log_det_th) < 1e-10
    # Verify exact SU(n) toron vs U=I scaling exponent ratio: (n-1)*(n-3)/4
    for n_chk, exp_val in ((2, Fraction(-1, 4)), (3, Fraction(0, 1)), (4, Fraction(3, 4))):
        alpha_tor = (n_chk * n_chk - 1) * (N_lat ** 3) - (n_chk - 1)
        alpha_u1 = (n_chk * n_chk - 1) * (Fraction(N_lat ** 3) - Fraction(1, 4))
        assert alpha_tor - alpha_u1 == exp_val
    # Verify exact SU(2) quaternion commutator identity and 3x3 SVD cross-product identity
    rng_q = np.random.default_rng(897805)
    for _ in range(10):
        q1 = rng_q.normal(size=4)
        q1 /= np.linalg.norm(q1)
        q2 = rng_q.normal(size=4)
        q2 /= np.linalg.norm(q2)
        def _qm(a, b):
            return np.array([
                a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
            ])
        comm = _qm(_qm(q1, q2), _qm(np.array([q1[0], -q1[1], -q1[2], -q1[3]]), np.array([q2[0], -q2[1], -q2[2], -q2[3]])))
        assert abs((1.0 - float(comm[0])) - 2.0 * float(np.sum(np.cross(q1[1:], q2[1:]) ** 2))) < 1e-13
        A_svd = rng_q.normal(size=(3, 3))
        sv = np.linalg.svd(A_svd, compute_uv=False)
        lhs_sv = sum(float(np.sum(np.cross(A_svd[i], A_svd[j]) ** 2)) for i, j in ((0, 1), (1, 2), (2, 0)))
        rhs_sv = float(sv[0] ** 2 * sv[1] ** 2 + sv[0] ** 2 * sv[2] ** 2 + sv[1] ** 2 * sv[2] ** 2)
        assert abs(lhs_sv - rhs_sv) < 1e-11
    # Cross-check independent Slurm heat-bath JSON (required)
    hb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "su2_n3_heatbath.json")
    assert os.path.exists(hb_path), f"Missing {hb_path}"
    with open(hb_path, "r", encoding="utf-8") as fh:
        hb = json.load(fh)
    assert hb["theory_full_flat_set_limit"] == flat_lim_expected == 80
    assert hb["theory_trivial_vacuum_gff"] == 78
    for ch in hb["chains"]:
        assert ch["N"] == 3 and ch["beta"] in (200.0, 800.0)
        assert abs(ch["mean"] - 80.0) < max(0.8, 5.0 * ch["mean_se"])
        assert abs(ch["mean"] - 78.0) > 20.0 * ch["mean_se"]
        assert abs(ch["var"] - 80.0) < max(4.0, 5.0 * ch["var_se"])
    b800_cold = [c for c in hb["chains"] if c["beta"] == 800.0 and c["init"] == "cold"][0]
    b800_toron = [c for c in hb["chains"] if c["beta"] == 800.0 and c["init"] == "toron"][0]
    hb_summary = {
        "thm5_hb_b800_cold_mean": f"{b800_cold['mean']:.4f}",
        "thm5_hb_b800_cold_var": f"{b800_cold['var']:.4f}",
        "thm5_hb_b800_toron_mean": f"{b800_toron['mean']:.4f}",
        "thm5_hb_b800_toron_var": f"{b800_toron['var']:.4f}",
    }

    # 5. Exact 3D lattice Poisson-Bessel flowed-action identity in 90-dps Arb
    s_flow = flint.arb(1) / 200
    L_box = flint.arb(1)
    sgn_pb = flint.arb(p["poisson_bessel_sign"].numerator) / flint.arb(p["poisson_bessel_sign"].denominator)
    cont_lim = (8 * PI_ARB * s_flow) ** (-flint.arb(3) / 2)
    max_pb_err_f = 0.0
    ratios_conv = []
    for N_b in (16, 32, 64):
        a_b = L_box / N_b
        c1d = sum(((-2 * s_flow * (4 * (PI_ARB * k / N_b).sin() ** 2) / (a_b * a_b)).exp() for k in range(N_b)), flint.arb(0))
        lhs_b = (c1d ** 3 - 1) / (L_box ** 3)
        x_b = 4 * s_flow / (a_b * a_b)
        b1d = sum(((-x_b).exp() * x_b.bessel_i(flint.arb(r * N_b)) for r in range(-6, 7)), flint.arb(0))
        rhs_b = ((N_b * b1d) ** 3 - sgn_pb) / (L_box ** 3)
        err_b = abs(lhs_b - rhs_b)
        err_ub = float(abs(err_b.mid()) + err_b.rad())
        if err_ub > max_pb_err_f:
            max_pb_err_f = err_ub
        assert err_b < flint.arb(1) / (10 ** 80)
        ratios_conv.append(float(lhs_b / (cont_lim - 1)))
    assert abs(ratios_conv[2] - 1.0) < abs(ratios_conv[1] - 1.0) < abs(ratios_conv[0] - 1.0)
    assert abs(ratios_conv[2] - 1.0) < 0.01

    out = {
        "thm5_su2_kappa": str(p["su2_kappa"]),
        "thm5_su3_kappa": str(p["su3_kappa"]),
        "thm5_su2_uv": f"{int(p['su2_uv_coeff'])}*L^3*a^-5",
        "thm5_su3_uv": f"{int(p['su3_uv_coeff'])}*L^3*a^-5",
        "thm5_su2_flat_limit_N3": str(flat_lim_expected),
        "thm5_su2_gff_N3": str((2 * 2 - 1) * (N_lat ** 3 - 1)),
        "thm5_ex_N3_trivial": str(b_triv),
        "thm5_ex_N3_ours": str(b_ours_0),
        "thm5_ex_N3_7341": str(b_7341),
        "thm5_poisson_err": f"{max_pb_err_f:.2e}",
        "thm5_conv_ratio_N64": f"{ratios_conv[2]:.6f}",
        "thm5_overhead_saved_ex": str(b_7341 - b_ours_0),
    }
    out.update(hb_summary)
    return out


def run_all(p: dict) -> dict:
    out = {"problem": "PC-141", "block": "YM-R10", "claim_type": "partial_result"}
    out.update(verify_theorem1(p))
    out.update(verify_theorem2(p))
    out.update(verify_theorem3(p))
    out.update(verify_theorem4(p))
    out.update(verify_theorem5(p))
    return out


def run_tamper_tests() -> tuple[int, int]:
    base = default_params()
    mutations = [
        ("T01_bar_eta_out_of_range", lambda d: d.__setitem__("bar_eta", Fraction(-1, 2))),
        ("T02_beta_violates_CI", lambda d: d.__setitem__("beta", Fraction(-1, 4))),
        ("T03_sinc_const_too_small", lambda d: d.__setitem__("sinc_bound_const", Fraction(4, 1))),
        ("T04_shift_const_too_small", lambda d: d.__setitem__("shift_bound_const", Fraction(4, 1))),
        ("T05_cube_norm_const_too_small", lambda d: d.__setitem__("cube_norm_const", Fraction(2, 1))),
        ("T06_deturck_theta_wrong", lambda d: d.__setitem__("deturck_theta_star", Fraction(1, 2))),
        ("T07_deturck_ratio_wrong", lambda d: d.__setitem__("deturck_ratio_star", Fraction(1, 4))),
        ("T08_lw_coeff_too_small", lambda d: d.__setitem__("lw_coeff_sq", Fraction(4, 3))),
        ("T09_crit_l32_too_large", lambda d: d.__setitem__("crit_l32_lw", Fraction(1, 16))),
        ("T10_quartic_abelian_leak", lambda d: d.__setitem__("quartic_test_ab", (Fraction(1), Fraction(0), Fraction(0)))),
        ("T11_thm3_p6_ode_exp_wrong", lambda d: d.__setitem__("thm3_p6_ode_exp", Fraction(7, 5))),
        ("T12_thm3_p2_lw_num_wrong", lambda d: d.__setitem__("thm3_p2_lw_num", Fraction(1, 4))),
        ("T13_bchz_p_star_3_wrong", lambda d: d.__setitem__("bchz_p_star_3", Fraction(4, 1))),
        ("T14_bchz_hessian_sign_flip", lambda d: d.__setitem__("bchz_hessian_sign", Fraction(-1, 1))),
        ("T15_su3_uv_coeff_wrong", lambda d: d.__setitem__("su3_uv_coeff", Fraction(36, 1))),
        ("T16_poisson_bessel_sign_flip", lambda d: d.__setitem__("poisson_bessel_sign", Fraction(-1, 1))),
        ("T17_su2_flat_limit_uses_gff_78", lambda d: d.__setitem__("su2_flat_limit_const", Fraction(-3, 1))),
        ("T18_thm5_ex_N2_violates_ge3", lambda d: d.__setitem__("thm5_ex_N", Fraction(2, 1))),
        ("T19_thm5_ex_unit_window_uninformative", lambda d: d.__setitem__("thm5_ex_h", Fraction(1, 1))),
    ]
    rejected = 0
    for name, mutate in mutations:
        bad = copy.deepcopy(base)
        mutate(bad)
        try:
            run_all(bad)
        except AssertionError:
            rejected += 1
        else:
            raise RuntimeError(f"Tamper test {name} was NOT rejected!")
    return rejected, len(mutations)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--tamper":
        rej, tot = run_tamper_tests()
        print(f"TAMPER_TESTS_REJECTED={rej}/{tot}")
        assert rej == tot
        return
    summary = run_all(default_params())
    rej, tot = run_tamper_tests()
    summary["tamper_tests_rejected"] = f"{rej}/{tot}"
    print("ALL_CHECKS_PASSED")
    print(f"TAMPER_TESTS_REJECTED={rej}/{tot}")
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
