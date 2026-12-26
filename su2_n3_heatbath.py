#!/usr/bin/env python3
"""Independent SU(2) Kennedy-Pendleton heat-bath Monte Carlo on Lambda_N = (Z/NZ)^3
(default N = 3, |E| = |P| = 81) to cross-check the weak-coupling limit of beta * S_W(U)
in Theorem 5(3): lim_{beta->inf} E[beta S_W] = lim_{beta->inf} Var(beta S_W) = 3*N^3 - 1 (= 80 at N = 3),
versus the trivial-vacuum (U = I) Gaussian free-field value (n^2 - 1)*(N^3 - 1) (= 78 at N = 3).

Action normalization matches proof.md Theorem 5 identically:
    S_W(U) = sum_{p in P} (1 - (1/2) Re Tr U_p),   mu_{beta,N}(dU) propto exp(-beta S_W(U)) dU.
In unit-quaternion coordinates q = (q0, q1, q2, q3) in S^3, (1/2) Re Tr(q) = q0,
so the conditional link density given staple sum V is exp(beta * k * a0) sqrt(1 - a0^2) da0 dOmega_2
with k = |V| and V_bar = V / k in S^3.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion product for arrays of shape (..., 4)."""
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        axis=-1,
    )


def _qconj(a: np.ndarray) -> np.ndarray:
    out = a.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _sample_kp_a0(rng: np.random.Generator, alpha: float) -> float:
    """Exact Kennedy-Pendleton sampler for density proportional to exp(alpha * a0) * sqrt(1 - a0^2) on [-1, 1]."""
    if alpha < 1e-8:
        while True:
            x = float(rng.uniform(-1.0, 1.0))
            if float(rng.random()) <= math.sqrt(max(0.0, 1.0 - x * x)):
                return x
    while True:
        r1 = max(1e-300, float(rng.random()))
        r2 = float(rng.random())
        r3 = max(1e-300, float(rng.random()))
        c = math.cos(2.0 * math.pi * r2)
        lam_sq = -(math.log(r1) + c * c * math.log(r3)) / (2.0 * alpha)
        if lam_sq > 1.0:
            continue
        r4 = float(rng.random())
        if r4 * r4 <= 1.0 - lam_sq:
            return 1.0 - 2.0 * lam_sq


def _qmul_s(a0, a1, a2, a3, b0, b1, b2, b3):
    return (
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    )


def _sample_su2_link_s(rng: np.random.Generator, beta: float, s0: float, s1: float, s2: float, s3: float):
    """Sample U_e in S^3 from exp((beta/2) Re Tr(U_e staple^dag))."""
    k = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
    a0 = _sample_kp_a0(rng, beta * k)
    r = math.sqrt(max(0.0, 1.0 - a0 * a0))
    while True:
        x = rng.normal()
        y = rng.normal()
        z = rng.normal()
        vn = math.sqrt(x * x + y * y + z * z)
        if vn > 1e-12:
            break
    inv_vn = r / vn
    q0, q1, q2, q3 = a0, x * inv_vn, y * inv_vn, z * inv_vn
    if k < 1e-15:
        return (q0, q1, q2, q3)
    inv_k = 1.0 / k
    return _qmul_s(q0, q1, q2, q3, s0 * inv_k, s1 * inv_k, s2 * inv_k, s3 * inv_k)


def _overrelax_link_s(u0: float, u1: float, u2: float, u3: float, s0: float, s1: float, s2: float, s3: float):
    k = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3)
    if k < 1e-15:
        return (u0, u1, u2, u3)
    inv_k = 1.0 / k
    v0, v1, v2, v3 = s0 * inv_k, s1 * inv_k, s2 * inv_k, s3 * inv_k
    t0, t1, t2, t3 = _qmul_s(v0, v1, v2, v3, u0, -u1, -u2, -u3)
    return _qmul_s(t0, t1, t2, t3, v0, v1, v2, v3)


def _build_neighbors(N: int):
    """Precompute staple indices for each link (x, y, z, mu) and plaquette list."""
    def vid(x, y, z):
        return ((x % N) * N + (y % N)) * N + (z % N)

    def lid(x, y, z, mu):
        return mu * N * N * N + vid(x, y, z)

    plaqs = []
    link_staples: list[list[tuple[int, int, int, int, int, int]]] = [[] for _ in range(3 * N * N * N)]
    # Each staple tuple is (e1, s1, e2, s2, e3, s3) where s_i = +1 for U, -1 for U^dag,
    # such that Re Tr(U_e * (U_e1^{s1} U_e2^{s2} U_e3^{s3})^dag) matches plaquette trace.
    # Plaquette (x, mu, nu): U_{x,mu} * U_{x+mu,nu} * U_{x+nu,mu}^dag * U_{x,nu}^dag
    # Staple for U_{x,mu} is V = U_{x,nu} * U_{x+nu,mu} * U_{x+mu,nu}^dag (so U_e V^dag = plaq).
    # For each edge in the plaquette we record its 3-link ordered staple V so U_e V^dag is cyclic-equivalent to plaq.
    for x in range(N):
        for y in range(N):
            for z in range(N):
                c = (x, y, z)
                for mu, nu in ((0, 1), (1, 2), (2, 0)):
                    cp_mu = list(c)
                    cp_mu[mu] = (cp_mu[mu] + 1) % N
                    cp_nu = list(c)
                    cp_nu[nu] = (cp_nu[nu] + 1) % N
                    e0 = lid(*c, mu)
                    e1 = lid(*cp_mu, nu)
                    e2 = lid(*cp_nu, mu)
                    e3 = lid(*c, nu)
                    plaqs.append((e0, e1, e2, e3))
                    # U_p = e0 * e1 * e2^dag * e3^dag
                    # For e0: e0 * (e3 * e2 * e1^dag)^dag = e0 * e1 * e2^dag * e3^dag
                    link_staples[e0].append((e3, 1, e2, 1, e1, -1))
                    # Cyclic: e1 * e2^dag * e3^dag * e0 -> for e1: e1 * (e0^dag * e3 * e2)^dag
                    link_staples[e1].append((e0, -1, e3, 1, e2, 1))
                    # Cyclic inverse: e2 * e1^dag * e0^dag * e3 -> for e2: e2 * (e3^dag * e0 * e1)^dag
                    link_staples[e2].append((e3, -1, e0, 1, e1, 1))
                    # Cyclic inverse: e3 * e2 * e1^dag * e0^dag -> for e3: e3 * (e0 * e1 * e2^dag)^dag
                    link_staples[e3].append((e0, 1, e1, 1, e2, -1))
    return np.array(plaqs, dtype=np.int64), link_staples


def _compute_sw(U: np.ndarray, plaqs: np.ndarray) -> float:
    p = _qmul(_qmul(U[plaqs[:, 0]], U[plaqs[:, 1]]), _qmul(_qconj(U[plaqs[:, 2]]), _qconj(U[plaqs[:, 3]])))
    return float(np.sum(1.0 - p[:, 0]))


def _staple_sum_s(Ul: list[tuple[float, float, float, float]], st_list: list[tuple[int, int, int, int, int, int]]):
    a0 = a1 = a2 = a3 = 0.0
    for e1, s1, e2, s2, e3, s3 in st_list:
        u10, u11, u12, u13 = Ul[e1]
        if s1 < 0:
            u11, u12, u13 = -u11, -u12, -u13
        u20, u21, u22, u23 = Ul[e2]
        if s2 < 0:
            u21, u22, u23 = -u21, -u22, -u23
        u30, u31, u32, u33 = Ul[e3]
        if s3 < 0:
            u31, u32, u33 = -u31, -u32, -u33
        t0, t1, t2, t3 = _qmul_s(u10, u11, u12, u13, u20, u21, u22, u23)
        p0, p1, p2, p3 = _qmul_s(t0, t1, t2, t3, u30, u31, u32, u33)
        a0 += p0
        a1 += p1
        a2 += p2
        a3 += p3
    return a0, a1, a2, a3


def _compute_sw_l(Ul: list[tuple[float, float, float, float]], plaq_list: list[tuple[int, int, int, int]]) -> float:
    acc = 0.0
    for e0, e1, e2, e3 in plaq_list:
        a0, a1, a2, a3 = Ul[e0]
        b0, b1, b2, b3 = Ul[e1]
        c0, c1, c2, c3 = Ul[e2]
        d0, d1, d2, d3 = Ul[e3]
        t0, t1, t2, t3 = _qmul_s(a0, a1, a2, a3, b0, b1, b2, b3)
        s0, s1, s2, s3 = _qmul_s(c0, -c1, -c2, -c3, d0, -d1, -d2, -d3)
        acc += 1.0 - (t0 * s0 - t1 * s1 - t2 * s2 - t3 * s3)
    return acc


def _init_links(N: int, init_kind: str, rng: np.random.Generator) -> np.ndarray:
    nlinks = 3 * N * N * N
    U = np.zeros((nlinks, 4), dtype=np.float64)
    if init_kind == "cold":
        U[:, 0] = 1.0
    elif init_kind == "toron":
        # Constant commuting links in maximal torus T = {exp(theta T_3)} = (cos(theta/2), 0, 0, -sin(theta/2))
        thetas = (1.1, 2.3, 0.7)
        for mu in range(3):
            sl = slice(mu * N * N * N, (mu + 1) * N * N * N)
            U[sl, 0] = math.cos(0.5 * thetas[mu])
            U[sl, 3] = -math.sin(0.5 * thetas[mu])
    elif init_kind == "hot":
        raw = rng.normal(size=(nlinks, 4))
        U = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    else:
        raise ValueError(f"Unknown init_kind: {init_kind}")
    return U


def _blocked_mean_var_se(samples: np.ndarray, nblocks: int) -> dict[str, float]:
    n = len(samples)
    bs = n // nblocks
    x = samples[: nblocks * bs].reshape(nblocks, bs)
    bmeans = x.mean(axis=1)
    mean = float(bmeans.mean())
    mean_se = float(bmeans.std(ddof=1) / math.sqrt(nblocks))
    # Jackknife variance across blocks
    full_x = x.ravel()
    full_var = float(full_x.var(ddof=1))
    jack_vars = np.empty(nblocks, dtype=np.float64)
    total_s1 = float(x.sum())
    total_s2 = float((x * x).sum())
    m_loo = (nblocks - 1) * bs
    for i in range(nblocks):
        s1 = total_s1 - float(x[i].sum())
        s2 = total_s2 - float((x[i] * x[i]).sum())
        mu = s1 / m_loo
        jack_vars[i] = (s2 - m_loo * mu * mu) / (m_loo - 1)
    var_se = float(math.sqrt((nblocks - 1) / nblocks * np.sum((jack_vars - jack_vars.mean()) ** 2)))
    # Integrated autocorrelation time via Geyer initial positive sequence (truncated at lag 200)
    xc = full_x - full_x.mean()
    c0 = float(np.dot(xc, xc) / len(xc))
    tau_int = 0.5
    if c0 > 0:
        max_lag = min(200, len(xc) // 10)
        for lag in range(1, max_lag):
            rho = float(np.dot(xc[:-lag], xc[lag:]) / ((len(xc) - lag) * c0))
            if rho <= 0:
                break
            tau_int += rho
    return {
        "mean": round(mean, 4),
        "mean_se": round(mean_se, 4),
        "var": round(full_var, 4),
        "var_se": round(var_se, 4),
        "tau_int_sw": round(tau_int, 2),
    }


def _run_chain(args: tuple[int, float, str, int, int, int, int, int]) -> dict:
    N, beta, init_kind, therm, meas, overrelax, stride, seed = args
    rng = np.random.default_rng(seed)
    plaqs, link_staples = _build_neighbors(N)
    plaq_list = [tuple(int(x) for x in row) for row in plaqs]
    U = _init_links(N, init_kind, rng)
    Ul = [tuple(float(x) for x in row) for row in U]
    nlinks = len(Ul)

    # Verify exact staple orientation consistency on a random perturbation once
    U_chk = _init_links(N, "hot", np.random.default_rng(12345))
    Ul_chk = [tuple(float(x) for x in row) for row in U_chk]
    sw_chk = _compute_sw_l(Ul_chk, plaq_list)
    sum_link_tr = 0.0
    for e in range(nlinks):
        s0, s1, s2, s3 = _staple_sum_s(Ul_chk, link_staples[e])
        u0, u1, u2, u3 = Ul_chk[e]
        sum_link_tr += u0 * s0 + u1 * s1 + u2 * s2 + u3 * s3
    # Each plaquette is counted 4 times, so sum_e (U_e V_e^dag)_0 = 4 * (|P| - S_W)
    assert abs(sum_link_tr - 4.0 * (len(plaq_list) - sw_chk)) < 1e-11

    def sweep(do_hb: bool = True):
        for e in range(nlinks):
            s0, s1, s2, s3 = _staple_sum_s(Ul, link_staples[e])
            if do_hb:
                Ul[e] = _sample_su2_link_s(rng, beta, s0, s1, s2, s3)
            else:
                u0, u1, u2, u3 = Ul[e]
                Ul[e] = _overrelax_link_s(u0, u1, u2, u3, s0, s1, s2, s3)

    # Verify initial S_W is exact 0 for cold and toron
    init_sw = _compute_sw_l(Ul, plaq_list)
    if init_kind in ("cold", "toron"):
        assert init_sw < 1e-12, f"{init_kind} init_sw={init_sw}"

    for _ in range(therm):
        sweep(do_hb=True)
        for _ in range(overrelax):
            sweep(do_hb=False)

    vals = np.empty(meas, dtype=np.float64)
    for i in range(meas):
        for _ in range(stride):
            sweep(do_hb=True)
            for _ in range(overrelax):
                sweep(do_hb=False)
        # Re-normalize quaternions periodically against floating-point drift
        if i % 500 == 0:
            for e in range(nlinks):
                q0, q1, q2, q3 = Ul[e]
                inv_n = 1.0 / math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
                Ul[e] = (q0 * inv_n, q1 * inv_n, q2 * inv_n, q3 * inv_n)
        vals[i] = beta * _compute_sw_l(Ul, plaq_list)

    stats = _blocked_mean_var_se(vals, nblocks=min(40, max(2, len(vals) // 5)))
    U = np.array(Ul, dtype=np.float64)
    # Average Polyakov loop magnitude along 3 axes to confirm toron mobility
    poly = []
    for mu in range(3):
        vals_p = []
        for a in range(N):
            for b in range(N):
                q = np.array([1.0, 0.0, 0.0, 0.0])
                for s in range(N):
                    idx = [0, 0, 0]
                    idx[mu] = s
                    idx[(mu + 1) % 3] = a
                    idx[(mu + 2) % 3] = b
                    e = mu * N * N * N + (idx[0] * N + idx[1]) * N + idx[2]
                    q = _qmul(q, U[e])
                vals_p.append(abs(float(q[0])))
        poly.append(round(float(np.mean(vals_p)), 4))

    return {
        "N": N,
        "beta": beta,
        "init": init_kind,
        "seed": seed,
        "therm_sweeps": therm,
        "meas_samples": meas,
        "stride": stride,
        "overrelax_per_hb": overrelax,
        "mean_abs_half_tr_polyakov": poly,
        **stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/su2_n3_heatbath.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--therm", type=int, default=5000)
    ap.add_argument("--meas", type=int, default=40000)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--overrelax", type=int, default=2)
    args = ap.parse_args()

    N = 3
    tasks = [
        (N, 200.0, "cold", args.therm, args.meas, args.overrelax, args.stride, 89782001),
        (N, 200.0, "toron", args.therm, args.meas, args.overrelax, args.stride, 89782002),
        (N, 800.0, "cold", args.therm, args.meas, args.overrelax, args.stride, 89788001),
        (N, 800.0, "toron", args.therm, args.meas, args.overrelax, args.stride, 89788002),
    ]

    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        results = list(ex.map(_run_chain, tasks))

    payload = {
        "model": "3D pure SU(2) Wilson lattice gauge theory on (Z/3Z)^3 (|E| = |P| = 81)",
        "action": "S_W(U) = sum_{p in P} (1 - (1/2) Re Tr U_p), weight exp(-beta S_W(U)) dU",
        "theory_full_flat_set_limit": 3 * N**3 - 1,
        "theory_trivial_vacuum_gff": (2**2 - 1) * (N**3 - 1),
        "algorithm": "Exact Kennedy-Pendleton heat-bath + microcanonical overrelaxation",
        "chains": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
