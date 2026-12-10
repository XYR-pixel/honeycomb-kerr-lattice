"""Step 4 (Revised): Unified Time-Domain Photonic Reservoir Computing (RC) benchmarks
on the 13-ring, 15-MZI Honeycomb lattice.

Fixes & extensions relative to initial draft:
  1. Unified port phase convention (w_ccw = w_cw = [1, 1, 1], matching m = 0 mod 3 in
     honeycomb_paper_model.py), verified directly against CW steady-state transfer-matrix
     solutions in both linear and nonlinear (Kerr+TPA) regimes across detuning.
  2. Explicit split-arm AMZI propagation delays (lower arm L4 = 40.0 um -> 0.560 ps,
     upper arm L4 + dL = 77.61 um -> 1.087 ps, differential delay 0.527 ps) via fractional
     delay-buffer interpolation with FB_UPPER + FB_LOWER == FB_MAT identically at CW,
     plus sensitivity verification against uniform-delay approximations.
  3. Complete fair readout comparisons (Coherent I/Q AND Direct Intensity) across
     Linear, Kerr-only, and Kerr+TPA for Memory Capacity, Delayed-XOR (d=1,2,3), and
     10-seed NARMA-10 statistics.
  4. Controlled mechanism & topology ablations under the same 9-port, 5-slot readout budget:
     no cross-coupling (cross_factor=0), acyclic loop-cut tree (3 hexagonal loops cut),
     disconnected 4-ring array (0 AMZIs), and direct linear input-lag regression.
"""
import json
from runtime import limit_native_threads

limit_native_threads()

import numpy as np

from honeycomb_paper_model import (
    AEFF, ALPHA0_SI, BETA_TPA_SI, BIAS_V, C0, DL_MZI, EDGES, F0, INPUTS, KAPPA,
    L4_MZI, LR, N2_SI, N_G_MZI, N_NODES, NG, NPORT, OUT_DIR, OUTPUTS, T_CPL,
    coupling_map_split, solve_honeycomb,
)

# Physical cavity rates derived directly from our silicon 6-port MRR (Q ~ 2.07e4)
TAU_RT = NG * LR / C0                                     # Round-trip time: 0.5456 ps
RHO0 = float(np.exp(-0.5 * LR * ALPHA0_SI) * (T_CPL ** 3))
GAMMA_TOT = (1.0 - RHO0) / TAU_RT                         # Total amplitude decay rate (1/s)
GAMMA_E = (KAPPA ** 2) / (2.0 * TAU_RT)                   # Single-bus external coupling rate
TAU_PH = 1.0 / (2.0 * GAMMA_TOT)                          # Photon lifetime (~17.25 ps)
OMEGA0 = 2.0 * np.pi * F0
DF_RC = -3.5e9
DELTA_OMEGA = 2.0 * np.pi * DF_RC                         # Detuning (rad/s)

# Physical AMZI arm group delays from design.json (n_g = 4.20, L4 = 40.0 um, dL = 37.61 um)
TAU_LOWER = N_G_MZI * L4_MZI / C0                         # ~0.5604 ps
TAU_UPPER = N_G_MZI * (L4_MZI + DL_MZI) / C0              # ~1.0873 ps
DELTA_TAU_MZI = TAU_UPPER - TAU_LOWER                     # ~0.5269 ps

# Nonlinear rate coefficients in terms of circulating power P_circ = |a|^2 / TAU_RT
KERR_RATE_PER_W = (OMEGA0 * N2_SI) / (NG * AEFF)          # rad/s per W circulating power
TPA_RATE_PER_W = (0.5 * C0 * BETA_TPA_SI) / (NG * AEFF)   # 1/s per W circulating power

# Single-bus coupling amplitude sqrt(2*gamma_e) = kappa / sqrt(TAU_RT)
CPL_AMP = KAPPA / np.sqrt(TAU_RT)

# Precompute 78-port topology mapping for fast vectorized time-stepping
IN_EVEN = np.array([6 * k + np.array([0, 2, 4]) for k in range(N_NODES)])   # (13, 3) CCW inputs
OUT_ODD = np.array([6 * k + np.array([1, 3, 5]) for k in range(N_NODES)])   # (13, 3) CCW outputs
IN_ODD = OUT_ODD                                                             # (13, 3) CW inputs
OUT_EVEN = IN_EVEN                                                           # (13, 3) CW outputs

# Unified port phase convention matching honeycomb_paper_model.py (phi_lin = 0 at F0 => m = 0 mod 3)
W_CCW = np.ones(3, dtype=complex)
W_CW = np.ones(3, dtype=complex)

# Split AMZI feedback matrices at nominal RC detuning (FB_UPPER + FB_LOWER == FB_MAT identically)
FB_UPPER, FB_LOWER = coupling_map_split(F0 + DF_RC, BIAS_V)
FB_MAT = FB_UPPER + FB_LOWER

# Acyclic spanning-tree mask: cuts 3 loop-closing edges (1,6), (9,10), (10,13)
# Breaks all 3 hexagonal cycles while keeping all 13 rings connected.
LOOP_CUT_EDGES = {(1, 6), (9, 10), (10, 13)}
ACYCLIC_MASK = np.array([0.0 if e in LOOP_CUT_EDGES else 1.0 for e in EDGES], dtype=float)

# Default 9 observation ports (Output_1..4, Monitor, Ref_1..4)
OBS_PORTS_DEFAULT = np.concatenate([OUTPUTS, INPUTS])

# Observation ports for disconnected 4-ring baseline (4 input nodes M2, M7, M8, M9 -> 9 ports:
# 4 reflected + 4 through + 1 drop port, matching identical 9-port readout budget)
DISC_OBS_PORTS = np.array([
    INPUTS[0], INPUTS[1], INPUTS[2], INPUTS[3],
    INPUTS[0] + 1, INPUTS[1] + 1, INPUTS[2] + 1, INPUTS[3] + 1,
    (INPUTS[0] // 6) * 6 + 3,
], dtype=int)


def _interp_delay(buf, buf_idx, buf_len, delay_steps):
    """Fractional linear interpolation from circular history buffer (delay_steps >= 1.0)."""
    k0 = int(np.floor(delay_steps))
    frac = delay_steps - k0
    i0 = (buf_idx - k0) % buf_len
    if frac == 0.0:
        return buf[i0]
    i1 = (buf_idx - k0 - 1) % buf_len
    return (1.0 - frac) * buf[i0] + frac * buf[i1]


def verify_cw_consistency(substeps=10):
    """Verify time-domain steady state against exact CW transfer-matrix model."""
    source = np.sqrt(0.025) * np.array([1.0, -1.0, -1.0, 0.4], dtype=complex)
    dt = (5.0e-12) / substeps
    d_l = TAU_LOWER / dt
    d_u = TAU_UPPER / dt
    buf_len = max(int(np.ceil(d_u)) + 3, 8)
    n_steps = int(round(1500e-12 / dt))  # 1.5 ns (full coupled-supermode settling)

    def run_cw_td(df_hz, n2_sc, tpa_sc):
        f_hz = F0 + df_hz
        dw = 2.0 * np.pi * df_hz
        fb_u, fb_l = coupling_map_split(f_hz, BIAS_V)
        kerr_c = n2_sc * KERR_RATE_PER_W
        tpa_c = tpa_sc * TPA_RATE_PER_W
        a_p = np.zeros(N_NODES, dtype=complex)
        a_m = np.zeros(N_NODES, dtype=complex)
        out_buf = np.zeros((buf_len, NPORT), dtype=complex)
        buf_idx = 0
        out_now = np.zeros(NPORT, dtype=complex)
        for _ in range(n_steps):
            s_u = _interp_delay(out_buf, buf_idx, buf_len, d_u)
            s_l = _interp_delay(out_buf, buf_idx, buf_len, d_l)
            inc = fb_u @ s_u + fb_l @ s_l
            inc[INPUTS] += source
            drv_p = np.sum(inc[IN_EVEN] * W_CCW[None, :], axis=1)
            drv_m = np.sum(inc[IN_ODD] * W_CW[None, :], axis=1)
            pc_p = (abs(a_p) ** 2) / TAU_RT
            pc_m = (abs(a_m) ** 2) / TAU_RT
            peff_p = pc_p + 2.0 * pc_m
            peff_m = pc_m + 2.0 * pc_p
            rp = -(GAMMA_TOT + tpa_c * peff_p) - 1j * (dw + kerr_c * peff_p)
            rm = -(GAMMA_TOT + tpa_c * peff_m) - 1j * (dw + kerr_c * peff_m)
            ep, em = np.exp(rp * dt), np.exp(rm * dt)
            a_p = ep * a_p + ((ep - 1.0) / rp) * (-1j * CPL_AMP * drv_p)
            a_m = em * a_m + ((em - 1.0) / rm) * (-1j * CPL_AMP * drv_m)
            out_now = np.zeros(NPORT, dtype=complex)
            out_now[OUT_ODD] = T_CPL * inc[IN_EVEN] - 1j * CPL_AMP * (a_p[:, None] * np.conj(W_CCW)[None, :])
            out_now[OUT_EVEN] = T_CPL * inc[IN_ODD] - 1j * CPL_AMP * (a_m[:, None] * np.conj(W_CW)[None, :])
            out_buf[buf_idx] = out_now
            buf_idx = (buf_idx + 1) % buf_len
        return out_now[OUTPUTS]

    cw_lin = solve_honeycomb(F0 + DF_RC, source, n2=0.0, beta_tpa=0.0)["outputs_5"]
    td_lin = run_cw_td(DF_RC, 0.0, 0.0)
    cw_nl = solve_honeycomb(F0 + DF_RC, source, n2=N2_SI, beta_tpa=BETA_TPA_SI)["outputs_5"]
    td_nl = run_cw_td(DF_RC, 1.0, 1.0)

    # Detuning spectrum consistency check (linear)
    df_grid_ghz = [-8.0, -3.5, 0.0, 3.5, 8.0]
    spec_max_err = []
    for df_g in df_grid_ghz:
        c_ref = solve_honeycomb(F0 + df_g * 1e9, source, n2=0.0, beta_tpa=0.0)["outputs_5"]
        t_val = run_cw_td(df_g * 1e9, 0.0, 0.0)
        spec_max_err.append(float(np.max(abs(t_val - c_ref))))

    res = {
        "linear_cw_powers_mW": (abs(cw_lin) ** 2 * 1e3).tolist(),
        "linear_td_powers_mW": (abs(td_lin) ** 2 * 1e3).tolist(),
        "linear_max_field_error_sqrt_W": float(np.max(abs(td_lin - cw_lin))),
        "nonlinear_cw_powers_mW": (abs(cw_nl) ** 2 * 1e3).tolist(),
        "nonlinear_td_powers_mW": (abs(td_nl) ** 2 * 1e3).tolist(),
        "nonlinear_max_field_error_sqrt_W": float(np.max(abs(td_nl - cw_nl))),
        "detuning_grid_GHz": df_grid_ghz,
        "detuning_max_field_error_sqrt_W": spec_max_err,
    }
    print("[CW Consistency Check | Unified Phase + Split AMZI Delays]", flush=True)
    print(f"  Linear CW powers (mW):     {np.round(res['linear_cw_powers_mW'], 4)}", flush=True)
    print(f"  Linear TD powers (mW):     {np.round(res['linear_td_powers_mW'], 4)}", flush=True)
    print(f"  Linear max field err:      {res['linear_max_field_error_sqrt_W']:.6f} sqrt(W)", flush=True)
    print(f"  Nonlinear CW powers (mW):  {np.round(res['nonlinear_cw_powers_mW'], 4)}", flush=True)
    print(f"  Nonlinear TD powers (mW):  {np.round(res['nonlinear_td_powers_mW'], 4)}", flush=True)
    print(f"  Nonlinear max field err:   {res['nonlinear_max_field_error_sqrt_W']:.6f} sqrt(W)", flush=True)
    print(f"  Spectrum max errs (GHz {df_grid_ghz}): {[round(e, 6) for e in spec_max_err]}", flush=True)
    return res


def run_honeycomb_reservoir_both(
    u_seq,
    n2_scale=1.0,
    tpa_scale=1.0,
    pin_w=0.06,
    symbol_ps=25.0,
    substeps=10,
    mask_seed=42,
    noise_rel=5e-4,
    cross_factor=2.0,
    edge_mask=None,
    delay_mode="split",
    obs_ports=None,
):
    """Simulate 40 Gbaud input stream u_seq and return BOTH (X_iq, X_int) feature matrices.

    delay_mode:
      - 'split': physical lower-arm (0.560 ps) & upper-arm (1.087 ps) AMZI group delays.
      - 'uniform_avg': both arms at mean delay 0.824 ps (sensitivity check).
      - 'uniform_1p5ps': both arms at 1.500 ps (legacy uniform delay sensitivity check).
    """
    rng_l = np.random.default_rng(mask_seed)
    n_sym = len(u_seq)
    n_virt = 5
    dt = (symbol_ps * 1e-12) / (n_virt * substeps)  # 0.5 ps for substeps=10

    mask = rng_l.uniform(0.35, 1.0, size=(4, n_virt)) * np.exp(
        1j * rng_l.uniform(-np.pi, np.pi, size=(4, n_virt))
    )
    mask = mask / np.sqrt(np.mean(np.sum(abs(mask) ** 2, axis=0)))
    bias_wave = np.array([0.8, -0.6j, 0.7, -0.5], dtype=complex)
    bias_wave = bias_wave / np.linalg.norm(bias_wave)

    if edge_mask is None:
        fb_u, fb_l = FB_UPPER, FB_LOWER
    else:
        fb_u, fb_l = coupling_map_split(F0 + DF_RC, BIAS_V, edge_mask=edge_mask)
    fb_tot = fb_u + fb_l

    if delay_mode == "split":
        d_l = TAU_LOWER / dt
        d_u = TAU_UPPER / dt
        split_arms = True
    elif delay_mode == "uniform_avg":
        d_l = d_u = 0.5 * (TAU_LOWER + TAU_UPPER) / dt
        split_arms = False
    elif delay_mode == "uniform_1p5ps":
        d_l = d_u = 1.5e-12 / dt
        split_arms = False
    else:
        raise ValueError(f"Unknown delay_mode: {delay_mode}")

    buf_len = max(int(np.ceil(max(d_l, d_u))) + 3, 8)
    out_buf = np.zeros((buf_len, NPORT), dtype=complex)
    buf_idx = 0

    a_p = np.zeros(N_NODES, dtype=complex)
    a_m = np.zeros(N_NODES, dtype=complex)

    kerr_c = n2_scale * KERR_RATE_PER_W
    tpa_c = tpa_scale * TPA_RATE_PER_W
    ports = OBS_PORTS_DEFAULT if obs_ports is None else np.asarray(obs_ports, dtype=int)
    n_obs = len(ports)

    X_iq = np.zeros((n_sym, n_virt * 2 * n_obs), dtype=float)
    X_int = np.zeros((n_sym, n_virt * n_obs), dtype=float)

    for n in range(n_sym):
        u_val = float(u_seq[n])
        for v in range(n_virt):
            s_ext = np.sqrt(pin_w) * (0.55 * bias_wave + 0.55 * u_val * mask[:, v])
            for _ in range(substeps):
                if split_arms:
                    s_u = _interp_delay(out_buf, buf_idx, buf_len, d_u)
                    s_l = _interp_delay(out_buf, buf_idx, buf_len, d_l)
                    inc = fb_u @ s_u + fb_l @ s_l
                else:
                    s_d = _interp_delay(out_buf, buf_idx, buf_len, d_l)
                    inc = fb_tot @ s_d
                inc[INPUTS] += s_ext

                # Unified phase weights W_CCW = W_CW = [1, 1, 1]
                drv_p = np.sum(inc[IN_EVEN], axis=1)
                drv_m = np.sum(inc[IN_ODD], axis=1)

                pc_p = (abs(a_p) ** 2) / TAU_RT
                pc_m = (abs(a_m) ** 2) / TAU_RT
                peff_p = pc_p + cross_factor * pc_m
                peff_m = pc_m + cross_factor * pc_p

                rp = -(GAMMA_TOT + tpa_c * peff_p) - 1j * (DELTA_OMEGA + kerr_c * peff_p)
                rm = -(GAMMA_TOT + tpa_c * peff_m) - 1j * (DELTA_OMEGA + kerr_c * peff_m)
                ep, em = np.exp(rp * dt), np.exp(rm * dt)
                a_p = ep * a_p + ((ep - 1.0) / rp) * (-1j * CPL_AMP * drv_p)
                a_m = em * a_m + ((em - 1.0) / rm) * (-1j * CPL_AMP * drv_m)

                out_now = np.zeros(NPORT, dtype=complex)
                out_now[OUT_ODD] = T_CPL * inc[IN_EVEN] - 1j * CPL_AMP * a_p[:, None]
                out_now[OUT_EVEN] = T_CPL * inc[IN_ODD] - 1j * CPL_AMP * a_m[:, None]
                out_buf[buf_idx] = out_now
                buf_idx = (buf_idx + 1) % buf_len

            w_obs = out_now[ports]
            X_iq[n, v * 2 * n_obs:(v + 1) * 2 * n_obs] = np.r_[w_obs.real, w_obs.imag]
            X_int[n, v * n_obs:(v + 1) * n_obs] = abs(w_obs) ** 2

    if noise_rel > 0.0:
        X_iq += (noise_rel * (np.std(X_iq) + 1e-12)) * rng_l.standard_normal(X_iq.shape)
        X_int += (noise_rel * (np.std(X_int) + 1e-12)) * rng_l.standard_normal(X_int.shape)
    return X_iq, X_int


def run_honeycomb_reservoir(u_seq, pin_w=0.06, n2_scale=1.0, tpa_scale=1.0,
                            symbol_ps=25.0, substeps=10, mask_seed=42,
                            readout_noise=1e-4, **kwargs):
    """Backward-compatible wrapper returning intensity features X_int."""
    _, X_int = run_honeycomb_reservoir_both(
        u_seq, n2_scale=n2_scale, tpa_scale=tpa_scale, pin_w=pin_w,
        symbol_ps=symbol_ps, substeps=substeps, mask_seed=mask_seed,
        noise_rel=readout_noise, **kwargs,
    )
    return X_int


def ridge_fit_predict(X_tr, y_tr, X_te, reg_grid=(1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)):
    """Select ridge regularization on validation slice of training data, evaluate on held-out test."""
    n_val = max(len(X_tr) // 5, 20)
    mu = X_tr[:-n_val].mean(axis=0)
    sd = X_tr[:-n_val].std(axis=0) + 1e-12
    X1 = (X_tr[:-n_val] - mu) / sd
    Xv = (X_tr[-n_val:] - mu) / sd
    y1, yv = y_tr[:-n_val], y_tr[-n_val:]
    y1_m = y1.mean()

    best_reg, best_mse = reg_grid[0], np.inf
    eye = np.eye(X1.shape[1])
    for r in reg_grid:
        w = np.linalg.solve(X1.T @ X1 + r * eye, X1.T @ (y1 - y1_m))
        pred_v = Xv @ w + y1_m
        mse = float(np.mean((pred_v - yv) ** 2))
        if mse < best_mse:
            best_mse, best_reg = mse, r

    mu_f = X_tr.mean(axis=0)
    sd_f = X_tr.std(axis=0) + 1e-12
    Xf_tr = (X_tr - mu_f) / sd_f
    Xf_te = (X_te - mu_f) / sd_f
    yf_m = y_tr.mean()
    w = np.linalg.solve(Xf_tr.T @ Xf_tr + best_reg * eye, Xf_tr.T @ (y_tr - yf_m))
    return Xf_te @ w + yf_m


def eval_memory_capacity(X_mat, u_seq, n_wash, n_tr, delays):
    r2 = np.zeros(len(delays))
    for i, k in enumerate(delays):
        target = np.roll(u_seq, k)
        pred = ridge_fit_predict(
            X_mat[n_wash:n_wash + n_tr], target[n_wash:n_wash + n_tr], X_mat[n_wash + n_tr:]
        )
        yte = target[n_wash + n_tr:]
        corr = float(np.corrcoef(pred, yte)[0, 1])
        r2[i] = corr ** 2 if np.isfinite(corr) else 0.0
    return r2


def eval_delayed_xor(X_mat, bits, n_wash, n_tr, xor_delays=(1, 2, 3)):
    accs = []
    for d in xor_delays:
        y_xor = (bits ^ np.roll(bits, d)).astype(float)
        pred = ridge_fit_predict(
            X_mat[n_wash:n_wash + n_tr], y_xor[n_wash:n_wash + n_tr], X_mat[n_wash + n_tr:]
        )
        accs.append(float(np.mean((pred >= 0.5) == y_xor[n_wash + n_tr:])))
    return accs


def generate_narma10(rng, n_len=2200):
    u = rng.uniform(0.0, 0.5, size=n_len)
    y = np.zeros(n_len)
    for t in range(10, n_len):
        y[t] = (
            0.3 * y[t - 1]
            + 0.05 * y[t - 1] * np.sum(y[t - 10:t])
            + 1.5 * u[t - 10] * u[t - 1]
            + 0.1
        )
    u_enc = (u - 0.25) / 0.25
    return u, u_enc, y


def eval_narma10_nmse(X_mat, y_narma, n_wash=200, n_tr=1400):
    pred = ridge_fit_predict(
        X_mat[n_wash:n_wash + n_tr], y_narma[n_wash:n_wash + n_tr], X_mat[n_wash + n_tr:]
    )
    y_te = y_narma[n_wash + n_tr:]
    nmse = float(np.mean((pred - y_te) ** 2) / np.var(y_te))
    return nmse, float(np.sqrt(nmse)), pred, y_te


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 0. Verify CW consistency (unified phase + split AMZI delays vs exact transfer matrix)
    cw_check = verify_cw_consistency(substeps=10)

    rng = np.random.default_rng(2026)

    # 1. Impulse response (visual fading memory check)
    u_imp = np.zeros(25)
    u_imp[2] = 1.0
    _, X_imp = run_honeycomb_reservoir_both(u_imp, 1.0, 1.0, noise_rel=0.0)
    _, X_base = run_honeycomb_reservoir_both(np.zeros(25), 1.0, 1.0, noise_rel=0.0)
    imp_envelope = np.linalg.norm(X_imp - X_base, axis=1)
    imp_envelope = imp_envelope / (np.max(imp_envelope) + 1e-15)

    # 2. Memory Capacity (k = 1..10): report BOTH I/Q and Intensity + topology ablations
    n_wash, n_tr, n_te = 100, 900, 500
    n_tot = n_wash + n_tr + n_te
    u_mc = rng.uniform(-1.0, 1.0, size=n_tot)
    delays = np.arange(1, 11)

    mc_configs = {
        "Linear": dict(n2_scale=0.0, tpa_scale=0.0),
        "Kerr only": dict(n2_scale=1.0, tpa_scale=0.0),
        "Kerr+TPA": dict(n2_scale=1.0, tpa_scale=1.0),
        "Kerr+TPA (cross=0)": dict(n2_scale=1.0, tpa_scale=1.0, cross_factor=0.0),
        "Acyclic tree (Kerr+TPA)": dict(n2_scale=1.0, tpa_scale=1.0, edge_mask=ACYCLIC_MASK),
        "Disconnected 4 rings (Kerr+TPA)": dict(
            n2_scale=1.0, tpa_scale=1.0, edge_mask=np.zeros(len(EDGES)), obs_ports=DISC_OBS_PORTS
        ),
    }
    mc_results = {}
    r2_store = {}
    for label, kw in mc_configs.items():
        X_iq, X_int = run_honeycomb_reservoir_both(u_mc, noise_rel=5e-4, **kw)
        r2_iq = eval_memory_capacity(X_iq, u_mc, n_wash, n_tr, delays)
        r2_int = eval_memory_capacity(X_int, u_mc, n_wash, n_tr, delays)
        mc_results[label] = {
            "MC_IQ": float(np.sum(r2_iq)),
            "MC_Intensity": float(np.sum(r2_int)),
            "r2_IQ": r2_iq.tolist(),
            "r2_Intensity": r2_int.tolist(),
        }
        r2_store[label] = (r2_iq, r2_int)
        print(
            f"[RC Memory Capacity | {label:32s}] MC(I/Q) = {np.sum(r2_iq):.2f} | MC(Int) = {np.sum(r2_int):.2f}",
            flush=True,
        )

    # 3. Temporal Delayed-XOR (d = 1, 2, 3): ALL models & BOTH I/Q and Intensity readouts
    bits = rng.integers(0, 2, size=n_tot)
    u_bits = 2.0 * bits - 1.0
    xor_delays = [1, 2, 3]
    dxor_acc = {}
    for label, kw in mc_configs.items():
        X_iq, X_int = run_honeycomb_reservoir_both(u_bits, noise_rel=5e-4, **kw)
        acc_iq = eval_delayed_xor(X_iq, bits, n_wash, n_tr, xor_delays)
        acc_int = eval_delayed_xor(X_int, bits, n_wash, n_tr, xor_delays)
        dxor_acc[f"{label} (I/Q)"] = acc_iq
        dxor_acc[f"{label} (Intensity)"] = acc_int
        print(
            f"[RC Delayed-XOR d=1,2,3 | {label:32s}] I/Q = {[round(x*100,1) for x in acc_iq]}% | "
            f"Int = {[round(x*100,1) for x in acc_int]}%",
            flush=True,
        )

    # 4. Delay-model sensitivity check (split physical arms vs uniform_avg vs uniform_1p5ps)
    delay_sensitivity = {}
    for dmode in ("split", "uniform_avg", "uniform_1p5ps"):
        X_mc_iq, X_mc_int = run_honeycomb_reservoir_both(u_mc, 1.0, 1.0, noise_rel=5e-4, delay_mode=dmode)
        X_bx_iq, X_bx_int = run_honeycomb_reservoir_both(u_bits, 1.0, 1.0, noise_rel=5e-4, delay_mode=dmode)
        mc_iq_d = float(np.sum(eval_memory_capacity(X_mc_iq, u_mc, n_wash, n_tr, delays)))
        mc_int_d = float(np.sum(eval_memory_capacity(X_mc_int, u_mc, n_wash, n_tr, delays)))
        dx_iq_d = eval_delayed_xor(X_bx_iq, bits, n_wash, n_tr, xor_delays)
        dx_int_d = eval_delayed_xor(X_bx_int, bits, n_wash, n_tr, xor_delays)
        delay_sensitivity[dmode] = {
            "MC_IQ": mc_iq_d, "MC_Intensity": mc_int_d,
            "dxor_IQ": dx_iq_d, "dxor_Intensity": dx_int_d,
        }
        print(
            f"[Delay Sensitivity | {dmode:14s}] MC(I/Q)={mc_iq_d:.2f}, MC(Int)={mc_int_d:.2f}, "
            f"dXOR(I/Q)={[round(x*100,1) for x in dx_iq_d]}%",
            flush=True,
        )

    # 5. NARMA-10: 10 independent seeds for statistical robustness + topology & lag-regression baselines
    narma_seeds = [2026 + s for s in range(10)]
    narma_models = {
        "Linear": dict(n2_scale=0.0, tpa_scale=0.0),
        "Kerr only": dict(n2_scale=1.0, tpa_scale=0.0),
        "Kerr+TPA": dict(n2_scale=1.0, tpa_scale=1.0),
        "Acyclic tree (Kerr+TPA)": dict(n2_scale=1.0, tpa_scale=1.0, edge_mask=ACYCLIC_MASK),
        "Disconnected 4 rings (Kerr+TPA)": dict(
            n2_scale=1.0, tpa_scale=1.0, edge_mask=np.zeros(len(EDGES)), obs_ports=DISC_OBS_PORTS
        ),
    }
    narma_seed_nmse = {f"{k} (I/Q)": [] for k in narma_models}
    narma_seed_nmse.update({f"{k} (Intensity)": [] for k in narma_models})
    narma_seed_nmse["Direct input-lag linear regression (10 lags)"] = []
    narma_seed_nmse["Instantaneous input u(n) only"] = []

    first_seed_preds = {}
    first_seed_target = None

    for s_idx, seed in enumerate(narma_seeds):
        rng_s = np.random.default_rng(seed)
        u_na, u_enc, y_na = generate_narma10(rng_s, n_len=2200)
        # Direct linear lag baselines
        X_lags10 = np.column_stack([np.roll(u_na, k) for k in range(1, 11)])
        nmse_lag, _, _, y_te_na = eval_narma10_nmse(X_lags10, y_na)
        narma_seed_nmse["Direct input-lag linear regression (10 lags)"].append(nmse_lag)
        nmse_inst, _, _, _ = eval_narma10_nmse(u_na[:, None], y_na)
        narma_seed_nmse["Instantaneous input u(n) only"].append(nmse_inst)

        if s_idx == 0:
            first_seed_target = y_te_na

        for label, kw in narma_models.items():
            X_iq, X_int = run_honeycomb_reservoir_both(u_enc, pin_w=0.06, noise_rel=2e-4, **kw)
            nm_iq, _, pr_iq, _ = eval_narma10_nmse(X_iq, y_na)
            nm_int, _, pr_int, _ = eval_narma10_nmse(X_int, y_na)
            narma_seed_nmse[f"{label} (I/Q)"].append(nm_iq)
            narma_seed_nmse[f"{label} (Intensity)"].append(nm_int)
            if s_idx == 0:
                first_seed_preds[f"{label} (I/Q)"] = pr_iq
                first_seed_preds[f"{label} (Intensity)"] = pr_int

    narma_summary = {}
    print("[RC NARMA-10 | 10-seed statistics (mean ± std)]", flush=True)
    for k, vals in narma_seed_nmse.items():
        arr = np.asarray(vals, dtype=float)
        narma_summary[k] = {
            "NMSE": float(np.mean(arr)),
            "NMSE_std": float(np.std(arr, ddof=1)),
            "NRMSE": float(np.mean(np.sqrt(arr))),
            "NRMSE_std": float(np.std(np.sqrt(arr), ddof=1)),
            "seed0_NMSE": float(arr[0]),
            "all_seeds_NMSE": arr.tolist(),
        }
        print(
            f"  {k:44s}: NMSE = {arr.mean():.4f} +/- {arr.std(ddof=1):.4f} "
            f"(NRMSE = {np.sqrt(arr).mean():.4f})",
            flush=True,
        )

    # Paired delta statistics (Kerr+TPA vs Linear across the 10 identical sequences)
    d_iq = np.array(narma_seed_nmse["Kerr+TPA (I/Q)"]) - np.array(narma_seed_nmse["Linear (I/Q)"])
    d_int = np.array(narma_seed_nmse["Kerr+TPA (Intensity)"]) - np.array(narma_seed_nmse["Linear (Intensity)"])
    paired_deltas = {
        "Kerr+TPA_minus_Linear_IQ_mean": float(d_iq.mean()),
        "Kerr+TPA_minus_Linear_IQ_std": float(d_iq.std(ddof=1)),
        "Kerr+TPA_wins_IQ_count": int(np.sum(d_iq < 0)),
        "Kerr+TPA_minus_Linear_Int_mean": float(d_int.mean()),
        "Kerr+TPA_minus_Linear_Int_std": float(d_int.std(ddof=1)),
        "Kerr+TPA_wins_Int_count": int(np.sum(d_int < 0)),
        "n_seeds": len(narma_seeds),
    }
    print(
        f"  Paired delta IQ (Kerr+TPA - Linear):  {d_iq.mean():+.4f} +/- {d_iq.std(ddof=1):.4f} "
        f"(NL wins {paired_deltas['Kerr+TPA_wins_IQ_count']}/{len(narma_seeds)})",
        flush=True,
    )
    print(
        f"  Paired delta Int (Kerr+TPA - Linear): {d_int.mean():+.4f} +/- {d_int.std(ddof=1):.4f} "
        f"(NL wins {paired_deltas['Kerr+TPA_wins_Int_count']}/{len(narma_seeds)})",
        flush=True,
    )

    # Save backward-compatible + extended npz and json
    np.savez_compressed(
        OUT_DIR / "rc_benchmarks.npz",
        imp_envelope=imp_envelope,
        delays=delays,
        r2_lin=r2_store["Linear"][1],
        r2_nl=r2_store["Kerr+TPA"][1],
        r2_lin_iq=r2_store["Linear"][0],
        r2_nl_iq=r2_store["Kerr+TPA"][0],
        r2_kerr_iq=r2_store["Kerr only"][0],
        r2_acyclic_iq=r2_store["Acyclic tree (Kerr+TPA)"][0],
        r2_disc_iq=r2_store["Disconnected 4 rings (Kerr+TPA)"][0],
        xor_delays=np.array(xor_delays),
        dxor_lin_iq=np.array(dxor_acc["Linear (I/Q)"]),
        dxor_kerr_iq=np.array(dxor_acc["Kerr only (I/Q)"]),
        dxor_nl_iq=np.array(dxor_acc["Kerr+TPA (I/Q)"]),
        dxor_lin_int=np.array(dxor_acc["Linear (Intensity)"]),
        dxor_kerr_int=np.array(dxor_acc["Kerr only (Intensity)"]),
        dxor_nl_int=np.array(dxor_acc["Kerr+TPA (Intensity)"]),
        narma_target=first_seed_target,
        narma_pred_lin=first_seed_preds["Linear (I/Q)"],
        narma_pred_nl_iq=first_seed_preds["Kerr+TPA (I/Q)"],
        narma_pred_nl_int=first_seed_preds["Kerr+TPA (Intensity)"],
    )
    rc_summary = {
        "model_notes": "Unified port phase (W=[1,1,1], m=0 mod 3) + split physical AMZI arm delays (0.560/1.087 ps).",
        "baud_rate_Gbaud": 40.0,
        "symbol_period_ps": 25.0,
        "photon_lifetime_ps": TAU_PH * 1e12,
        "amzi_tau_lower_ps": TAU_LOWER * 1e12,
        "amzi_tau_upper_ps": TAU_UPPER * 1e12,
        "amzi_delta_tau_ps": DELTA_TAU_MZI * 1e12,
        "cw_consistency_check": cw_check,
        "linear_memory_capacity": mc_results["Linear"]["MC_Intensity"],
        "kerr_tpa_memory_capacity": mc_results["Kerr+TPA"]["MC_Intensity"],
        "linear_memory_capacity_iq": mc_results["Linear"]["MC_IQ"],
        "kerr_tpa_memory_capacity_iq": mc_results["Kerr+TPA"]["MC_IQ"],
        "r2_kerr_tpa_by_delay": mc_results["Kerr+TPA"]["r2_Intensity"],
        "memory_capacity_all": mc_results,
        "delayed_xor_accuracy": dxor_acc,
        "delay_sensitivity": delay_sensitivity,
        "narma10": narma_summary,
        "narma10_paired_deltas": paired_deltas,
    }
    (OUT_DIR / "rc_verification_summary.json").write_text(json.dumps(rc_summary, indent=2) + "\n", encoding="utf-8")
    print("Saved revised rc_benchmarks.npz and rc_verification_summary.json", flush=True)


if __name__ == "__main__":
    main()
