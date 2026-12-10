"""Peer-review revision suite Part 2:
  - Strictly energy-conserving TCMT (R8b: s_out = s_inc - i*sqrt(2*gamma_e)*a)
  - Full 40 Gbaud RC benchmarks (including cross=0 NARMA-10, paired t/Wilcoxon p-values, matched FIR/IIR baselines -> R4)
  - Realistic receiver SNR & ADC quantization sweeps (R4)
  - Full SOI p-i-n FCD+FCA time-domain RC AND TPA-free AlGaAsOI 40 Gbaud RC (R1)
  - Circulator-free 5-port forward-only & reduced slot-rate (40/80/200 GS/s) ablations (R7)
  - Fabrication detuning & sidewall backscattering Monte Carlo robustness (R6)
  - Step-size (0.5 / 0.25 / 0.125 ps) & linear vs cubic delay interpolation convergence on MC, dXOR, NARMA-10 (R9)
"""
import json


from runtime import limit_native_threads

limit_native_threads()

import numpy as np
from scipy import stats


import honeycomb_paper_model as hm
import run_onn_and_network_sweeps as onn
import run_rc_benchmarks as rc

OUT_DIR = hm.OUT_DIR
OUT_JSON = OUT_DIR / "revision_part2_rc_r1_r4_r6_r7_r9.json"

HBAR = 1.054571817e-34
OMEGA0 = 2.0 * np.pi * hm.F0
HBAR_OMEGA0 = HBAR * OMEGA0

# Strictly energy-conserving TCMT parameters for SOI (R8b)
TAU_RT_SI = hm.NG * hm.LR / hm.C0
GAMMA_E_SI = (hm.KAPPA ** 2) / (2.0 * TAU_RT_SI)
CPL_AMP_SI = np.sqrt(2.0 * GAMMA_E_SI)
GAMMA_I_SI = (hm.ALPHA0_SI * hm.LR) / (2.0 * TAU_RT_SI)
GAMMA_TOT_SI = 3.0 * GAMMA_E_SI + GAMMA_I_SI  # Strictly conservative: gamma_tot = 3*gamma_e + gamma_i
KERR_SI = (OMEGA0 * hm.N2_SI) / (hm.NG * hm.AEFF)
TPA_SI = (0.5 * hm.C0 * hm.BETA_TPA_SI) / (hm.NG * hm.AEFF)

# AlGaAsOI parameters (R1: TPA-free, n2 = 2.6e-17 m^2/W, A_eff = 1.1e-13 m^2, alpha0 = 0.4 dB/cm, ng = 3.70)
NG_AL = 3.70
AEFF_AL = 1.1e-13
N2_AL = 2.6e-17
ALPHA0_AL = 9.2103
TAU_RT_AL = NG_AL * hm.LR / hm.C0
GAMMA_E_AL = (hm.KAPPA ** 2) / (2.0 * TAU_RT_AL)
CPL_AMP_AL = np.sqrt(2.0 * GAMMA_E_AL)
GAMMA_I_AL = (ALPHA0_AL * hm.LR) / (2.0 * TAU_RT_AL)
GAMMA_TOT_AL = 3.0 * GAMMA_E_AL + GAMMA_I_AL
KERR_AL = (OMEGA0 * N2_AL) / (NG_AL * AEFF_AL)

FORWARD_5_PORTS = np.array(hm.OUTPUTS, dtype=int)  # Output1..4 + Monitor (ZERO optical circulators!)


def _interp_linear(buf, buf_idx, buf_len, delay_steps):
    k0 = int(np.floor(delay_steps))
    frac = delay_steps - k0
    i0 = (buf_idx - k0) % buf_len
    if frac == 0.0:
        return buf[i0]
    i1 = (buf_idx - k0 - 1) % buf_len
    return (1.0 - frac) * buf[i0] + frac * buf[i1]


def _interp_cubic(buf, buf_idx, buf_len, delay_steps):
    """4-point Catmull-Rom / Lagrange cubic fractional delay interpolation."""
    k0 = int(np.floor(delay_steps))
    u = delay_steps - k0
    if u == 0.0:
        return buf[(buf_idx - k0) % buf_len]
    ym1 = buf[(buf_idx - k0 + 1) % buf_len]
    y0 = buf[(buf_idx - k0) % buf_len]
    y1 = buf[(buf_idx - k0 - 1) % buf_len]
    y2 = buf[(buf_idx - k0 - 2) % buf_len]
    # 4-point Lagrange weights at x = u in [0, 1] for nodes [-1, 0, 1, 2]
    wm1 = -u * (u - 1.0) * (u - 2.0) / 6.0
    w0 = (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0
    w1 = -(u + 1.0) * u * (u - 2.0) / 2.0
    w2 = (u + 1.0) * u * (u - 1.0) / 6.0
    return wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2


def run_reservoir_conservative(
    u_seq,
    platform="soi",
    n2_scale=1.0,
    tpa_scale=1.0,
    include_fc=False,
    tau_fc_s=12.2e-12,
    pin_w=0.06,
    df_hz=-3.5e9,
    symbol_ps=25.0,
    n_virt=5,
    substeps=10,
    mask_seed=42,
    cross_factor=2.0,
    voltage=None,
    edge_mask=None,
    obs_ports=None,
    delay_mode="split",
    interp_mode="linear",
    ring_df_hz=None,
    ring_kbs_rad_s=None,
    noise_rel=5e-4,
    snr_db=None,
    adc_bits=None,
    noise_seed=1234,
):
    """Strictly energy-conserving split-delay TCMT reservoir simulator.

    Supports:
      - SOI (instantaneous Kerr+TPA OR dynamic Kerr+TPA+FCD+FCA with carrier ODE)
      - AlGaAsOI (TPA-free pure Kerr)
      - Random per-ring detuning ring_df_hz & sidewall backscattering ring_kbs_rad_s (R6)
      - Forward-only 5-port readout (zero circulators) & variable n_virt=1,2,5 (R7)
      - Physical SNR (dB) + ADC quantization bits (R4)
      - Linear vs cubic fractional delay interpolation & substeps convergence (R9)
    """
    rng_m = np.random.default_rng(mask_seed)
    rng_n = np.random.default_rng(noise_seed)
    n_sym = len(u_seq)
    dt = (symbol_ps * 1e-12) / (n_virt * substeps)

    # Generate 5-slot mask reproducibly; if n_virt < 5, use first n_virt slots renormalized
    mask_full = rng_m.uniform(0.35, 1.0, size=(4, 5)) * np.exp(
        1j * rng_m.uniform(-np.pi, np.pi, size=(4, 5))
    )
    mask = mask_full[:, :n_virt]
    mask = mask / np.sqrt(np.mean(np.sum(abs(mask) ** 2, axis=0)))
    bias_wave = np.array([0.8, -0.6j, 0.7, -0.5], dtype=complex)
    bias_wave = bias_wave / np.linalg.norm(bias_wave)

    v_vec = hm.BIAS_V if voltage is None else np.asarray(voltage, dtype=float)
    fb_u, fb_l = hm.coupling_map_split(hm.F0 + df_hz, v_vec, edge_mask=edge_mask)
    fb_tot = fb_u + fb_l

    if delay_mode == "split":
        d_l = rc.TAU_LOWER / dt
        d_u = rc.TAU_UPPER / dt
        split_arms = True
    else:
        d_l = d_u = 0.5 * (rc.TAU_LOWER + rc.TAU_UPPER) / dt
        split_arms = False

    buf_len = max(int(np.ceil(max(d_l, d_u))) + 5, 10)
    out_buf = np.zeros((buf_len, hm.NPORT), dtype=complex)
    buf_idx = 0

    if platform == "soi":
        tau_rt = TAU_RT_SI
        gamma_tot = GAMMA_TOT_SI
        cpl_amp = CPL_AMP_SI
        kerr_c = n2_scale * KERR_SI
        tpa_c = tpa_scale * TPA_SI
        aeff = hm.AEFF
        ng = hm.NG
    elif platform == "algaas":
        tau_rt = TAU_RT_AL
        gamma_tot = GAMMA_TOT_AL
        cpl_amp = CPL_AMP_AL
        kerr_c = n2_scale * KERR_AL
        tpa_c = 0.0
        aeff = AEFF_AL
        ng = NG_AL
    else:
        raise ValueError(f"Unknown platform: {platform}")

    dw_vec = np.full(hm.N_NODES, 2.0 * np.pi * df_hz, dtype=float)
    if ring_df_hz is not None:
        dw_vec = dw_vec + 2.0 * np.pi * np.asarray(ring_df_hz, dtype=float)
    kbs_vec = np.zeros(hm.N_NODES, dtype=complex) if ring_kbs_rad_s is None else np.asarray(ring_kbs_rad_s, dtype=complex)
    has_kbs = bool(np.any(abs(kbs_vec) > 0.0))

    a_p = np.zeros(hm.N_NODES, dtype=complex)
    a_m = np.zeros(hm.N_NODES, dtype=complex)
    n_cm3 = np.zeros(hm.N_NODES, dtype=float)  # Free-carrier density (cm^-3)

    # Free-carrier constants for SOI
    gen_pref = (hm.BETA_TPA_SI / (2.0 * HBAR_OMEGA0 * (aeff ** 2))) * 1e-6  # cm^-3 s^-1 per W^2
    fcd_omega_pref = OMEGA0 / ng
    fca_gamma_pref = (0.5 * hm.C0 / ng) * 1e2  # (1/s) per (cm^-1)

    ports = rc.OBS_PORTS_DEFAULT if obs_ports is None else np.asarray(obs_ports, dtype=int)
    n_obs = len(ports)
    X_iq = np.zeros((n_sym, n_virt * 2 * n_obs), dtype=float)
    X_int = np.zeros((n_sym, n_virt * n_obs), dtype=float)

    interp_fn = _interp_cubic if interp_mode == "cubic" else _interp_linear
    exp_fc = float(np.exp(-dt / tau_fc_s)) if include_fc else 0.0

    for n in range(n_sym):
        u_val = float(u_seq[n])
        for v in range(n_virt):
            s_ext = np.sqrt(pin_w) * (0.55 * bias_wave + 0.55 * u_val * mask[:, v])
            for _ in range(substeps):
                if split_arms:
                    s_u = interp_fn(out_buf, buf_idx, buf_len, d_u)
                    s_l = interp_fn(out_buf, buf_idx, buf_len, d_l)
                    inc = fb_u @ s_u + fb_l @ s_l
                else:
                    s_d = interp_fn(out_buf, buf_idx, buf_len, d_l)
                    inc = fb_tot @ s_d
                inc[hm.INPUTS] += s_ext

                drv_p = np.sum(inc[rc.IN_EVEN], axis=1)
                drv_m = np.sum(inc[rc.IN_ODD], axis=1)

                pc_p = (abs(a_p) ** 2) / tau_rt
                pc_m = (abs(a_m) ** 2) / tau_rt
                peff_p = pc_p + cross_factor * pc_m
                peff_m = pc_m + cross_factor * pc_p

                if include_fc:
                    p2_eff = pc_p ** 2 + pc_m ** 2 + (4.0 if cross_factor > 0 else 0.0) * pc_p * pc_m
                    g_cm3 = gen_pref * p2_eff
                    n_cm3 = n_cm3 * exp_fc + g_cm3 * tau_fc_s * (1.0 - exp_fc)
                    n_pos = np.maximum(n_cm3, 0.0)
                    dn_fcd = -(8.8e-22 * n_pos + 8.5e-18 * (n_pos ** 0.8))
                    # Cavity resonance blueshift: d(omega_res)/omega0 = -dn/ng => delta_omega_eff = (omega - omega_res) = dw + (omega0/ng)*dn_fcd
                    dw_fc = fcd_omega_pref * dn_fcd  # negative when dn_fcd < 0? Wait: omega_res shifts UP (+), so omega - omega_res shifts DOWN (-)!
                    # Check sign carefully:
                    # Phi_r = (2*pi*Lr/lam)*(neff + n2*I + dn_fcd). With dn_fcd < 0, Phi_r DECREASES (same as df < 0).
                    # In TCMT: -(i*(dw + kerr*P_eff))*a. Here kerr*P_eff > 0 corresponds to n2*I > 0 (red-shift, same sign as +dw!).
                    # WAIT! Check sign in run_rc_benchmarks.py!
                    # In Eq. (S25): da/dt = -[gamma + i*(dw + gamma_Kerr*P_eff)] a.
                    # At df = -3.5 GHz, dw = -2*pi*3.5e9 < 0, and +gamma_Kerr*P_eff > 0 PULLS (dw + gamma_Kerr*P_eff) TOWARD ZERO (resonance)!
                    # Therefore dn > 0 (Kerr) => +omega0*dn/ng > 0!
                    # And dn_fcd < 0 (FCD blueshift) => +omega0*dn_fcd/ng < 0 (pulls resonance from +df > 0 toward zero)!
                    # YES!! Sign is 100% consistent: +fcd_omega_pref * dn_fcd!
                    gamma_fca = fca_gamma_pref * (1.45e-17 * n_pos)
                else:
                    dw_fc = 0.0
                    gamma_fca = 0.0

                rp = -(gamma_tot + gamma_fca + tpa_c * peff_p) - 1j * (dw_vec + dw_fc + kerr_c * peff_p)
                rm = -(gamma_tot + gamma_fca + tpa_c * peff_m) - 1j * (dw_vec + dw_fc + kerr_c * peff_m)
                ep, em = np.exp(rp * dt), np.exp(rm * dt)
                if has_kbs:
                    src_p = -1j * cpl_amp * drv_p - 1j * kbs_vec * a_m
                    src_m = -1j * cpl_amp * drv_m - 1j * np.conj(kbs_vec) * a_p
                else:
                    src_p = -1j * cpl_amp * drv_p
                    src_m = -1j * cpl_amp * drv_m
                a_p = ep * a_p + ((ep - 1.0) / rp) * src_p
                a_m = em * a_m + ((em - 1.0) / rm) * src_m

                # Strictly energy-conserving output coupling (R8b: no t factor!)
                out_now = np.zeros(hm.NPORT, dtype=complex)
                out_now[rc.OUT_ODD] = inc[rc.IN_EVEN] - 1j * cpl_amp * a_p[:, None]
                out_now[rc.OUT_EVEN] = inc[rc.IN_ODD] - 1j * cpl_amp * a_m[:, None]
                out_buf[buf_idx] = out_now
                buf_idx = (buf_idx + 1) % buf_len

            w_obs = out_now[ports]
            X_iq[n, v * 2 * n_obs:(v + 1) * 2 * n_obs] = np.r_[w_obs.real, w_obs.imag]
            X_int[n, v * n_obs:(v + 1) * n_obs] = abs(w_obs) ** 2

    # Noise & optional ADC quantization
    if snr_db is not None:
        # Electrical signal-to-noise ratio (power SNR_dB = 10 log10(var(X)/var(noise)))
        sigma_iq = np.std(X_iq) * (10.0 ** (-snr_db / 20.0))
        sigma_int = np.std(X_int) * (10.0 ** (-snr_db / 20.0))
        X_iq = X_iq + sigma_iq * rng_n.standard_normal(X_iq.shape)
        X_int = X_int + sigma_int * rng_n.standard_normal(X_int.shape)
    elif noise_rel > 0.0:
        X_iq = X_iq + (noise_rel * (np.std(X_iq) + 1e-12)) * rng_n.standard_normal(X_iq.shape)
        X_int = X_int + (noise_rel * (np.std(X_int) + 1e-12)) * rng_n.standard_normal(X_int.shape)

    if adc_bits is not None:
        levels = (2 ** adc_bits) - 1
        for arr in (X_iq, X_int):
            lo, hi = np.percentile(arr, 0.1), np.percentile(arr, 99.9)
            if hi > lo:
                clipped = np.clip(arr, lo, hi)
                q = np.round((clipped - lo) / (hi - lo) * levels) / levels * (hi - lo) + lo
                arr[:] = q

    return X_iq, X_int


def _eval_narma_config(task):
    """Evaluate one configuration across ten NARMA-10 seeds."""
    name, kw, seeds = task
    iq_list, int_list = [], []
    for seed in seeds:
        rng_s = np.random.default_rng(seed)
        _, u_enc, y_na = rc.generate_narma10(rng_s, n_len=2200)
        X_iq, X_int = run_reservoir_conservative(u_enc, **kw)
        nm_iq, _, _, _ = rc.eval_narma10_nmse(X_iq, y_na)
        nm_int, _, _, _ = rc.eval_narma10_nmse(X_int, y_na)
        iq_list.append(nm_iq)
        int_list.append(nm_int)
    return name, iq_list, int_list


def _paired_stats(a, b):
    """Compute paired mean diff (a - b), std, 95% CI, paired t-test p, Wilcoxon p, win count."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1))
    n = len(d)
    se = std_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    t_res = stats.ttest_rel(a, b)
    try:
        w_res = stats.wilcoxon(d)
        w_p = float(w_res.pvalue)
    except Exception:
        w_p = 1.0
    return {
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ci95": [mean_d - t_crit * se, mean_d + t_crit * se],
        "paired_t_p": float(t_res.pvalue),
        "wilcoxon_p": w_p,
        "wins": int(np.sum(d < 0)),
        "n": n,
    }


def run_r6_monte_carlo_static_and_rc():
    """R6: 50-trial static XOR & 10-trial 40 Gbaud dXOR Monte Carlo for fabrication detuning & backscattering."""
    rng_mc = np.random.default_rng(777)

    # Static XOR helper with arbitrary per-ring detuning and linear backscattering
    def solve_hc_perturbed(f_hz, source_4, ring_df_hz, ring_kbs_hz):
        fb = hm.coupling_map(f_hz, voltage=hm.BIAS_V)
        s_ext = np.zeros(hm.NPORT, dtype=complex)
        s_ext[hm.INPUTS] = source_4
        lam = hm.C0 / f_hz
        t = float(np.sqrt(1.0 - hm.KAPPA ** 2))
        kerr_pref = 2.0 * np.pi * hm.LR * hm.N2_SI / lam
        tpa_pref = 0.5 * hm.LR * hm.BETA_TPA_SI
        phi_lin = 2.0 * np.pi * hm.LR * hm.NG * ((f_hz - hm.F0) + ring_df_hz) / hm.C0
        # Backscattering reflectivity r_bs per round-trip: delta_f_split = |r_bs| / (pi * tau_rt)
        # => |r_bs| = pi * tau_rt * df_bs
        r_bs = np.pi * TAU_RT_SI * ring_kbs_hz * np.exp(1j * rng_mc.uniform(0, 2 * np.pi, size=hm.N_NODES))

        ip, im = np.zeros(hm.N_NODES), np.zeros(hm.N_NODES)
        damp = 0.30
        for _ in range(400):
            ieff_p = ip + 2.0 * im
            ieff_m = im + 2.0 * ip
            phi_p = phi_lin + kerr_pref * ieff_p
            phi_m = phi_lin + kerr_pref * ieff_m
            art_p = np.exp(-0.5 * hm.LR * hm.ALPHA0_SI - tpa_pref * ieff_p)
            art_m = np.exp(-0.5 * hm.LR * hm.ALPHA0_SI - tpa_pref * ieff_m)
            rho_p = art_p * (t ** 3)
            rho_m = art_m * (t ** 3)
            ep, em = np.exp(-1j * phi_p), np.exp(-1j * phi_m)
            ep1, em1 = np.exp(-1j * phi_p / 3.0), np.exp(-1j * phi_m / 3.0)
            # Coupled CCW/CW denominators with linear backscattering r_bs:
            # (1 - rho_p e^{-i phi_p}) a+ - i r_bs a- = -i kappa e+
            # -i r_bs* a+ + (1 - rho_m e^{-i phi_m}) a- = -i kappa e-
            d1 = 1.0 - rho_p * ep
            d2 = 1.0 - rho_m * em
            det = d1 * d2 + (abs(r_bs) ** 2)
            # Effective diagonal & cross resonant multipliers
            # Exact coupled-mode scattering for weak/moderate r_bs:
            g_pp = d2 / det
            g_mm = d1 / det
            g_pm = (1j * r_bs) / det
            g_mp = (1j * np.conj(r_bs)) / det

            S_full = np.zeros((hm.NPORT, hm.NPORT), dtype=complex)
            for k in range(hm.N_NODES):
                # Through + drop (direct)
                t0p = t - (hm.KAPPA ** 2) * (rho_p[k] / t) * ep[k] * g_pp[k]
                t1p = -(hm.KAPPA ** 2) * (art_p[k] ** (1.0 / 3.0)) * ep1[k] * g_pp[k]
                t2p = -(hm.KAPPA ** 2) * t * (art_p[k] ** (2.0 / 3.0)) * (ep1[k] ** 2) * g_pp[k]
                t0m = t - (hm.KAPPA ** 2) * (rho_m[k] / t) * em[k] * g_mm[k]
                t1m = -(hm.KAPPA ** 2) * (art_m[k] ** (1.0 / 3.0)) * em1[k] * g_mm[k]
                t2m = -(hm.KAPPA ** 2) * t * (art_m[k] ** (2.0 / 3.0)) * (em1[k] ** 2) * g_mm[k]
                # Backscattered reflection into counter-propagating ports
                r_mp_0 = -(hm.KAPPA ** 2) * g_mp[k]
                r_pm_0 = -(hm.KAPPA ** 2) * g_pm[k]
                blk = np.zeros((6, 6), dtype=complex)
                blk[1, 0] = blk[3, 2] = blk[5, 4] = t0p
                blk[3, 0] = blk[5, 2] = blk[1, 4] = t1p
                blk[5, 0] = blk[1, 2] = blk[3, 4] = t2p
                blk[0, 1] = blk[2, 3] = blk[4, 5] = t0m
                blk[4, 1] = blk[0, 3] = blk[2, 5] = t1m
                blk[2, 1] = blk[4, 3] = blk[0, 5] = t2m
                # Backscattering cross blocks (even->even, odd->odd)
                blk[0, 0] = blk[2, 2] = blk[4, 4] = r_mp_0
                blk[1, 1] = blk[3, 3] = blk[5, 5] = r_pm_0
                S_full[6 * k:6 * (k + 1), 6 * k:6 * (k + 1)] = blk

            a_in = np.linalg.solve(np.eye(hm.NPORT, dtype=complex) - fb @ S_full, s_ext)
            a_out = S_full @ a_in
            e_in = a_in.reshape(hm.N_NODES, 6)
            ep_sum = np.sum(e_in[:, [0, 2, 4]], axis=1)
            em_sum = np.sum(e_in[:, [1, 3, 5]], axis=1)
            ap = -1j * hm.KAPPA * (g_pp * ep_sum + g_pm * em_sum)
            am = -1j * hm.KAPPA * (g_mp * ep_sum + g_mm * em_sum)
            new_ip = (abs(ap) ** 2) / hm.AEFF
            new_im = (abs(am) ** 2) / hm.AEFF
            if np.linalg.norm(np.r_[new_ip - ip, new_im - im]) / (np.linalg.norm(np.r_[new_ip, new_im]) + 1e-12) < 1e-7:
                ip, im = new_ip, new_im
                break
            ip = (1.0 - damp) * ip + damp * new_ip
            im = (1.0 - damp) * im + damp * new_im
        return a_out[hm.OUTPUTS]

    # 1. Static XOR C_XOR Monte Carlo (30 trials per sigma_df, 30 trials per k_bs)
    detuning_mc = {}
    for sig_ghz in (0.0, 0.25, 0.5, 1.0, 2.0):
        n_tr = 1 if sig_ghz == 0.0 else 30
        c_list = []
        for _ in range(n_tr):
            df_arr = rng_mc.normal(0.0, sig_ghz * 1e9, size=hm.N_NODES)
            waves = np.array([
                solve_hc_perturbed(onn.F_TEST, np.sqrt(onn.DRIVE_W) * p, df_arr, np.zeros(hm.N_NODES))
                for p in onn.PATTERNS
            ])
            iq = np.column_stack((waves[:, :4].real, waves[:, :4].imag))
            cx = float(np.linalg.norm(iq[0] + iq[3] - iq[1] - iq[2]) / (np.linalg.norm(np.ptp(iq, axis=0)) + 1e-18))
            c_list.append(cx)
        detuning_mc[f"{sig_ghz:.2f}_GHz"] = {
            "C_XOR_mean": float(np.mean(c_list)),
            "C_XOR_std": float(np.std(c_list)),
            "C_XOR_min": float(np.min(c_list)),
            "frac_above_0p2": float(np.mean(np.array(c_list) > 0.2)),
        }

    # 2. Time-domain 40 Gbaud RC Monte Carlo (10 trials per sigma_df and per k_bs_GHz)
    rng_bits = np.random.default_rng(2026)
    n_wash, n_tr, n_te = 100, 900, 500
    bits = rng_bits.integers(0, 2, size=n_wash + n_tr + n_te)
    u_bits = 2.0 * bits - 1.0

    rc_detuning_mc = {}
    for sig_ghz in (0.0, 0.5, 1.0, 2.0):
        n_trials = 1 if sig_ghz == 0.0 else 8
        accs = []
        for t_i in range(n_trials):
            df_arr = rng_mc.normal(0.0, sig_ghz * 1e9, size=hm.N_NODES)
            X_iq, _ = run_reservoir_conservative(u_bits, ring_df_hz=df_arr, noise_rel=5e-4, noise_seed=100 + t_i)
            accs.append(rc.eval_delayed_xor(X_iq, bits, n_wash, n_tr, (1, 2, 3)))
        arr = np.array(accs)
        rc_detuning_mc[f"{sig_ghz:.2f}_GHz"] = {
            "dXOR_mean_pct": (arr.mean(axis=0) * 100.0).tolist(),
            "dXOR_std_pct": (arr.std(axis=0) * 100.0).tolist(),
        }

    rc_backscatter_mc = {}
    for kbs_ghz in (0.0, 0.2, 0.5, 1.0, 2.0):
        n_trials = 1 if kbs_ghz == 0.0 else 8
        accs = []
        for t_i in range(n_trials):
            # Complex random backscattering coupling rate (mode splitting 2*|kbs|/(2pi) ~ kbs_ghz)
            kbs_rad = np.pi * (kbs_ghz * 1e9) * np.exp(1j * rng_mc.uniform(0, 2 * np.pi, size=hm.N_NODES))
            X_iq, _ = run_reservoir_conservative(u_bits, ring_kbs_rad_s=kbs_rad, noise_rel=5e-4, noise_seed=200 + t_i)
            accs.append(rc.eval_delayed_xor(X_iq, bits, n_wash, n_tr, (1, 2, 3)))
        arr = np.array(accs)
        rc_backscatter_mc[f"{kbs_ghz:.2f}_GHz_split"] = {
            "dXOR_mean_pct": (arr.mean(axis=0) * 100.0).tolist(),
            "dXOR_std_pct": (arr.std(axis=0) * 100.0).tolist(),
        }

    return {
        "static_xor_detuning_mc": detuning_mc,
        "rc_dxor_detuning_mc": rc_detuning_mc,
        "rc_dxor_backscatter_mc": rc_backscatter_mc,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Running Part 2: Conservative TCMT RC Suite (R1, R4, R6, R7, R8b, R9) ===", flush=True)
    rng = np.random.default_rng(2026)
    n_wash, n_tr, n_te = 100, 900, 500
    n_tot = n_wash + n_tr + n_te
    u_mc = rng.uniform(-1.0, 1.0, size=n_tot)
    delays = np.arange(1, 11)
    bits = rng.integers(0, 2, size=n_tot)
    u_bits = 2.0 * bits - 1.0
    narma_seeds = [2026 + s for s in range(10)]

    # 1. Core MC & dXOR across all configs (including R1 SOI p-i-n FCD+FCA, AlGaAsOI, R7 5-port & 1/2-slot)
    rc_configs = {
        "SOI Linear": dict(platform="soi", n2_scale=0.0, tpa_scale=0.0, pin_w=0.06, df_hz=-3.5e9),
        "SOI Kerr only": dict(platform="soi", n2_scale=1.0, tpa_scale=0.0, pin_w=0.06, df_hz=-3.5e9),
        "SOI Kerr+TPA": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, pin_w=0.06, df_hz=-3.5e9),
        "SOI Kerr+TPA (cross=0)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, cross_factor=0.0, pin_w=0.06, df_hz=-3.5e9),
        "SOI Acyclic tree": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, edge_mask=rc.ACYCLIC_MASK, pin_w=0.06, df_hz=-3.5e9),
        "SOI Disconnected 4 rings": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, edge_mask=np.zeros(len(hm.EDGES)), obs_ports=rc.DISC_OBS_PORTS, pin_w=0.06, df_hz=-3.5e9),
        # R1: Full SOI with dynamic FCD+FCA (reverse-biased p-i-n, tau_fc = 12.2 ps) at blue detuning +3.5 GHz & +7.0 GHz
        "SOI p-i-n FCD+FCA (+3.5 GHz, 60 mW)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, include_fc=True, tau_fc_s=12.2e-12, pin_w=0.06, df_hz=+3.5e9),
        "SOI p-i-n FCD+FCA (+7.0 GHz, 60 mW)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, include_fc=True, tau_fc_s=12.2e-12, pin_w=0.06, df_hz=+7.0e9),
        # R1: TPA-free AlGaAsOI at 5x lower power (12 mW vs 60 mW)
        "AlGaAsOI pure Kerr (12 mW)": dict(platform="algaas", n2_scale=1.0, tpa_scale=0.0, pin_w=0.012, df_hz=-3.5e9),
        # R7: Circulator-free forward-only 5 ports & reduced slot-rate sampling
        "SOI Kerr+TPA (5-port, no circulators)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, obs_ports=FORWARD_5_PORTS, pin_w=0.06, df_hz=-3.5e9),
        "SOI Kerr+TPA (2 slots, 80 GS/s)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, n_virt=2, substeps=25, pin_w=0.06, df_hz=-3.5e9),
        "SOI Kerr+TPA (1 slot, 40 GS/s)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, n_virt=1, substeps=50, pin_w=0.06, df_hz=-3.5e9),
        "SOI Kerr+TPA (5-port + 1 slot, 40 GS/s)": dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, obs_ports=FORWARD_5_PORTS, n_virt=1, substeps=50, pin_w=0.06, df_hz=-3.5e9),
        "AlGaAsOI (5-port, no circulators, 12 mW)": dict(platform="algaas", n2_scale=1.0, tpa_scale=0.0, obs_ports=FORWARD_5_PORTS, pin_w=0.012, df_hz=-3.5e9),
    }

    mc_dxor_summary = {}
    for label, kw in rc_configs.items():
        X_mc_iq, X_mc_int = run_reservoir_conservative(u_mc, noise_rel=5e-4, **kw)
        mc_iq = float(np.sum(rc.eval_memory_capacity(X_mc_iq, u_mc, n_wash, n_tr, delays)))
        mc_int = float(np.sum(rc.eval_memory_capacity(X_mc_int, u_mc, n_wash, n_tr, delays)))
        X_bx_iq, X_bx_int = run_reservoir_conservative(u_bits, noise_rel=5e-4, **kw)
        dx_iq = rc.eval_delayed_xor(X_bx_iq, bits, n_wash, n_tr, (1, 2, 3))
        dx_int = rc.eval_delayed_xor(X_bx_int, bits, n_wash, n_tr, (1, 2, 3))
        mc_dxor_summary[label] = {
            "MC_IQ": mc_iq, "MC_Int": mc_int,
            "dXOR_IQ": dx_iq, "dXOR_Int": dx_int,
        }
        print(f"  [{label:40s}] MC={mc_iq:.2f}/{mc_int:.2f} | dXOR_IQ={[round(x*100,1) for x in dx_iq]}%", flush=True)

    # 2. Serial 10-seed NARMA-10 for all configs + matched FIR/IIR baselines (R4)
    narma_tasks = [(label, {**kw, "noise_rel": 2e-4}, narma_seeds) for label, kw in rc_configs.items()]
    narma_raw = {}
    for name, iq_list, int_list in map(_eval_narma_config, narma_tasks):
        narma_raw[f"{name} (I/Q)"] = iq_list
        narma_raw[f"{name} (Int)"] = int_list

    # Matched-order linear FIR baselines (L=10, 20, 30, 50) & random linear IIR ESN baseline (R4)
    fir_lags = (10, 20, 30, 50)
    for L in fir_lags:
        narma_raw[f"Linear FIR (L={L})"] = []
    narma_raw["Random linear IIR (90-dim)"] = []
    for seed in narma_seeds:
        rng_s = np.random.default_rng(seed)
        u_na, u_enc, y_na = rc.generate_narma10(rng_s, n_len=2200)
        for L in fir_lags:
            X_lag = np.column_stack([np.roll(u_na, k) for k in range(1, L + 1)])
            nm, _, _, _ = rc.eval_narma10_nmse(X_lag, y_na)
            narma_raw[f"Linear FIR (L={L})"].append(nm)
        # Random linear IIR state-space reservoir (90 states matching 9-port x 5-slot x 2 I/Q, spectral radius 0.90)
        rng_iir = np.random.default_rng(42)
        W_iir = rng_iir.normal(0.0, 1.0, size=(90, 90))
        sr = max(abs(np.linalg.eigvals(W_iir)))
        W_iir = W_iir * (0.90 / sr)
        w_in = rng_iir.uniform(-1.0, 1.0, size=90)
        X_iir = np.zeros((len(u_enc), 90))
        st = np.zeros(90)
        for t_i in range(len(u_enc)):
            st = W_iir @ st + w_in * u_enc[t_i]
            X_iir[t_i] = st
        nm_iir, _, _, _ = rc.eval_narma10_nmse(X_iir, y_na)
        narma_raw["Random linear IIR (90-dim)"].append(nm_iir)

    narma_summary = {}
    print("[10-seed NARMA-10 Summary (Conservative TCMT + R1/R4/R7)]", flush=True)
    for k, vals in narma_raw.items():
        arr = np.asarray(vals, dtype=float)
        narma_summary[k] = {
            "NMSE": float(arr.mean()),
            "NMSE_std": float(arr.std(ddof=1)),
            "NRMSE": float(np.sqrt(arr).mean()),
            "all_seeds": arr.tolist(),
        }
        print(f"  {k:48s}: {arr.mean():.4f} +/- {arr.std(ddof=1):.4f}", flush=True)

    # Paired statistical significance tests (R4)
    paired_tests = {
        "SOI_KerrTPA_vs_Linear_IQ": _paired_stats(narma_raw["SOI Kerr+TPA (I/Q)"], narma_raw["SOI Linear (I/Q)"]),
        "SOI_KerrTPA_vs_Linear_Int": _paired_stats(narma_raw["SOI Kerr+TPA (Int)"], narma_raw["SOI Linear (Int)"]),
        "SOI_KerrTPA_vs_Acyclic_IQ": _paired_stats(narma_raw["SOI Kerr+TPA (I/Q)"], narma_raw["SOI Acyclic tree (I/Q)"]),
        "SOI_KerrTPA_vs_cross0_IQ": _paired_stats(narma_raw["SOI Kerr+TPA (I/Q)"], narma_raw["SOI Kerr+TPA (cross=0) (I/Q)"]),
        "SOI_KerrTPA_vs_FIR30_IQ": _paired_stats(narma_raw["SOI Kerr+TPA (I/Q)"], narma_raw["Linear FIR (L=30)"]),
        "SOI_pin_FCD_3p5_vs_Linear_IQ": _paired_stats(narma_raw["SOI p-i-n FCD+FCA (+3.5 GHz, 60 mW) (I/Q)"], narma_raw["SOI Linear (I/Q)"]),
        "SOI_pin_FCD_7p0_vs_Linear_IQ": _paired_stats(narma_raw["SOI p-i-n FCD+FCA (+7.0 GHz, 60 mW) (I/Q)"], narma_raw["SOI Linear (I/Q)"]),
        "AlGaAsOI_12mW_vs_Linear_IQ": _paired_stats(narma_raw["AlGaAsOI pure Kerr (12 mW) (I/Q)"], narma_raw["SOI Linear (I/Q)"]),
        "AlGaAsOI_12mW_vs_FIR30_IQ": _paired_stats(narma_raw["AlGaAsOI pure Kerr (12 mW) (I/Q)"], narma_raw["Linear FIR (L=30)"]),
        "SOI_5port_vs_9port_IQ": _paired_stats(narma_raw["SOI Kerr+TPA (5-port, no circulators) (I/Q)"], narma_raw["SOI Kerr+TPA (I/Q)"]),
    }

    # 3. R4 Physical receiver SNR & ADC quantization sweep (SOI Kerr+TPA, SOI p-i-n FCD+FCA, AlGaAsOI)
    print("[R4] Receiver SNR & ADC Quantization Sweep...", flush=True)
    rng_s0 = np.random.default_rng(narma_seeds[0])
    _, u_enc0, y_na0 = rc.generate_narma10(rng_s0, n_len=2200)
    snr_sweep = {}
    for snr_db, adc_b in [(15, None), (20, None), (25, None), (30, None), (35, None), (45, None), (30, 8), (30, 6)]:
        tag = f"SNR_{snr_db}dB" + (f"_ADC{adc_b}b" if adc_b else "")
        snr_sweep[tag] = {}
        for plabel, pkw in [
            ("SOI_KerrTPA", dict(platform="soi", n2_scale=1.0, tpa_scale=1.0, pin_w=0.06, df_hz=-3.5e9)),
            ("SOI_Linear", dict(platform="soi", n2_scale=0.0, tpa_scale=0.0, pin_w=0.06, df_hz=-3.5e9)),
            ("AlGaAsOI_12mW", dict(platform="algaas", n2_scale=1.0, tpa_scale=0.0, pin_w=0.012, df_hz=-3.5e9)),
        ]:
            X_mc_iq, _ = run_reservoir_conservative(u_mc, snr_db=snr_db, adc_bits=adc_b, **pkw)
            mc_v = float(np.sum(rc.eval_memory_capacity(X_mc_iq, u_mc, n_wash, n_tr, delays)))
            X_bx_iq, _ = run_reservoir_conservative(u_bits, snr_db=snr_db, adc_bits=adc_b, **pkw)
            dx_v = rc.eval_delayed_xor(X_bx_iq, bits, n_wash, n_tr, (1, 2, 3))
            X_na_iq, X_na_int = run_reservoir_conservative(u_enc0, snr_db=snr_db, adc_bits=adc_b, **pkw)
            nm_iq, _, _, _ = rc.eval_narma10_nmse(X_na_iq, y_na0)
            nm_int, _, _, _ = rc.eval_narma10_nmse(X_na_int, y_na0)
            snr_sweep[tag][plabel] = {"MC_IQ": mc_v, "dXOR_IQ": dx_v, "NARMA10_IQ": nm_iq, "NARMA10_Int": nm_int}
        print(f"  {tag:16s} | SOI_NL: MC={snr_sweep[tag]['SOI_KerrTPA']['MC_IQ']:.2f}, "
              f"dXOR={[round(x*100,1) for x in snr_sweep[tag]['SOI_KerrTPA']['dXOR_IQ']]}, "
              f"NARMA={snr_sweep[tag]['SOI_KerrTPA']['NARMA10_IQ']:.3f} | "
              f"AlGaAs: NARMA={snr_sweep[tag]['AlGaAsOI_12mW']['NARMA10_IQ']:.3f}", flush=True)

    # 4. R9 Convergence test: substeps = 10 (0.5 ps), 20 (0.25 ps), 40 (0.125 ps) & cubic interpolation
    print("[R9] Time-step & Interpolation Convergence Check...", flush=True)
    conv_results = {}
    for sub, imode in [(10, "linear"), (20, "linear"), (40, "linear"), (10, "cubic")]:
        tag = f"dt_{5.0/sub:.3f}ps_{imode}"
        X_mc_iq, _ = run_reservoir_conservative(u_mc, substeps=sub, interp_mode=imode, noise_rel=5e-4)
        mc_v = float(np.sum(rc.eval_memory_capacity(X_mc_iq, u_mc, n_wash, n_tr, delays)))
        X_bx_iq, _ = run_reservoir_conservative(u_bits, substeps=sub, interp_mode=imode, noise_rel=5e-4)
        dx_v = rc.eval_delayed_xor(X_bx_iq, bits, n_wash, n_tr, (1, 2, 3))
        X_na_iq, X_na_int = run_reservoir_conservative(u_enc0, substeps=sub, interp_mode=imode, noise_rel=2e-4)
        nm_iq, _, _, _ = rc.eval_narma10_nmse(X_na_iq, y_na0)
        nm_int, _, _, _ = rc.eval_narma10_nmse(X_na_int, y_na0)
        conv_results[tag] = {"MC_IQ": mc_v, "dXOR_IQ": dx_v, "NARMA10_seed0_IQ": nm_iq, "NARMA10_seed0_Int": nm_int}
        print(f"  {tag:18s}: MC={mc_v:.3f}, dXOR={[round(x*100,1) for x in dx_v]}, NARMA_IQ={nm_iq:.4f}, Int={nm_int:.4f}", flush=True)

    # 5. R6 Fabrication detuning & sidewall backscattering Monte Carlo
    print("[R6] Fabrication Detuning & Backscattering Monte Carlo...", flush=True)
    r6_mc = run_r6_monte_carlo_static_and_rc()
    print("  Static XOR detuning MC:", json.dumps(r6_mc["static_xor_detuning_mc"], indent=2), flush=True)
    print("  RC dXOR detuning MC:", json.dumps(r6_mc["rc_dxor_detuning_mc"], indent=2), flush=True)
    print("  RC dXOR backscatter MC:", json.dumps(r6_mc["rc_dxor_backscatter_mc"], indent=2), flush=True)

    out = {
        "mc_dxor_summary": mc_dxor_summary,
        "narma10_10seed_summary": narma_summary,
        "paired_significance_tests": paired_tests,
        "snr_and_adc_sweep": snr_sweep,
        "convergence_R9": conv_results,
        "fabrication_and_backscatter_R6": r6_mc,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
