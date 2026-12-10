"""Step 3 (Revised): Full 13-ring honeycomb network physics sweeps, real-Si Kerr/TPA
ONN XOR benchmarks (including Kerr-only, noise/power sweeps, and physical mechanism &
topology ablations).
"""
import json
from runtime import limit_native_threads

limit_native_threads()

import numpy as np

from honeycomb_paper_model import (
    AEFF, ALPHA0_SI, BETA_TPA_SI, BIAS_V, C0, DL_MZI, EDGES, F0, KAPPA,
    L4_MZI, LR, N2_SI, N_EFF_MZI, N_G_MZI, NG, OUT_DIR, TRIM_L, TRIM_N, V_PI,
    solve_honeycomb,
)

DF_TEST = -3.5e9
F_TEST = F0 + DF_TEST
DRIVE_W = 0.025
PATTERNS = np.array([
    [1.0, -1.0, -1.0, 0.4],
    [1.0, -1.0,  1.0, 0.4],
    [1.0,  1.0, -1.0, 0.4],
    [1.0,  1.0,  1.0, 0.4],
], dtype=complex)
LABELS = np.array([0, 1, 1, 0])
INPUT_JITTER = 0.01       # 1% amplitude jitter
IQ_NOISE = 3e-5           # Nominal coherent readout noise (sqrt(W))
INT_NOISE_REL = 0.005     # 0.5% relative photodetector noise for direct-detection test

# Acyclic spanning-tree mask: cuts 3 loop-closing edges (1,6), (9,10), (10,13)
LOOP_CUT_EDGES = {(1, 6), (9, 10), (10, 13)}
ACYCLIC_MASK = np.array([0.0 if e in LOOP_CUT_EDGES else 1.0 for e in EDGES], dtype=float)


def fit_ridge_classifier(x_tr, x_te, y_tr, y_te, reg=1e-3):
    mu = x_tr.mean(axis=0)
    sc = np.sqrt(np.mean(np.var(x_tr, axis=0))) + 1e-15
    xn_tr = (x_tr - mu) / sc
    xn_te = (x_te - mu) / sc
    w = np.linalg.solve(xn_tr.T @ xn_tr + reg * np.eye(xn_tr.shape[1]), xn_tr.T @ (y_tr - y_tr.mean()))
    score = xn_te @ w + y_tr.mean()
    acc = float(np.mean((score >= 0.5) == y_te))
    return score, acc, w, mu, sc


def balanced_amzi_voltage(f_hz):
    """Find thermo-optic bias voltage V_bal where all AMZIs operate at 50/50 split (|pu-pl|=|pu+pl|)."""
    df = f_hz - F0
    beta_nom = 2.0 * np.pi / C0 * (F0 * N_EFF_MZI + N_G_MZI * df)
    beta_trim = 2.0 * np.pi / C0 * (F0 * TRIM_N + N_G_MZI * df)
    phi_l = beta_nom * L4_MZI
    phi_u0 = beta_nom * (L4_MZI - TRIM_L + DL_MZI) + beta_trim * TRIM_L
    # Want (phi_u0 + theta - phi_l) = pi/2 (mod pi), with smallest theta >= 0
    dphi0 = (phi_u0 - phi_l) % np.pi
    theta_req = (0.5 * np.pi - dphi0) % np.pi
    v_bal = V_PI * np.sqrt(theta_req / np.pi)
    return float(v_bal)


def single_unit_cross_coupling_ablation(pin_w=0.05, df_hz=DF_TEST):
    """Quantify single AMZI-MRR unit directional asymmetry: cross=2 vs cross=0 vs symmetric theta."""
    f_hz = F0 + df_hz
    lam = C0 / f_hz
    t = float(np.sqrt(1.0 - KAPPA ** 2))
    phi_lin = 2.0 * np.pi * LR * NG * df_hz / C0
    kerr_pref = 2.0 * np.pi * LR * N2_SI / lam
    tpa_pref = 0.5 * LR * BETA_TPA_SI

    def solve_unit(theta, cross_factor):
        # Match Paper Eqs. (1)-(5) with g=1, pu=exp(-i*theta), pl=1 at balanced reference
        a_w_p = 0.5 * (np.exp(-1j * theta) - 1.0) * np.sqrt(pin_w)
        a_w_m = -0.5j * (np.exp(-1j * theta) + 1.0) * np.sqrt(pin_w)
        ip, im = 0.0, 0.0
        for _ in range(1000):
            ieff_p = ip + cross_factor * im
            ieff_m = im + cross_factor * ip
            phi_p = phi_lin + kerr_pref * ieff_p
            phi_m = phi_lin + kerr_pref * ieff_m
            art_p = np.exp(-0.5 * LR * ALPHA0_SI - tpa_pref * ieff_p)
            art_m = np.exp(-0.5 * LR * ALPHA0_SI - tpa_pref * ieff_m)
            rho_p = art_p * (t ** 3)
            rho_m = art_m * (t ** 3)
            ar_p = (-1j * KAPPA / (1.0 - rho_p * np.exp(-1j * phi_p))) * a_w_p
            ar_m = (-1j * KAPPA / (1.0 - rho_m * np.exp(-1j * phi_m))) * a_w_m
            new_ip = abs(ar_p) ** 2 / AEFF
            new_im = abs(ar_m) ** 2 / AEFF
            if max(abs(new_ip - ip), abs(new_im - im)) / max(new_ip, new_im, 1.0) < 1e-12:
                ip, im = new_ip, new_im
                break
            ip = 0.75 * ip + 0.25 * new_ip
            im = 0.75 * im + 0.25 * new_im
        ieff_p = ip + cross_factor * im
        ieff_m = im + cross_factor * ip
        phi_p = phi_lin + kerr_pref * ieff_p
        phi_m = phi_lin + kerr_pref * ieff_m
        art_p = np.exp(-0.5 * LR * ALPHA0_SI - tpa_pref * ieff_p)
        art_m = np.exp(-0.5 * LR * ALPHA0_SI - tpa_pref * ieff_m)
        rho_p = art_p * (t ** 3)
        rho_m = art_m * (t ** 3)
        tww_p = (t - (rho_p / t) * np.exp(-1j * phi_p)) / (1.0 - rho_p * np.exp(-1j * phi_p))
        tww_m = (t - (rho_m / t) * np.exp(-1j * phi_m)) / (1.0 - rho_m * np.exp(-1j * phi_m))
        return {
            "dphi_mrad": float((phi_p - phi_m) * 1e3),
            "abs_dphi_mrad": float(abs(phi_p - phi_m) * 1e3),
            "abs_dtww": float(abs(tww_p - tww_m)),
            "p_circ_plus_W": float(ip * AEFF),
            "p_circ_minus_W": float(im * AEFF),
        }

    # Sweep theta to find peak asymmetry for cross=2 vs cross=0, plus fixed theta=0.25*pi and 0.5*pi
    thetas = np.linspace(0.0, np.pi, 181)
    peak_c2 = max((solve_unit(th, 2.0) for th in thetas), key=lambda d: d["abs_dphi_mrad"])
    peak_c0 = max((solve_unit(th, 0.0) for th in thetas), key=lambda d: d["abs_dphi_mrad"])
    return {
        "theta_0p25pi_cross2": solve_unit(0.25 * np.pi, 2.0),
        "theta_0p25pi_cross0": solve_unit(0.25 * np.pi, 0.0),
        "theta_0p50pi_cross2": solve_unit(0.50 * np.pi, 2.0),
        "peak_over_theta_cross2": peak_c2,
        "peak_over_theta_cross0": peak_c0,
    }


def eval_xor_config(
    perturbed, iq_noise_unit, int_noise_unit, tr_bits, te_bits,
    n2_v, b_v, voltage=BIAS_V, cross_factor=2.0, edge_mask=None, drive_w=DRIVE_W,
    iq_noise_amp=IQ_NOISE,
):
    """Evaluate nominal XOR contrast and held-out Coherent I/Q + Direct Intensity accuracies."""
    all_bits = np.r_[tr_bits, te_bits]
    nom_res = [
        solve_honeycomb(
            F_TEST, np.sqrt(drive_w) * p, voltage=voltage, n2=n2_v, beta_tpa=b_v,
            cross_factor=cross_factor, edge_mask=edge_mask,
        )
        for p in PATTERNS
    ]
    nom_waves = np.array([r["outputs_5"] for r in nom_res])
    nom_iq = np.column_stack((nom_waves[:, :4].real, nom_waves[:, :4].imag))
    contrast = float(np.linalg.norm(nom_iq[0] + nom_iq[3] - nom_iq[1] - nom_iq[2]))
    span = float(np.linalg.norm(np.ptp(nom_iq, axis=0))) + 1e-18
    norm_contrast = contrast / span

    # Warm-start each jittered sample from its nominal pattern branch for fast, branch-consistent convergence
    waves = np.array([
        solve_honeycomb(
            F_TEST, v, voltage=voltage, n2=n2_v, beta_tpa=b_v,
            cross_factor=cross_factor, edge_mask=edge_mask,
            init_ip=nom_res[b]["i_plus"], init_im=nom_res[b]["i_minus"],
        )["outputs_5"]
        for v, b in zip(perturbed, all_bits)
    ])
    raw_iq = np.column_stack((waves[:, :4].real, waves[:, :4].imag))
    feats_iq = raw_iq + iq_noise_amp * iq_noise_unit
    score_iq, acc_iq, w_iq, mu_iq, sc_iq = fit_ridge_classifier(
        feats_iq[:len(tr_bits)], feats_iq[len(tr_bits):], LABELS[tr_bits], LABELS[te_bits]
    )

    p_raw = abs(waves) ** 2
    p_noisy = p_raw * (1.0 + INT_NOISE_REL * int_noise_unit)
    _, acc_int, _, _, _ = fit_ridge_classifier(
        p_noisy[:len(tr_bits)], p_noisy[len(tr_bits):], LABELS[tr_bits], LABELS[te_bits]
    )

    nom_scores = ((nom_iq - mu_iq) / sc_iq) @ w_iq + LABELS[tr_bits].mean()

    # Also evaluate ring directional splitting on Pattern 0
    r0 = solve_honeycomb(
        F_TEST, np.sqrt(drive_w) * PATTERNS[0], voltage=voltage, n2=n2_v, beta_tpa=b_v,
        cross_factor=cross_factor, edge_mask=edge_mask,
    )
    max_dphi_mrad = float(np.max(abs(r0["phi_p"] - r0["phi_m"])) * 1e3)
    max_dtww = float(np.max(abs(r0["t0_p"] - r0["t0_m"])))

    summary = {
        "coherent_iq_accuracy": acc_iq,
        "direct_intensity_accuracy": acc_int,
        "normalized_field_xor_contrast": norm_contrast,
        "raw_field_xor_contrast_sqrt_W": contrast,
        "max_ring_dphi_mrad": max_dphi_mrad,
        "max_ring_dtww": max_dtww,
        "nominal_pattern_scores_iq": nom_scores.tolist(),
        "per_pattern_acc_iq": [
            float(np.mean((score_iq[te_bits == k] >= 0.5) == LABELS[k])) for k in range(4)
        ],
    }
    return summary, raw_iq, feats_iq[len(tr_bits):], score_iq


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    demo_src = np.sqrt(DRIVE_W) * PATTERNS[0]
    p_in_demo = float(np.sum(abs(demo_src) ** 2))

    # 1. Lossless 18-port energy conservation across 25 AMZI global bias scale factors
    bias_scales = np.linspace(0.0, 1.5, 25)
    ll_err = np.zeros(len(bias_scales))
    ll_max_dphi = np.zeros(len(bias_scales))
    for i, sc in enumerate(bias_scales):
        r = solve_honeycomb(F_TEST, demo_src, voltage=BIAS_V * sc, n2=N2_SI, beta_tpa=0.0, alpha0=0.0)
        ll_err[i] = abs(float(np.sum(abs(r["boundary_18"]) ** 2)) / p_in_demo - 1.0)
        ll_max_dphi[i] = float(np.max(abs(r["phi_p"] - r["phi_m"])))
    print(f"[Lossless 18-port sweep] max energy err = {np.max(ll_err):.3e}, max |dPhi| = {np.max(ll_max_dphi)*1e3:.3f} mrad", flush=True)
    assert np.max(ll_err) < 1e-12

    # 2. Spatial distribution across all 13 rings at demo point (79 mW, real Si Kerr+TPA)
    r_demo = solve_honeycomb(F_TEST, demo_src)
    ring_dphi_mrad = (r_demo["phi_p"] - r_demo["phi_m"]) * 1e3
    ring_tww_diff = abs(r_demo["t0_p"] - r_demo["t0_m"])
    ring_pc_p = r_demo["p_circ_plus"]
    ring_pc_m = r_demo["p_circ_minus"]

    # 3. Dense power sweep (0.5 mW to 90 mW) for 4 physical models + 3 AMZI bias configs
    scales_pw = np.linspace(0.0002, 0.0285, 36)
    pw_totals = scales_pw * float(np.sum(abs(PATTERNS[0]) ** 2))

    bias_configs = {
        "Nominal bias": BIAS_V.copy(),
        "Tuned central hex (+0.35 V)": BIAS_V + np.array([0.35] * 6 + [0.0] * 9),
        "Reduced bias (0.70x)": BIAS_V * 0.70,
    }
    sweep_models = {
        "Linear": (0.0, 0.0),
        "TPA only": (0.0, BETA_TPA_SI),
        "Kerr only": (N2_SI, 0.0),
        "Kerr + TPA": (N2_SI, BETA_TPA_SI),
    }
    pw_out = {k: np.zeros((len(scales_pw), 9)) for k in sweep_models}
    pw_max_tww = np.zeros(len(scales_pw))
    for name, (n2_v, b_v) in sweep_models.items():
        for i, sc in enumerate(scales_pw):
            r = solve_honeycomb(F_TEST, np.sqrt(sc) * PATTERNS[0], n2=n2_v, beta_tpa=b_v)
            pw_out[name][i] = np.r_[abs(r["outputs_5"]) ** 2, abs(r["refs_4"]) ** 2]
            if name == "Kerr + TPA":
                pw_max_tww[i] = float(np.max(abs(r["t0_p"] - r["t0_m"])))

    reconfig_out = {k: np.zeros((len(scales_pw), 5)) for k in bias_configs}
    for cname, bvec in bias_configs.items():
        for i, sc in enumerate(scales_pw):
            r = solve_honeycomb(F_TEST, np.sqrt(sc) * PATTERNS[0], voltage=bvec)
            reconfig_out[cname][i] = abs(r["outputs_5"]) ** 2

    # 4. Held-out ONN XOR Classification (256 train + 512 test, 1% jitter + noise) across all 4 models
    rng = np.random.default_rng(572)
    n_tr_per, n_te_per = 64, 128
    tr_bits = np.repeat(np.arange(4), n_tr_per)
    te_bits = np.repeat(np.arange(4), n_te_per)
    all_bits = np.r_[tr_bits, te_bits]
    perturbed = PATTERNS[all_bits] * np.sqrt(DRIVE_W) * (1.0 + INPUT_JITTER * rng.standard_normal((len(all_bits), 4)))
    iq_noise_unit = rng.standard_normal((len(all_bits), 8))
    int_noise_unit = rng.standard_normal((len(all_bits), 5))

    xor_summary = {}
    xor_raw_iq_store = {}
    xor_features_store = {}
    xor_scores_store = {}

    for name, (n2_v, b_v) in sweep_models.items():
        s_dict, raw_iq, feats_te, score_iq = eval_xor_config(
            perturbed, iq_noise_unit, int_noise_unit, tr_bits, te_bits, n2_v, b_v
        )
        xor_summary[name] = s_dict
        xor_raw_iq_store[name] = raw_iq
        xor_features_store[name] = feats_te
        xor_scores_store[name] = score_iq
        print(
            f"[ONN XOR | {name:12s}] Coherent I/Q acc = {s_dict['coherent_iq_accuracy']*100:5.1f}% | "
            f"Direct Int acc = {s_dict['direct_intensity_accuracy']*100:5.1f}% | "
            f"contrast/span = {s_dict['normalized_field_xor_contrast']:.4f} | "
            f"max|dPhi| = {s_dict['max_ring_dphi_mrad']:.2f} mrad",
            flush=True,
        )

    # 5. Coherent I/Q Noise Sweep (clearly separates Kerr+TPA & Kerr-only from TPA-only!)
    iq_noise_grid = np.geomspace(1e-5, 2.5e-2, 18)
    noise_sweep_acc = {name: [] for name in sweep_models}
    for name in sweep_models:
        raw_iq = xor_raw_iq_store[name]
        for sigma in iq_noise_grid:
            feats = raw_iq + sigma * iq_noise_unit
            _, acc, _, _, _ = fit_ridge_classifier(
                feats[:len(tr_bits)], feats[len(tr_bits):], LABELS[tr_bits], LABELS[te_bits]
            )
            noise_sweep_acc[name].append(acc)
    print("[ONN XOR Coherent Noise Sweep (sigma in sqrt(W))]", flush=True)
    for idx in (0, 5, 9, 11, 13, 15, 17):
        row = " | ".join(f"{nm}: {noise_sweep_acc[nm][idx]*100:5.1f}%" for nm in sweep_models)
        print(f"  sigma={iq_noise_grid[idx]:.2e}: {row}", flush=True)

    # 6. Input Power Sweep for ONN XOR Contrast & Coherent I/Q Accuracy (10 mW to 79 mW)
    pin_grid_mw = np.array([10.0, 15.0, 25.0, 35.0, 65.0, 79.0])
    pat_power_norm = float(np.sum(abs(PATTERNS[0]) ** 2))  # 3.16
    power_sweep_contrast = {name: [] for name in sweep_models}
    power_sweep_acc = {name: [] for name in sweep_models}
    # Use sigma = 1.5e-3 sqrt(W) for power sweep to visualize SNR threshold cleanly
    sigma_pw = 1.5e-3
    # Use stratified subset (64 train + 128 test = 192 samples) for fast power sweep
    tr_sub = np.concatenate([np.arange(k * n_tr_per, k * n_tr_per + 16) for k in range(4)])
    te_sub = np.concatenate([len(tr_bits) + np.arange(k * n_te_per, k * n_te_per + 32) for k in range(4)])
    sub_idx = np.r_[tr_sub, te_sub]
    tr_bits_sub, te_bits_sub = all_bits[tr_sub], all_bits[te_sub]
    iq_noise_sub, int_noise_sub = iq_noise_unit[sub_idx], int_noise_unit[sub_idx]
    jitter_fac_sub = perturbed[sub_idx] / (PATTERNS[all_bits[sub_idx]] * np.sqrt(DRIVE_W))

    print(f"[ONN XOR Power Sweep (contrast / I-Q acc at sigma={sigma_pw:.1e})]", flush=True)
    for i, pin_mw in enumerate(pin_grid_mw):
        dw = (pin_mw * 1e-3) / pat_power_norm
        pert_pw = PATTERNS[all_bits[sub_idx]] * np.sqrt(dw) * jitter_fac_sub
        for name, (n2_v, b_v) in sweep_models.items():
            s_pw, _, _, _ = eval_xor_config(
                pert_pw, iq_noise_sub, int_noise_sub, tr_bits_sub, te_bits_sub, n2_v, b_v,
                drive_w=dw, iq_noise_amp=sigma_pw,
            )
            power_sweep_contrast[name].append(s_pw["normalized_field_xor_contrast"])
            power_sweep_acc[name].append(s_pw["coherent_iq_accuracy"])
        row = " | ".join(
            f"{nm}: c={power_sweep_contrast[nm][i]:.3f} ({power_sweep_acc[nm][i]*100:4.1f}%)"
            for nm in ("TPA only", "Kerr only", "Kerr + TPA")
        )
        print(f"  Pin={pin_mw:4.0f} mW: {row}", flush=True)

    # 7. Physical Mechanism & Topology Ablations (79 mW, Kerr+TPA)
    v_bal = balanced_amzi_voltage(F_TEST)
    ablation_configs = {
        "Full honeycomb (cross=2, asym bias)": dict(voltage=BIAS_V, cross_factor=2.0, edge_mask=None),
        "No cross-coupling (cross=0, asym bias)": dict(voltage=BIAS_V, cross_factor=0.0, edge_mask=None),
        "Balanced AMZIs (cross=2, 50/50 split)": dict(voltage=np.full(len(EDGES), v_bal), cross_factor=2.0, edge_mask=None),
        "Acyclic tree (cross=2, 3 loops cut)": dict(voltage=BIAS_V, cross_factor=2.0, edge_mask=ACYCLIC_MASK),
    }
    ablation_summary = {}
    print(f"[ONN Mechanism & Topology Ablations | Pin=79 mW, V_bal={v_bal:.4f} V]", flush=True)
    for aname, akw in ablation_configs.items():
        s_ab, raw_iq_ab, _, _ = eval_xor_config(
            perturbed, iq_noise_unit, int_noise_unit, tr_bits, te_bits,
            N2_SI, BETA_TPA_SI, **akw,
        )
        # Also report accuracy at higher noise sigma = 5e-4 sqrt(W)
        feats_hi = raw_iq_ab + 5e-4 * iq_noise_unit
        _, acc_hi, _, _, _ = fit_ridge_classifier(
            feats_hi[:len(tr_bits)], feats_hi[len(tr_bits):], LABELS[tr_bits], LABELS[te_bits]
        )
        s_ab["coherent_iq_accuracy_sigma5e4"] = acc_hi
        ablation_summary[aname] = s_ab
        print(
            f"  {aname:38s}: contrast={s_ab['normalized_field_xor_contrast']:.4f} | "
            f"raw={s_ab['raw_field_xor_contrast_sqrt_W']:.3e} | "
            f"acc(3e-5)={s_ab['coherent_iq_accuracy']*100:5.1f}% | "
            f"acc(5e-4)={acc_hi*100:5.1f}% | max|dPhi|={s_ab['max_ring_dphi_mrad']:.2f} mrad",
            flush=True,
        )

    # 8. Single AMZI-MRR unit cross-coupling ablation (50 mW)
    unit_ablation = single_unit_cross_coupling_ablation(pin_w=0.05, df_hz=DF_TEST)
    print("[Single AMZI-MRR Unit Cross-Coupling Ablation (50 mW)]", flush=True)
    for k, v in unit_ablation.items():
        print(f"  {k:26s}: |dPhi|={v['abs_dphi_mrad']:.3f} mrad, |dT_WW|={v['abs_dtww']:.4f}", flush=True)

    np.savez_compressed(
        OUT_DIR / "onn_and_network_sweeps.npz",
        bias_scales=bias_scales,
        ll_err=ll_err,
        ll_max_dphi=ll_max_dphi,
        ring_dphi_mrad=ring_dphi_mrad,
        ring_tww_diff=ring_tww_diff,
        ring_pc_p=ring_pc_p,
        ring_pc_m=ring_pc_m,
        pw_totals=pw_totals,
        pw_lin=pw_out["Linear"],
        pw_tpa=pw_out["TPA only"],
        pw_kerr=pw_out["Kerr only"],
        pw_kerr_tpa=pw_out["Kerr + TPA"],
        pw_max_tww=pw_max_tww,
        reconfig_nom=reconfig_out["Nominal bias"],
        reconfig_hex=reconfig_out["Tuned central hex (+0.35 V)"],
        reconfig_red=reconfig_out["Reduced bias (0.70x)"],
        te_bits=te_bits,
        te_labels=LABELS[te_bits],
        feats_lin=xor_features_store["Linear"],
        feats_kerr=xor_features_store["Kerr only"],
        feats_kerr_tpa=xor_features_store["Kerr + TPA"],
        scores_lin=xor_scores_store["Linear"],
        scores_tpa=xor_scores_store["TPA only"],
        scores_kerr=xor_scores_store["Kerr only"],
        scores_kerr_tpa=xor_scores_store["Kerr + TPA"],
        iq_noise_grid=iq_noise_grid,
        noise_acc_lin=np.array(noise_sweep_acc["Linear"]),
        noise_acc_tpa=np.array(noise_sweep_acc["TPA only"]),
        noise_acc_kerr=np.array(noise_sweep_acc["Kerr only"]),
        noise_acc_kerr_tpa=np.array(noise_sweep_acc["Kerr + TPA"]),
        pin_grid_mw=pin_grid_mw,
        pw_contrast_tpa=np.array(power_sweep_contrast["TPA only"]),
        pw_contrast_kerr=np.array(power_sweep_contrast["Kerr only"]),
        pw_contrast_kerr_tpa=np.array(power_sweep_contrast["Kerr + TPA"]),
        pw_acc_tpa=np.array(power_sweep_acc["TPA only"]),
        pw_acc_kerr=np.array(power_sweep_acc["Kerr only"]),
        pw_acc_kerr_tpa=np.array(power_sweep_acc["Kerr + TPA"]),
    )
    summary = {
        "operating_point": {
            "f_test_hz": F_TEST,
            "detuning_ghz": DF_TEST / 1e9,
            "nominal_total_power_mW": p_in_demo * 1e3,
            "n2_m2_per_W": N2_SI,
            "beta_TPA_m_per_W": BETA_TPA_SI,
            "alpha0_1_per_m": ALPHA0_SI,
            "balanced_amzi_voltage_V": v_bal,
        },
        "lossless_18port_max_energy_error": float(np.max(ll_err)),
        "lossless_18port_max_dphi_mrad": float(np.max(ll_max_dphi) * 1e3),
        "demo_total_out4_mW": float(np.sum(abs(r_demo["outputs_5"][:4]) ** 2) * 1e3),
        "demo_monitor_mW": float(abs(r_demo["outputs_5"][4]) ** 2 * 1e3),
        "demo_max_ring_dphi_mrad": float(np.max(abs(ring_dphi_mrad))),
        "xor_benchmarks": xor_summary,
        "noise_sweep": {
            "iq_noise_grid_sqrt_W": iq_noise_grid.tolist(),
            "accuracy": noise_sweep_acc,
        },
        "power_sweep": {
            "pin_grid_mW": pin_grid_mw.tolist(),
            "sigma_sqrt_W": sigma_pw,
            "contrast": power_sweep_contrast,
            "accuracy": power_sweep_acc,
        },
        "ablations_79mW": ablation_summary,
        "single_unit_ablation_50mW": unit_ablation,
    }
    (OUT_DIR / "onn_verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved revised onn_and_network_sweeps.npz and onn_verification_summary.json", flush=True)


if __name__ == "__main__":
    main()
