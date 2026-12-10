"""Evaluate AMZI-bias reconfigurability across ONN logic tasks and 40 Gbaud RC benchmarks.

Uses the exact steady-state honeycomb model (honeycomb_paper_model.py) and unified
split-delay 40 Gbaud time-domain RC model (run_rc_benchmarks.py) without modifying
any existing verified baseline data.
"""
import json

from runtime import limit_native_threads

limit_native_threads()

import numpy as np

import honeycomb_paper_model as hpm
import run_onn_and_network_sweeps as onn_mod
import run_rc_benchmarks as rc_mod

OUT_JSON = hpm.OUT_DIR / "reconfigurability_summary.json"


def run_reservoir_custom_bias(u_seq, voltage, n2_scale=1.0, tpa_scale=1.0,
                              pin_w=0.06, symbol_ps=25.0, substeps=10,
                              mask_seed=42, noise_rel=5e-4, cross_factor=2.0):
    """Exact replica of run_rc_benchmarks.run_honeycomb_reservoir_both with custom AMZI voltage."""
    rng_l = np.random.default_rng(mask_seed)
    n_sym = len(u_seq)
    n_virt = 5
    dt = (symbol_ps * 1e-12) / (n_virt * substeps)

    mask = rng_l.uniform(0.35, 1.0, size=(4, n_virt)) * np.exp(
        1j * rng_l.uniform(-np.pi, np.pi, size=(4, n_virt))
    )
    mask = mask / np.sqrt(np.mean(np.sum(abs(mask) ** 2, axis=0)))
    bias_wave = np.array([0.8, -0.6j, 0.7, -0.5], dtype=complex)
    bias_wave = bias_wave / np.linalg.norm(bias_wave)

    fb_u, fb_l = hpm.coupling_map_split(hpm.F0 + rc_mod.DF_RC, voltage)
    d_l = rc_mod.TAU_LOWER / dt
    d_u = rc_mod.TAU_UPPER / dt
    buf_len = max(int(np.ceil(max(d_l, d_u))) + 3, 8)
    out_buf = np.zeros((buf_len, hpm.NPORT), dtype=complex)
    buf_idx = 0

    a_p = np.zeros(hpm.N_NODES, dtype=complex)
    a_m = np.zeros(hpm.N_NODES, dtype=complex)
    kerr_c = n2_scale * rc_mod.KERR_RATE_PER_W
    tpa_c = tpa_scale * rc_mod.TPA_RATE_PER_W
    # Strictly energy-conserving TCMT rates (R8b): gamma_tot = 3*gamma_e + gamma_i, s_out = s_inc - i*sqrt(2*gamma_e)*a
    gamma_i = (hpm.ALPHA0_SI * hpm.LR) / (2.0 * rc_mod.TAU_RT)
    gamma_tot_cons = 3.0 * rc_mod.GAMMA_E + gamma_i
    ports = rc_mod.OBS_PORTS_DEFAULT
    n_obs = len(ports)

    X_iq = np.zeros((n_sym, n_virt * 2 * n_obs), dtype=float)
    X_int = np.zeros((n_sym, n_virt * n_obs), dtype=float)

    for n in range(n_sym):
        u_val = float(u_seq[n])
        for v in range(n_virt):
            s_ext = np.sqrt(pin_w) * (0.55 * bias_wave + 0.55 * u_val * mask[:, v])
            for _ in range(substeps):
                s_u = rc_mod._interp_delay(out_buf, buf_idx, buf_len, d_u)
                s_l = rc_mod._interp_delay(out_buf, buf_idx, buf_len, d_l)
                inc = fb_u @ s_u + fb_l @ s_l
                inc[hpm.INPUTS] += s_ext

                drv_p = np.sum(inc[rc_mod.IN_EVEN], axis=1)
                drv_m = np.sum(inc[rc_mod.IN_ODD], axis=1)

                pc_p = (abs(a_p) ** 2) / rc_mod.TAU_RT
                pc_m = (abs(a_m) ** 2) / rc_mod.TAU_RT
                peff_p = pc_p + cross_factor * pc_m
                peff_m = pc_m + cross_factor * pc_p

                rp = -(gamma_tot_cons + tpa_c * peff_p) - 1j * (rc_mod.DELTA_OMEGA + kerr_c * peff_p)
                rm = -(gamma_tot_cons + tpa_c * peff_m) - 1j * (rc_mod.DELTA_OMEGA + kerr_c * peff_m)
                ep, em = np.exp(rp * dt), np.exp(rm * dt)
                a_p = ep * a_p + ((ep - 1.0) / rp) * (-1j * rc_mod.CPL_AMP * drv_p)
                a_m = em * a_m + ((em - 1.0) / rm) * (-1j * rc_mod.CPL_AMP * drv_m)

                out_now = np.zeros(hpm.NPORT, dtype=complex)
                out_now[rc_mod.OUT_ODD] = inc[rc_mod.IN_EVEN] - 1j * rc_mod.CPL_AMP * a_p[:, None]
                out_now[rc_mod.OUT_EVEN] = inc[rc_mod.IN_ODD] - 1j * rc_mod.CPL_AMP * a_m[:, None]
                out_buf[buf_idx] = out_now
                buf_idx = (buf_idx + 1) % buf_len

            w_obs = out_now[ports]
            X_iq[n, v * 2 * n_obs:(v + 1) * 2 * n_obs] = np.r_[w_obs.real, w_obs.imag]
            X_int[n, v * n_obs:(v + 1) * n_obs] = abs(w_obs) ** 2

    if noise_rel > 0.0:
        X_iq += (noise_rel * (np.std(X_iq) + 1e-12)) * rng_l.standard_normal(X_iq.shape)
        X_int += (noise_rel * (np.std(X_int) + 1e-12)) * rng_l.standard_normal(X_int.shape)
    return X_iq, X_int


def eval_boolean_gates(feats_tr, tr_bits, feats_te, te_bits, reg=1e-6):
    """Evaluate all 6 canonical two-bit Boolean gates under strictly linear coherent I/Q ridge readout."""
    # Pattern order in run_onn_and_network_sweeps: 0->(0,0), 1->(0,1), 2->(1,0), 3->(1,1)
    truth_tables = {
        "XOR":  np.array([0.0, 1.0, 1.0, 0.0]),
        "XNOR": np.array([1.0, 0.0, 0.0, 1.0]),
        "AND":  np.array([0.0, 0.0, 0.0, 1.0]),
        "OR":   np.array([0.0, 1.0, 1.0, 1.0]),
        "NAND": np.array([1.0, 1.0, 1.0, 0.0]),
        "NOR":  np.array([1.0, 0.0, 0.0, 0.0]),
    }
    Xtr = np.column_stack([feats_tr, np.ones(len(feats_tr))])
    Xte = np.column_stack([feats_te, np.ones(len(feats_te))])
    eye = np.eye(Xtr.shape[1])
    eye[-1, -1] = 0.0
    accs = {}
    for gname, tt in truth_tables.items():
        ytr = tt[tr_bits]
        yte = tt[te_bits]
        w = np.linalg.solve(Xtr.T @ Xtr + reg * eye, Xtr.T @ ytr)
        pred = (Xte @ w >= 0.5).astype(float)
        accs[gname] = float(np.mean(pred == yte))
    return accs


def _eval_one_bias(args):
    bname, bvec, nom_patterns, all_bits, tr_bits, te_bits, perturbed, iq_noise_unit, \
        u_mc, bits_rc, u_bits, narma_data = args
    n_tr_onn = len(tr_bits)
    n_wash, n_tr = 100, 900
    delays = np.arange(1, 11)
    xor_delays = [1, 2, 3]

    # 1. Steady-state CW metrics at 79 mW (pattern 0)
    nom_res = [hpm.solve_honeycomb(onn_mod.F_TEST, nom_patterns[p], voltage=bvec) for p in range(4)]
    nom_r = nom_res[0]
    out4_mW = float(np.sum(abs(nom_r["outputs_5"][:4]) ** 2) * 1e3)
    mon_mW = float(abs(nom_r["outputs_5"][4]) ** 2 * 1e3)
    il_dB = float(10.0 * np.log10(max(out4_mW, 1e-12) / 79.0))
    max_dphi = float(np.max(abs(nom_r["phi_p"] - nom_r["phi_m"])) * 1e3)

    # 2. ONN nominal contrast & 512-sample evaluation (XOR + all 6 Boolean gates)
    nom_vecs = np.zeros((4, 8))
    for p in range(4):
        o4 = nom_res[p]["outputs_5"][:4]
        nom_vecs[p] = np.r_[o4.real, o4.imag]
    raw_contrast = float(np.linalg.norm(nom_vecs[0] + nom_vecs[3] - nom_vecs[1] - nom_vecs[2]))
    ptp_norm = float(np.linalg.norm(np.ptp(nom_vecs, axis=0)))
    c_xor = float(raw_contrast / (ptp_norm + 1e-18))

    raw_feats = np.zeros((len(all_bits), 8))
    for i in range(len(all_bits)):
        b = all_bits[i]
        ri = hpm.solve_honeycomb(
            onn_mod.F_TEST, perturbed[i], voltage=bvec,
            init_ip=nom_res[b]["i_plus"], init_im=nom_res[b]["i_minus"],
        )
        o4 = ri["outputs_5"][:4]
        raw_feats[i] = np.r_[o4.real, o4.imag]

    f_low = raw_feats + 3e-5 * iq_noise_unit
    f_hi = raw_feats + 6.28e-3 * iq_noise_unit
    gates_low = eval_boolean_gates(f_low[:n_tr_onn], tr_bits, f_low[n_tr_onn:], te_bits)
    gates_hi = eval_boolean_gates(f_hi[:n_tr_onn], tr_bits, f_hi[n_tr_onn:], te_bits)
    print(f"[ONN DONE] {bname}: Out4={out4_mW:.3f} mW, C_XOR={c_xor:.3f}, XOR_hi={gates_hi['XOR']*100:.1f}%", flush=True)

    # 3. 40 Gbaud Photonic RC benchmarks under this AMZI bias state
    X_mc_iq, X_mc_int = run_reservoir_custom_bias(u_mc, bvec, noise_rel=5e-4)
    mc_iq = float(np.sum(rc_mod.eval_memory_capacity(X_mc_iq, u_mc, n_wash, n_tr, delays)))
    mc_int = float(np.sum(rc_mod.eval_memory_capacity(X_mc_int, u_mc, n_wash, n_tr, delays)))

    X_bx_iq, X_bx_int = run_reservoir_custom_bias(u_bits, bvec, noise_rel=5e-4)
    dxor_iq = rc_mod.eval_delayed_xor(X_bx_iq, bits_rc, n_wash, n_tr, xor_delays)
    dxor_int = rc_mod.eval_delayed_xor(X_bx_int, bits_rc, n_wash, n_tr, xor_delays)

    narma_iq_list, narma_int_list = [], []
    for _, u_enc, y_na in narma_data:
        X_n_iq, X_n_int = run_reservoir_custom_bias(u_enc, bvec, pin_w=0.06, noise_rel=2e-4)
        nm_iq, _, _, _ = rc_mod.eval_narma10_nmse(X_n_iq, y_na)
        nm_int, _, _, _ = rc_mod.eval_narma10_nmse(X_n_int, y_na)
        narma_iq_list.append(nm_iq)
        narma_int_list.append(nm_int)

    res = {
        "out4_mW": out4_mW,
        "mon_mW": mon_mW,
        "insertion_loss_dB": il_dB,
        "max_dphi_mrad": max_dphi,
        "C_XOR": c_xor,
        "raw_contrast_sqrt_W": raw_contrast,
        "gates_acc_low_noise": gates_low,
        "gates_acc_high_noise_6p28e3": gates_hi,
        "MC_IQ": mc_iq,
        "MC_Intensity": mc_int,
        "delayed_XOR_IQ": dxor_iq,
        "delayed_XOR_Intensity": dxor_int,
        "NARMA10_IQ_mean": float(np.mean(narma_iq_list)),
        "NARMA10_IQ_std": float(np.std(narma_iq_list, ddof=1)),
        "NARMA10_IQ_seeds": narma_iq_list,
        "NARMA10_Int_mean": float(np.mean(narma_int_list)),
        "NARMA10_Int_std": float(np.std(narma_int_list, ddof=1)),
        "NARMA10_Int_seeds": narma_int_list,
    }
    print(
        f"[DONE] {bname}: Out4={out4_mW:.3f} mW ({il_dB:.1f} dB) | max|dPhi|={max_dphi:.2f} mrad | "
        f"C_XOR={c_xor:.3f} | XOR_hi={gates_hi['XOR']*100:.1f}% | 6-gate min={min(gates_low.values())*100:.1f}% | "
        f"MC(I/Q)={mc_iq:.2f}, MC(Int)={mc_int:.2f} | dXOR(I/Q)={[round(x*100,1) for x in dxor_iq]}% | "
        f"NARMA10(I/Q)={res['NARMA10_IQ_mean']:.3f}, (Int)={res['NARMA10_Int_mean']:.3f}",
        flush=True,
    )
    return bname, res


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    v_bal = onn_mod.balanced_amzi_voltage(onn_mod.F_TEST)
    bias_states = {
        "Nominal bias": hpm.BIAS_V.copy(),
        "Balanced 50/50": np.full(len(hpm.EDGES), v_bal),
        "Central hex +0.35 V": hpm.BIAS_V + np.array([0.35] * 6 + [0.0] * 9),
        "0.70x bias": hpm.BIAS_V * 0.70,
        "Zero bias (0 V)": np.zeros(len(hpm.EDGES)),
    }

    rng_onn = np.random.default_rng(42)
    n_tr_onn, n_te_onn = 256, 512
    tr_bits = rng_onn.integers(0, 4, size=n_tr_onn)
    te_bits = rng_onn.integers(0, 4, size=n_te_onn)
    all_bits = np.concatenate([tr_bits, te_bits])
    jit = 1.0 + 0.01 * rng_onn.standard_normal((len(all_bits), 4))
    ph_jit = np.exp(1j * 0.01 * rng_onn.standard_normal((len(all_bits), 4)))
    nom_patterns = np.sqrt(onn_mod.DRIVE_W) * onn_mod.PATTERNS
    perturbed = nom_patterns[all_bits] * jit * ph_jit
    iq_noise_unit = rng_onn.standard_normal((len(all_bits), 8))

    rng_rc = np.random.default_rng(2026)
    n_wash, n_tr, n_te = 100, 900, 500
    n_tot = n_wash + n_tr + n_te
    u_mc = rng_rc.uniform(-1.0, 1.0, size=n_tot)
    bits_rc = rng_rc.integers(0, 2, size=n_tot)
    u_bits = 2.0 * bits_rc - 1.0
    narma_seeds = [2026 + s for s in range(10)]
    narma_data = [rc_mod.generate_narma10(np.random.default_rng(s), n_len=2200) for s in narma_seeds]

    tasks = [
        (bname, bvec, nom_patterns, all_bits, tr_bits, te_bits, perturbed, iq_noise_unit,
         u_mc, bits_rc, u_bits, narma_data)
        for bname, bvec in bias_states.items()
    ]
    results = {}
    for bname, res in map(_eval_one_bias, tasks):
        results[bname] = res

    # Also test linear lattice on the 6 Boolean gates (for fair contrast!)
    lin_feats = np.zeros((len(all_bits), 8))
    for i in range(len(all_bits)):
        ri = hpm.solve_honeycomb(onn_mod.F_TEST, perturbed[i], voltage=hpm.BIAS_V, n2=0.0, beta_tpa=0.0)
        o4 = ri["outputs_5"][:4]
        lin_feats[i] = np.r_[o4.real, o4.imag]
    lin_gates = eval_boolean_gates(
        (lin_feats + 3e-5 * iq_noise_unit)[:n_tr_onn], tr_bits,
        (lin_feats + 3e-5 * iq_noise_unit)[n_tr_onn:], te_bits
    )
    print("\nLinear lattice 6-gate I/Q accuracies:", {k: round(v * 100, 1) for k, v in lin_gates.items()})

    out_payload = {
        "bias_reconfigurability": results,
        "linear_lattice_6gates_IQ": lin_gates,
        "thermal_reconfig_params": {
            "R_heater_ohm": 200.0,
            "P_pi_mW": 25.0,
            "V_pi_V": float(hpm.V_PI),
            "tau_th_us": 10.0,
            "f_3dB_kHz": float(1.0 / (2.0 * np.pi * 10e-6) * 1e-3),
            "t_50_50_step_us": 7.12,
            "t_95_settle_us": 30.0,
        },
    }
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print("\nSaved reconfigurability study to", OUT_JSON)


if __name__ == "__main__":
    main()
