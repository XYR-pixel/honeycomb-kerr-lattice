"""Peer-review revision suite Part 1: R8 (math/numeric fixes), R2 (independent RK4 ODE
cross-check & Table S3 port relative error audit), S3 (AMZI coupler excess-loss sensitivity),
and R1 (full SOI Kerr+TPA+FCD+FCA+TO coupled-mode physics AND TPA-free AlGaAsOI benchmark).
"""
import json

from runtime import limit_native_threads

limit_native_threads()

import numpy as np
from scipy.optimize import root as _scipy_root



import honeycomb_paper_model as hm
import run_onn_and_network_sweeps as onn

OUT_DIR = hm.OUT_DIR
OUT_JSON = OUT_DIR / "revision_part1_r8_r2_r1.json"

HBAR = 1.054571817e-34
OMEGA0 = 2.0 * np.pi * hm.F0
HBAR_OMEGA0 = HBAR * OMEGA0


# =============================================================================
# 1. R8a + S3: Dispersive single-unit Table S2 consistency & coupler excess loss
# =============================================================================
def run_r8a_single_unit_consistent(pin_w=0.05, df_hz=-3.5e9):
    """Evaluate single AMZI-MRR unit with IDENTICAL dispersive AMZI phase as Table S2(a)."""
    f_hz = hm.F0 + df_hz
    lam = hm.C0 / f_hz
    t = float(np.sqrt(1.0 - hm.KAPPA ** 2))
    phi_lin = 2.0 * np.pi * hm.LR * hm.NG * df_hz / hm.C0
    kerr_pref = 2.0 * np.pi * hm.LR * hm.N2_SI / lam
    tpa_pref = 0.5 * hm.LR * hm.BETA_TPA_SI

    # Exact dispersive AMZI inter-arm phase at df_hz (matching design.json & Table S2(a))
    beta_nom = 2.0 * np.pi / hm.C0 * (hm.F0 * hm.N_EFF_MZI + hm.N_G_MZI * df_hz)
    beta_trim = 2.0 * np.pi / hm.C0 * (hm.F0 * hm.TRIM_N + hm.N_G_MZI * df_hz)
    phi_l = beta_nom * hm.L4_MZI
    phi_u0 = beta_nom * (hm.L4_MZI - hm.TRIM_L + hm.DL_MZI) + beta_trim * hm.TRIM_L
    # Check static phase offset at f0 (should be 0 mod 2pi via trim section)
    beta_nom0 = 2.0 * np.pi / hm.C0 * (hm.F0 * hm.N_EFF_MZI)
    beta_trim0 = 2.0 * np.pi / hm.C0 * (hm.F0 * hm.TRIM_N)
    dphi_f0 = (beta_nom0 * (hm.L4_MZI - hm.TRIM_L + hm.DL_MZI) + beta_trim0 * hm.TRIM_L) - beta_nom0 * hm.L4_MZI
    dphi_disp = (phi_u0 - phi_l) - dphi_f0  # ~ -11.59 mrad at -3.5 GHz

    def solve_unit_disp(theta, cross_factor=2.0, g_amp=1.0, eta_u=1.0, eta_l=1.0):
        # Use exact dispersive p_u, p_l relative to lower arm
        p_u = np.sqrt(eta_u) * np.exp(-1j * (dphi_disp + theta))
        p_l = np.sqrt(eta_l) * 1.0
        a_w_p = 0.5 * g_amp * (p_u - p_l) * np.sqrt(pin_w)
        a_w_m = -0.5j * g_amp * (p_u + p_l) * np.sqrt(pin_w)
        ip, im = 0.0, 0.0
        for _ in range(2000):
            ieff_p = ip + cross_factor * im
            ieff_m = im + cross_factor * ip
            phi_p = phi_lin + kerr_pref * ieff_p
            phi_m = phi_lin + kerr_pref * ieff_m
            art_p = np.exp(-0.5 * hm.LR * hm.ALPHA0_SI - tpa_pref * ieff_p)
            art_m = np.exp(-0.5 * hm.LR * hm.ALPHA0_SI - tpa_pref * ieff_m)
            rho_p = art_p * (t ** 3)
            rho_m = art_m * (t ** 3)
            ar_p = (-1j * hm.KAPPA / (1.0 - rho_p * np.exp(-1j * phi_p))) * a_w_p
            ar_m = (-1j * hm.KAPPA / (1.0 - rho_m * np.exp(-1j * phi_m))) * a_w_m
            new_ip = abs(ar_p) ** 2 / hm.AEFF
            new_im = abs(ar_m) ** 2 / hm.AEFF
            if max(abs(new_ip - ip), abs(new_im - im)) / max(new_ip, new_im, 1.0) < 1e-13:
                ip, im = new_ip, new_im
                break
            ip = 0.75 * ip + 0.25 * new_ip
            im = 0.75 * im + 0.25 * new_im
        ieff_p = ip + cross_factor * im
        ieff_m = im + cross_factor * ip
        phi_p = phi_lin + kerr_pref * ieff_p
        phi_m = phi_lin + kerr_pref * ieff_m
        art_p = np.exp(-0.5 * hm.LR * hm.ALPHA0_SI - tpa_pref * ieff_p)
        art_m = np.exp(-0.5 * hm.LR * hm.ALPHA0_SI - tpa_pref * ieff_m)
        rho_p = art_p * (t ** 3)
        rho_m = art_m * (t ** 3)
        tww_p = (t - (rho_p / t) * np.exp(-1j * phi_p)) / (1.0 - rho_p * np.exp(-1j * phi_p))
        tww_m = (t - (rho_m / t) * np.exp(-1j * phi_m)) / (1.0 - rho_m * np.exp(-1j * phi_m))
        twd_p = -(hm.KAPPA ** 2) * (art_p ** (1.0 / 3.0)) * np.exp(-1j * phi_p / 3.0) / (1.0 - rho_p * np.exp(-1j * phi_p))
        twu_p = -(hm.KAPPA ** 2) * t * (art_p ** (2.0 / 3.0)) * np.exp(-2j * phi_p / 3.0) / (1.0 - rho_p * np.exp(-1j * phi_p))
        twu_m = -(hm.KAPPA ** 2) * (art_m ** (1.0 / 3.0)) * np.exp(-1j * phi_m / 3.0) / (1.0 - rho_m * np.exp(-1j * phi_m))
        twd_m = -(hm.KAPPA ** 2) * t * (art_m ** (2.0 / 3.0)) * np.exp(-2j * phi_m / 3.0) / (1.0 - rho_m * np.exp(-1j * phi_m))
        e_ref = -0.25j * (g_amp ** 2) * (tww_p + tww_m) * (p_u ** 2 - p_l ** 2) * np.sqrt(pin_w)
        e_outw = -0.25 * (g_amp ** 2) * (tww_p * (p_u - p_l) ** 2 + tww_m * (p_u + p_l) ** 2) * np.sqrt(pin_w)
        e_u_p = twu_p * a_w_p
        e_d_p = twd_p * a_w_p
        e_u_m = twu_m * a_w_m
        e_d_m = twd_m * a_w_m
        p_tot_out = sum(abs(e) ** 2 for e in (e_ref, e_outw, e_u_p, e_d_p, e_u_m, e_d_m))
        return {
            "dphi_mrad": float((phi_p - phi_m) * 1e3),
            "abs_dphi_mrad": float(abs(phi_p - phi_m) * 1e3),
            "abs_dtww": float(abs(tww_p - tww_m)),
            "p_circ_plus_W": float(ip * hm.AEFF),
            "p_circ_minus_W": float(im * hm.AEFF),
            "art_plus": float(art_p),
            "art_minus": float(art_m),
            "ports_mW": {
                "P_ref": float(abs(e_ref) ** 2 * 1e3),
                "P_outW": float(abs(e_outw) ** 2 * 1e3),
                "P_outU_p": float(abs(e_u_p) ** 2 * 1e3),
                "P_outD_p": float(abs(e_d_p) ** 2 * 1e3),
                "P_outU_m": float(abs(e_u_m) ** 2 * 1e3),
                "P_outD_m": float(abs(e_d_m) ** 2 * 1e3),
            },
            "p_abs_mW": float((pin_w - p_tot_out) * 1e3),
        }

    thetas = np.linspace(0.0, np.pi, 361)
    peak_c2 = max((solve_unit_disp(th, 2.0) for th in thetas), key=lambda d: d["abs_dphi_mrad"])
    # Exact degeneracy angle with dispersion compensation: dphi_disp + theta = 0.5*pi
    theta_bal = 0.5 * np.pi - dphi_disp

    # S3: Coupler excess loss sensitivity (0, 0.1, 0.2 dB per 3-dB coupler -> 2 couplers per AMZI)
    coupler_loss_sens = {}
    for loss_db_per_cpl in (0.0, 0.1, 0.2):
        # 2 couplers in AMZI => power factor 10^(-2*loss_db/10), field amplitude g = 10^(-loss_db/10)
        g_amp = 10.0 ** (-loss_db_per_cpl / 10.0)
        # Also include realistic waveguide arm propagation loss 2 dB/cm
        eta_l = float(np.exp(-hm.ALPHA0_SI * hm.L4_MZI)) if loss_db_per_cpl > 0 else 1.0
        eta_u = float(np.exp(-hm.ALPHA0_SI * (hm.L4_MZI + hm.DL_MZI))) if loss_db_per_cpl > 0 else 1.0
        res_u = solve_unit_disp(0.25 * np.pi, 2.0, g_amp=g_amp, eta_u=eta_u, eta_l=eta_l)
        # Also check 13-ring honeycomb forward loss & XOR contrast with g_amp
        nom_src = np.sqrt(onn.DRIVE_W) * onn.PATTERNS[0]
        r_hc = hm.solve_honeycomb(hm.F0 + df_hz, nom_src, g=g_amp)
        nom_waves = np.array([
            hm.solve_honeycomb(hm.F0 + df_hz, np.sqrt(onn.DRIVE_W) * p, g=g_amp)["outputs_5"]
            for p in onn.PATTERNS
        ])
        nom_iq = np.column_stack((nom_waves[:, :4].real, nom_waves[:, :4].imag))
        cxor = float(np.linalg.norm(nom_iq[0] + nom_iq[3] - nom_iq[1] - nom_iq[2]) / (np.linalg.norm(np.ptp(nom_iq, axis=0)) + 1e-18))
        p_fwd_mw = float(np.sum(abs(r_hc["outputs_5"][:4]) ** 2) * 1e3)
        il_db = float(10.0 * np.log10(p_fwd_mw / 79.0))
        coupler_loss_sens[f"{loss_db_per_cpl:.1f}_dB_per_coupler"] = {
            "g_amp": g_amp,
            "eta_l": eta_l,
            "eta_u": eta_u,
            "unit_dphi_mrad": res_u["dphi_mrad"],
            "unit_abs_dtww": res_u["abs_dtww"],
            "hc_fwd_power_mW": p_fwd_mw,
            "hc_il_dB": il_db,
            "hc_C_XOR": cxor,
        }

    return {
        "dphi_disp_mrad": float(dphi_disp * 1e3),
        "theta_0p25pi_cross2_disp": solve_unit_disp(0.25 * np.pi, 2.0),
        "theta_0p25pi_cross0_disp": solve_unit_disp(0.25 * np.pi, 0.0),
        "theta_bal_disp": solve_unit_disp(theta_bal, 2.0),
        "theta_0p50pi_raw_disp": solve_unit_disp(0.50 * np.pi, 2.0),
        "peak_over_theta_cross2_disp": peak_c2,
        "coupler_loss_sensitivity_S3": coupler_loss_sens,
        "geometry_fixed_R2_5um": {
            "R2_um": 5.0,
            "L2_um": float((hm.DL_MZI * 1e6 - 2.0 * np.pi * 5.0) / 2.0),
            "L3_um": 40.0,
            "L4_um": 40.0,
            "four_90deg_arc_um": float(2.0 * np.pi * 5.0),
            "Lu_um": float(40.0 + hm.DL_MZI * 1e6),
            "dL_um": float(hm.DL_MZI * 1e6),
        },
    }


# =============================================================================
# 2. R8b + R2: Strictly Energy-Conserving Time-Domain CMT + Independent RK4 Check
# =============================================================================
def run_r8b_and_r2_tcmt_and_rk4():
    """Verify strictly energy-conserving TCMT (s_out = s_inc - i*sqrt(2*gamma_e)*a)
    in lossless limit across detuning AND as an independent RK4 nonlinear solver check (R2).
    """
    tau_rt = hm.NG * hm.LR / hm.C0
    gamma_e = (hm.KAPPA ** 2) / (2.0 * tau_rt)
    cpl_amp = np.sqrt(2.0 * gamma_e)
    gamma_i_si = (hm.ALPHA0_SI * hm.LR) / (2.0 * tau_rt)
    gamma_tot_si = 3.0 * gamma_e + gamma_i_si
    gamma_tot_ll = 3.0 * gamma_e  # Exact lossless conservation: gamma_tot = 3 * gamma_e
    kerr_c = (OMEGA0 * hm.N2_SI) / (hm.NG * hm.AEFF)
    tpa_c = (0.5 * hm.C0 * hm.BETA_TPA_SI) / (hm.NG * hm.AEFF)

    in_even = np.array([6 * k + np.array([0, 2, 4]) for k in range(hm.N_NODES)])
    out_odd = np.array([6 * k + np.array([1, 3, 5]) for k in range(hm.N_NODES)])
    in_odd = out_odd
    out_even = in_even

    def rk4_steady_state(df_hz, source, alpha0_scale=1.0, n2_scale=1.0, tpa_scale=1.0, dt=0.25e-12, t_total=1.5e-9):
        """Independent RK4 integrator of strictly energy-conserving 13-ring TCMT."""
        dw = 2.0 * np.pi * df_hz
        fb_mat = hm.coupling_map(hm.F0 + df_hz, hm.BIAS_V)
        g_tot = 3.0 * gamma_e + alpha0_scale * gamma_i_si
        kc = n2_scale * kerr_c
        tc = tpa_scale * tpa_c

        # Exact bus-through permutation P (swaps even <-> odd port on each bus: 0<->1, 2<->3, 4<->5):
        # s_out = P @ s_inc - i*cpl_amp*a_port
        # s_inc = fb_mat @ s_out + s_ext  =>  (I - fb_mat @ P) s_inc = s_ext - i*cpl_amp * fb_mat @ a_port
        P_perm = np.zeros((hm.NPORT, hm.NPORT), dtype=complex)
        for p_idx in range(0, hm.NPORT, 2):
            P_perm[p_idx, p_idx + 1] = 1.0
            P_perm[p_idx + 1, p_idx] = 1.0
        inv_sys = np.linalg.inv(np.eye(hm.NPORT, dtype=complex) - fb_mat @ P_perm)
        s_ext = np.zeros(hm.NPORT, dtype=complex)
        s_ext[hm.INPUTS] = source

        def rhs(ap, am):
            a_port = np.zeros(hm.NPORT, dtype=complex)
            a_port[out_odd] = ap[:, None]
            a_port[out_even] = am[:, None]
            s_inc = inv_sys @ (s_ext - 1j * cpl_amp * (fb_mat @ a_port))
            drv_p = np.sum(s_inc[in_even], axis=1)
            drv_m = np.sum(s_inc[in_odd], axis=1)
            pc_p = (abs(ap) ** 2) / tau_rt
            pc_m = (abs(am) ** 2) / tau_rt
            peff_p = pc_p + 2.0 * pc_m
            peff_m = pc_m + 2.0 * pc_p
            dap = -(g_tot + tc * peff_p + 1j * (dw + kc * peff_p)) * ap - 1j * cpl_amp * drv_p
            dam = -(g_tot + tc * peff_m + 1j * (dw + kc * peff_m)) * am - 1j * cpl_amp * drv_m
            return dap, dam, s_inc

        ap = np.zeros(hm.N_NODES, dtype=complex)
        am = np.zeros(hm.N_NODES, dtype=complex)
        n_steps = int(round(t_total / dt))
        for _ in range(n_steps):
            k1p, k1m, _ = rhs(ap, am)
            k2p, k2m, _ = rhs(ap + 0.5 * dt * k1p, am + 0.5 * dt * k1m)
            k3p, k3m, _ = rhs(ap + 0.5 * dt * k2p, am + 0.5 * dt * k2m)
            k4p, k4m, _ = rhs(ap + dt * k3p, am + dt * k3m)
            ap = ap + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
            am = am + (dt / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)

        _, _, s_inc = rhs(ap, am)
        s_out = np.zeros(hm.NPORT, dtype=complex)
        s_out[out_odd] = s_inc[in_even] - 1j * cpl_amp * ap[:, None]
        s_out[out_even] = s_inc[in_odd] - 1j * cpl_amp * am[:, None]
        return s_out, ap, am

    src_79 = np.sqrt(onn.DRIVE_W) * onn.PATTERNS[0]
    p_in = float(np.sum(abs(src_79) ** 2))

    # 1. Verify lossless 18-port conservation of FIXED TCMT at steady state (da/dt = 0 exact solve) across -20 to +20 GHz
    #    For any fixed Kerr-shifted detuning dw_eff, exact lossless TCMT steady state satisfies:
    #      [gamma_tot + i dw_eff] a + i cpl_amp drv = 0,  s_out = P s_inc - i cpl_amp a
    #    Let's verify directly by solving the nonlinear lossless TCMT steady-state equations!
    ll_checks = {}
    P_perm_ll = np.zeros((hm.NPORT, hm.NPORT), dtype=complex)
    for p_idx in range(0, hm.NPORT, 2):
        P_perm_ll[p_idx, p_idx + 1] = 1.0
        P_perm_ll[p_idx + 1, p_idx] = 1.0
    for df_g in (-20.0, -8.0, -3.5, 0.0, 3.5, 8.0, 20.0):
        dw = 2.0 * np.pi * df_g * 1e9
        fb_m = hm.coupling_map(hm.F0 + df_g * 1e9, hm.BIAS_V)
        # Single-ring TCMT lossless scattering matrix S_ring(peff) at arbitrary Kerr shift
        # s_out_b = s_inc_b - i cpl_amp a = s_inc_b - (2 gamma_e / (3 gamma_e + i dw_eff)) sum_j s_inc_j
        # Iteratively solve for exact steady-state peff with n2 != 0, alpha0 = beta_TPA = 0:
        s_ext_ll = np.zeros(hm.NPORT, dtype=complex)
        s_ext_ll[hm.INPUTS] = src_79
        pc_p = np.zeros(hm.N_NODES)
        pc_m = np.zeros(hm.N_NODES)
        for _ in range(500):
            peff_p = pc_p + 2.0 * pc_m
            peff_m = pc_m + 2.0 * pc_p
            cp = (2.0 * gamma_e) / (gamma_tot_ll + 1j * (dw + kerr_c * peff_p))
            cm = (2.0 * gamma_e) / (gamma_tot_ll + 1j * (dw + kerr_c * peff_m))
            S_tcmt = np.zeros((hm.NPORT, hm.NPORT), dtype=complex)
            for k in range(hm.N_NODES):
                blk = np.zeros((6, 6), dtype=complex)
                # CCW: rows [1,3,5], cols [0,2,4] -> I_3 - cp * ones(3,3)
                for ri, r_idx in enumerate((1, 3, 5)):
                    for ci, c_idx in enumerate((0, 2, 4)):
                        blk[r_idx, c_idx] = (1.0 if ri == ci else 0.0) - cp[k]
                # CW: rows [0,2,4], cols [1,3,5] -> I_3 - cm * ones(3,3)
                for ri, r_idx in enumerate((0, 2, 4)):
                    for ci, c_idx in enumerate((1, 3, 5)):
                        blk[r_idx, c_idx] = (1.0 if ri == ci else 0.0) - cm[k]
                S_tcmt[6 * k:6 * (k + 1), 6 * k:6 * (k + 1)] = blk
            s_inc_ll = np.linalg.solve(np.eye(hm.NPORT, dtype=complex) - fb_m @ S_tcmt, s_ext_ll)
            s_out_ll = S_tcmt @ s_inc_ll
            drv_p = np.sum(s_inc_ll[in_even], axis=1)
            drv_m = np.sum(s_inc_ll[in_odd], axis=1)
            ap_ss = (-1j * cpl_amp * drv_p) / (gamma_tot_ll + 1j * (dw + kerr_c * peff_p))
            am_ss = (-1j * cpl_amp * drv_m) / (gamma_tot_ll + 1j * (dw + kerr_c * peff_m))
            new_pcp = (abs(ap_ss) ** 2) / tau_rt
            new_pcm = (abs(am_ss) ** 2) / tau_rt
            if np.linalg.norm(np.r_[new_pcp - pc_p, new_pcm - pc_m]) / (np.linalg.norm(np.r_[new_pcp, new_pcm]) + 1e-12) < 1e-12:
                pc_p, pc_m = new_pcp, new_pcm
                break
            pc_p = 0.75 * pc_p + 0.25 * new_pcp
            pc_m = 0.75 * pc_m + 0.25 * new_pcm
        p_b18 = float(np.sum(abs(s_out_ll[hm.ALL_BOUNDARY]) ** 2))
        ll_checks[f"{df_g:+.1f}_GHz"] = {
            "P_out_over_P_in": p_b18 / p_in,
            "residual": abs(p_b18 / p_in - 1.0),
        }

    # 2. Independent RK4 nonlinear cross-check vs exact Transfer Matrix at 79 mW (-3.5 GHz)
    s_out_nl, _, _ = rk4_steady_state(-3.5e9, src_79, alpha0_scale=1.0, n2_scale=1.0, tpa_scale=1.0, dt=0.25e-12, t_total=1.5e-9)
    tm_nl = hm.solve_honeycomb(hm.F0 - 3.5e9, src_79)
    ports_9_idx = np.concatenate([hm.OUTPUTS, hm.INPUTS])
    port_names = ["Output1", "Output2", "Output3", "Output4", "Monitor", "Ref1", "Ref2", "Ref3", "Ref4"]
    rk4_p9 = (abs(s_out_nl[ports_9_idx]) ** 2 * 1e3).tolist()
    tm_p9 = (np.r_[abs(tm_nl["outputs_5"]) ** 2, abs(tm_nl["refs_4"]) ** 2] * 1e3).tolist()
    rk4_vs_tm_field_err = float(np.max(abs(s_out_nl[hm.OUTPUTS] - tm_nl["outputs_5"])))
    rk4_vs_tm_rel_err = [float((r - t_v) / t_v) for r, t_v in zip(rk4_p9, tm_p9)]

    # 3. Audit Table S3 commercial circuit software port relative errors
    ic_data = json.loads((hm.DATA / "exports" / "ic_verification_metrics.json").read_text(encoding="utf-8"))
    ic_an = [x * 1e3 for x in ic_data["demo_analytic_9_W"]]
    ic_sim = [x * 1e3 for x in ic_data["demo_native_9_W"]]
    table_s3_audit = []
    for name, a_mw, s_mw, r_mw in zip(port_names, ic_an, ic_sim, rk4_p9):
        table_s3_audit.append({
            "port": name,
            "tm_mW": a_mw,
            "circuit_sim_mW": s_mw,
            "rk4_tcmt_mW": r_mw,
            "sim_vs_tm_norm_Pin": abs(s_mw - a_mw) / 79.0,
            "sim_vs_tm_rel_pct": 100.0 * (s_mw - a_mw) / a_mw,
            "rk4_vs_tm_rel_pct": 100.0 * (r_mw - a_mw) / a_mw,
            "port_level_dB_rel_Pin": 10.0 * np.log10(a_mw / 79.0),
        })

    return {
        "fixed_tcmt_lossless_conservation": ll_checks,
        "fixed_tcmt_gamma_tot_ns_inv": float(gamma_tot_si * 1e-9),
        "fixed_tcmt_tau_ph_ps": float(1.0 / (2.0 * gamma_tot_si) * 1e12),
        "rk4_vs_tm_max_field_err_sqrt_W": rk4_vs_tm_field_err,
        "rk4_vs_tm_max_norm_Pin_err": float(max(abs(r - t_v) for r, t_v in zip(rk4_p9, tm_p9)) / 79.0),
        "table_s3_port_audit": table_s3_audit,
    }


# =============================================================================
# 3. R1: Full Silicon SOI (Kerr + TPA + FCD + FCA + Thermo-Optic) AND AlGaAsOI
# =============================================================================
def solve_honeycomb_soi_full_physics(
    f_hz,
    source_4,
    voltage=hm.BIAS_V,
    tau_fc_s=12.2e-12,
    include_fcd=True,
    include_fca=True,
    include_thermal=False,
    r_th_k_per_w=2000.0,
    dn_dt=1.86e-4,
    duty_cycle=1.0,
    cross_factor=2.0,
    edge_mask=None,
    init_ip=None,
    init_im=None,
):
    """Self-consistent steady-state 13-ring SOI solver WITH Kerr + TPA + FCD + FCA (+ optional TO)."""
    fb = hm.coupling_map(f_hz, voltage=voltage, edge_mask=edge_mask)
    s_ext = np.zeros(hm.NPORT, dtype=complex)
    s_ext[hm.INPUTS] = source_4
    lam = hm.C0 / f_hz
    t = float(np.sqrt(1.0 - hm.KAPPA ** 2))
    phi_lin = 2.0 * np.pi * hm.LR * hm.NG * (f_hz - hm.F0) / hm.C0
    kerr_pref = 2.0 * np.pi * hm.LR * hm.N2_SI / lam
    tpa_pref = 0.5 * hm.LR * hm.BETA_TPA_SI

    ip = np.zeros(hm.N_NODES) if init_ip is None else np.asarray(init_ip, dtype=float).copy()
    im = np.zeros(hm.N_NODES) if init_im is None else np.asarray(init_im, dtype=float).copy()
    damp = 0.25 if init_ip is not None else 0.15
    tol = 1e-6 if init_ip is not None else 1e-10
    max_it = 35 if init_ip is not None else 200

    def eval_ring_physics(i_p, i_m):
        # Spatially diffused free-carrier generation from coexisting CCW + CW standing wave:
        # < (I+ + I- + 2 sqrt(I+ I-) cos(2 beta z))^2 > = I+^2 + I-^2 + 4 I+ I-
        i2_eff = i_p ** 2 + i_m ** 2 + (4.0 if cross_factor > 0 else 0.0) * i_p * i_m
        g_gen_m3 = (hm.BETA_TPA_SI / (2.0 * HBAR_OMEGA0)) * i2_eff  # m^-3 s^-1
        n_m3 = g_gen_m3 * tau_fc_s
        n_cm3 = np.maximum(n_m3 * 1e-6, 0.0)

        dn_fcd = -(8.8e-22 * n_cm3 + 8.5e-18 * (n_cm3 ** 0.8)) if include_fcd else np.zeros_like(n_cm3)
        alpha_fca = (1.45e-17 * n_cm3) * 1e2 if include_fca else np.zeros_like(n_cm3)  # m^-1

        ieff_p = i_p + cross_factor * i_m
        ieff_m = i_m + cross_factor * i_p

        # Optical power absorbed inside each ring (linear + TPA + FCA)
        p_circ_p = i_p * hm.AEFF
        p_circ_m = i_m * hm.AEFF
        p_abs_w = hm.LR * (
            (hm.ALPHA0_SI + alpha_fca) * (p_circ_p + p_circ_m)
            + hm.BETA_TPA_SI * (ieff_p * p_circ_p + ieff_m * p_circ_m)
        )
        # Plus reverse-bias p-i-n photocurrent Joule heating if active (~ V_rev * q * G * V_ring)
        dt_k = r_th_k_per_w * duty_cycle * p_abs_w if include_thermal else np.zeros_like(p_abs_w)
        dn_to = dn_dt * dt_k

        phi_p = phi_lin + kerr_pref * ieff_p + (2.0 * np.pi * hm.LR / lam) * (dn_fcd + dn_to)
        phi_m = phi_lin + kerr_pref * ieff_m + (2.0 * np.pi * hm.LR / lam) * (dn_fcd + dn_to)
        art_p = np.exp(-0.5 * hm.LR * (hm.ALPHA0_SI + alpha_fca) - tpa_pref * ieff_p)
        art_m = np.exp(-0.5 * hm.LR * (hm.ALPHA0_SI + alpha_fca) - tpa_pref * ieff_m)
        return phi_p, phi_m, art_p, art_m, n_cm3, dn_fcd, alpha_fca, p_abs_w, dt_k

    def step_map(i_p, i_m):
        phi_p, phi_m, art_p, art_m, n_cm3, dn_fcd, alpha_fca, p_abs_w, dt_k = eval_ring_physics(i_p, i_m)
        rho_p = art_p * (t ** 3)
        rho_m = art_m * (t ** 3)
        ep, em = np.exp(-1j * phi_p), np.exp(-1j * phi_m)
        ep1, em1 = np.exp(-1j * phi_p / 3.0), np.exp(-1j * phi_m / 3.0)
        den_p, den_m = 1.0 - rho_p * ep, 1.0 - rho_m * em

        t0_p = (t - (rho_p / t) * ep) / den_p
        t1_p = -(hm.KAPPA ** 2) * (art_p ** (1.0 / 3.0)) * ep1 / den_p
        t2_p = -(hm.KAPPA ** 2) * t * (art_p ** (2.0 / 3.0)) * (ep1 ** 2) / den_p
        t0_m = (t - (rho_m / t) * em) / den_m
        t1_m = -(hm.KAPPA ** 2) * (art_m ** (1.0 / 3.0)) * em1 / den_m
        t2_m = -(hm.KAPPA ** 2) * t * (art_m ** (2.0 / 3.0)) * (em1 ** 2) / den_m

        S_full = np.zeros((hm.NPORT, hm.NPORT), dtype=complex)
        for k in range(hm.N_NODES):
            blk = np.zeros((6, 6), dtype=complex)
            blk[1, 0] = blk[3, 2] = blk[5, 4] = t0_p[k]
            blk[3, 0] = blk[5, 2] = blk[1, 4] = t1_p[k]
            blk[5, 0] = blk[1, 2] = blk[3, 4] = t2_p[k]
            blk[0, 1] = blk[2, 3] = blk[4, 5] = t0_m[k]
            blk[4, 1] = blk[0, 3] = blk[2, 5] = t1_m[k]
            blk[2, 1] = blk[4, 3] = blk[0, 5] = t2_m[k]
            S_full[6 * k:6 * (k + 1), 6 * k:6 * (k + 1)] = blk

        a_in = np.linalg.solve(np.eye(hm.NPORT, dtype=complex) - fb @ S_full, s_ext)
        a_out = S_full @ a_in

        # Ring-averaged intensities
        c0_p = (-1j * hm.KAPPA) / den_p
        c1_p = c0_p * (art_p ** (1.0 / 3.0)) * ep1
        c2_p = c0_p * t * (art_p ** (2.0 / 3.0)) * (ep1 ** 2)
        c0_m = (-1j * hm.KAPPA) / den_m
        c1_m = c0_m * (art_m ** (1.0 / 3.0)) * em1
        c2_m = c0_m * t * (art_m ** (2.0 / 3.0)) * (em1 ** 2)

        e_in = a_in.reshape(hm.N_NODES, 6)
        ep_in = e_in[:, [0, 2, 4]]
        em_in = e_in[:, [1, 3, 5]]
        new_ip = np.zeros(hm.N_NODES)
        new_im = np.zeros(hm.N_NODES)
        for k in range(hm.N_NODES):
            Dp = np.array([[c0_p[k], c2_p[k], c1_p[k]], [c1_p[k], c0_p[k], c2_p[k]], [c2_p[k], c1_p[k], c0_p[k]]])
            Dm = np.array([[c0_m[k], c1_m[k], c2_m[k]], [c2_m[k], c0_m[k], c1_m[k]], [c1_m[k], c2_m[k], c0_m[k]]])
            new_ip[k] = np.mean(abs(Dp @ ep_in[k]) ** 2) / hm.AEFF
            new_im[k] = np.mean(abs(Dm @ em_in[k]) ** 2) / hm.AEFF
        return new_ip, new_im, a_out, phi_p, phi_m, n_cm3, dn_fcd, alpha_fca, p_abs_w, dt_k

    res_val = 1.0
    for it in range(max_it):
        new_ip, new_im, a_out, phi_p, phi_m, n_cm3, dn_fcd, alpha_fca, p_abs_w, dt_k = step_map(ip, im)
        diff = np.linalg.norm(np.r_[new_ip - ip, new_im - im])
        scale = np.linalg.norm(np.r_[new_ip, new_im]) + 1e-12
        res_val = float(diff / scale)
        if res_val < tol:
            ip, im = new_ip, new_im
            break
        ip = (1.0 - damp) * ip + damp * new_ip
        im = (1.0 - damp) * im + damp * new_im

    if res_val >= tol and init_ip is None:
        sc_ref = max(float(np.max(np.r_[ip, im])), 1e11)

        def res_vec(x):
            xp = np.maximum(x[:hm.N_NODES], 0.0) * sc_ref
            xm = np.maximum(x[hm.N_NODES:], 0.0) * sc_ref
            np_i, nm_i, *_ = step_map(xp, xm)
            return np.r_[np_i - xp, nm_i - xm] / sc_ref

        sol = _scipy_root(res_vec, np.r_[ip, im] / sc_ref, method="hybr", options={"maxfev": 300})
        ip = np.maximum(sol.x[:hm.N_NODES], 0.0) * sc_ref
        im = np.maximum(sol.x[hm.N_NODES:], 0.0) * sc_ref
        new_ip, new_im, a_out, phi_p, phi_m, n_cm3, dn_fcd, alpha_fca, p_abs_w, dt_k = step_map(ip, im)
        res_val = float(np.linalg.norm(np.r_[new_ip - ip, new_im - im]) / (np.linalg.norm(np.r_[new_ip, new_im]) + 1e-12))
    elif res_val >= tol:
        # Vectorized damped relaxation fallback for jittered samples (fast, no 26-col Jacobian)
        for _ in range(80):
            new_ip, new_im, a_out, phi_p, phi_m, n_cm3, dn_fcd, alpha_fca, p_abs_w, dt_k = step_map(ip, im)
            res_val = float(np.linalg.norm(np.r_[new_ip - ip, new_im - im]) / (np.linalg.norm(np.r_[new_ip, new_im]) + 1e-12))
            if res_val < tol:
                ip, im = new_ip, new_im
                break
            ip = 0.85 * ip + 0.15 * new_ip
            im = 0.85 * im + 0.15 * new_im

    return {
        "outputs_5": a_out[hm.OUTPUTS],
        "refs_4": a_out[hm.INPUTS],
        "i_plus": ip,
        "i_minus": im,
        "phi_p": phi_p,
        "phi_m": phi_m,
        "n_cm3": n_cm3,
        "dn_fcd": dn_fcd,
        "alpha_fca_m_inv": alpha_fca,
        "p_abs_mW": p_abs_w * 1e3,
        "dT_K": dt_k,
        "residual": res_val,
    }


def eval_static_xor_generic(solver_fn, drive_w, f_hz, label_str=""):
    """Evaluate 4-pattern XOR contrast & 512 held-out I/Q accuracy with 1% jitter."""
    rng = np.random.default_rng(572)
    n_tr_per, n_te_per = 64, 128
    tr_bits = np.repeat(np.arange(4), n_tr_per)
    te_bits = np.repeat(np.arange(4), n_te_per)
    all_bits = np.r_[tr_bits, te_bits]
    perturbed = onn.PATTERNS[all_bits] * np.sqrt(drive_w) * (1.0 + onn.INPUT_JITTER * rng.standard_normal((len(all_bits), 4)))
    iq_noise_unit = rng.standard_normal((len(all_bits), 8))

    nom_res = [solver_fn(f_hz, np.sqrt(drive_w) * p) for p in onn.PATTERNS]
    nom_waves = np.array([r["outputs_5"] for r in nom_res])
    nom_iq = np.column_stack((nom_waves[:, :4].real, nom_waves[:, :4].imag))
    contrast = float(np.linalg.norm(nom_iq[0] + nom_iq[3] - nom_iq[1] - nom_iq[2]))
    span = float(np.linalg.norm(np.ptp(nom_iq, axis=0))) + 1e-18
    c_xor = contrast / span

    waves = np.array([
        solver_fn(f_hz, v, init_ip=nom_res[b]["i_plus"], init_im=nom_res[b]["i_minus"])["outputs_5"]
        for v, b in zip(perturbed, all_bits)
    ])
    raw_iq = np.column_stack((waves[:, :4].real, waves[:, :4].imag))
    _, acc_nom, _, _, _ = onn.fit_ridge_classifier(
        (raw_iq + 3e-5 * iq_noise_unit)[:len(tr_bits)],
        (raw_iq + 3e-5 * iq_noise_unit)[len(tr_bits):],
        onn.LABELS[tr_bits],
        onn.LABELS[te_bits],
    )
    _, acc_hi, _, _, _ = onn.fit_ridge_classifier(
        (raw_iq + 1.5e-3 * iq_noise_unit)[:len(tr_bits)],
        (raw_iq + 1.5e-3 * iq_noise_unit)[len(tr_bits):],
        onn.LABELS[tr_bits],
        onn.LABELS[te_bits],
    )
    r0 = nom_res[0]
    p_in_mw = float(np.sum(abs(np.sqrt(drive_w) * onn.PATTERNS[0]) ** 2) * 1e3)
    p_fwd_mw = float(np.sum(abs(r0["outputs_5"][:4]) ** 2) * 1e3)
    return {
        "label": label_str,
        "P_in_mW": p_in_mw,
        "P_fwd_mW": p_fwd_mw,
        "IL_dB": float(10.0 * np.log10(max(p_fwd_mw, 1e-15) / p_in_mw)),
        "C_XOR": c_xor,
        "raw_contrast_sqrt_W": contrast,
        "IQ_acc_low_noise": acc_nom,
        "IQ_acc_1p5m_noise": acc_hi,
        "max_dphi_mrad": float(np.max(abs(r0["phi_p"] - r0["phi_m"])) * 1e3),
        "max_residual": float(max(r["residual"] for r in nom_res)),
        "extra": {
            "max_N_cm3": float(np.max(r0["n_cm3"])) if "n_cm3" in r0 else 0.0,
            "max_abs_dn_fcd": float(np.max(abs(r0["dn_fcd"]))) if "dn_fcd" in r0 else 0.0,
            "max_p_abs_mW": float(np.max(r0["p_abs_mW"])) if "p_abs_mW" in r0 else 0.0,
            "max_dT_K": float(np.max(r0["dT_K"])) if "dT_K" in r0 else 0.0,
        },
    }


def run_r1_soi_fcd_and_algaas():
    """Evaluate BOTH:
    (A) Realistic SOI with p-i-n FCD + FCA (+ thermal self-heating diagnostics)
    (B) TPA-free AlGaAsOI pure-Kerr platform at 5x lower power (15.8 mW)
    """
    results = {}

    # A1. Quantitative physics budget at 79 mW SOI (with & without p-i-n, CW vs 1% duty burst)
    src_79 = np.sqrt(onn.DRIVE_W) * onn.PATTERNS[0]
    r_pin_cw = solve_honeycomb_soi_full_physics(hm.F0 + 3.5e9, src_79, tau_fc_s=12.2e-12, include_fcd=True, include_fca=True, include_thermal=False)
    # Check blue detuning sweep for SOI Kerr+TPA+FCD+FCA (tau_fc = 12.2 ps) at 79 mW and 31.6 mW (drive=10 mW)
    soi_fcd_detuning_sweep = {}
    for df_g in (-3.5, 0.0, 3.5, 7.0, 10.0):
        r_d = solve_honeycomb_soi_full_physics(hm.F0 + df_g * 1e9, src_79, tau_fc_s=12.2e-12, include_fcd=True, include_fca=True, include_thermal=False)
        nom_waves = np.array([
            solve_honeycomb_soi_full_physics(hm.F0 + df_g * 1e9, np.sqrt(onn.DRIVE_W) * p, tau_fc_s=12.2e-12, include_fcd=True, include_fca=True)["outputs_5"]
            for p in onn.PATTERNS
        ])
        nom_iq = np.column_stack((nom_waves[:, :4].real, nom_waves[:, :4].imag))
        cx = float(np.linalg.norm(nom_iq[0] + nom_iq[3] - nom_iq[1] - nom_iq[2]) / (np.linalg.norm(np.ptp(nom_iq, axis=0)) + 1e-18))
        soi_fcd_detuning_sweep[f"{df_g:+.1f}_GHz"] = {
            "C_XOR": cx,
            "max_dphi_mrad": float(np.max(abs(r_d["phi_p"] - r_d["phi_m"])) * 1e3),
            "max_N_cm3": float(np.max(r_d["n_cm3"])),
            "max_abs_dn_fcd": float(np.max(abs(r_d["dn_fcd"]))),
            "max_p_abs_mW": float(np.max(r_d["p_abs_mW"])),
            "P_fwd_mW": float(np.sum(abs(r_d["outputs_5"][:4]) ** 2) * 1e3),
            "residual": r_d["residual"],
        }
    results["soi_pin_12p2ps_detuning_sweep_79mW"] = soi_fcd_detuning_sweep

    # Pick optimal blue detuning for SOI p-i-n (12.2 ps) and evaluate full 512-sample XOR
    best_df_key = max(soi_fcd_detuning_sweep, key=lambda k: soi_fcd_detuning_sweep[k]["C_XOR"])
    best_df_ghz = float(best_df_key.split("_")[0])
    results["soi_pin_12p2ps_best_df_GHz"] = best_df_ghz

    # Evaluate static XOR for SOI p-i-n at tau_fc = 12.2 ps (best blue detuning & -3.5 GHz), 25 ps, 50 ps, and 1% duty burst thermal
    results["soi_pin_12p2ps_best_blue_79mW"] = eval_static_xor_generic(
        lambda fh, s, **kw: solve_honeycomb_soi_full_physics(fh, s, tau_fc_s=12.2e-12, include_fcd=True, include_fca=True, include_thermal=True, duty_cycle=0.01, **kw),
        drive_w=0.025, f_hz=hm.F0 + best_df_ghz * 1e9, label_str=f"SOI p-i-n 12.2ps (+{best_df_ghz} GHz, 1% burst)"
    )
    results["soi_pin_12p2ps_neg3p5_79mW"] = eval_static_xor_generic(
        lambda fh, s, **kw: solve_honeycomb_soi_full_physics(fh, s, tau_fc_s=12.2e-12, include_fcd=True, include_fca=True, include_thermal=False, **kw),
        drive_w=0.025, f_hz=hm.F0 - 3.5e9, label_str="SOI p-i-n 12.2ps (-3.5 GHz)"
    )
    results["soi_pin_12p2ps_best_blue_31p6mW"] = eval_static_xor_generic(
        lambda fh, s, **kw: solve_honeycomb_soi_full_physics(fh, s, tau_fc_s=12.2e-12, include_fcd=True, include_fca=True, include_thermal=True, duty_cycle=0.01, **kw),
        drive_w=0.010, f_hz=hm.F0 + best_df_ghz * 1e9, label_str=f"SOI p-i-n 12.2ps (+{best_df_ghz} GHz, 31.6 mW)"
    )
    results["soi_pin_50ps_best_blue_31p6mW"] = eval_static_xor_generic(
        lambda fh, s, **kw: solve_honeycomb_soi_full_physics(fh, s, tau_fc_s=50.0e-12, include_fcd=True, include_fca=True, include_thermal=True, duty_cycle=0.01, **kw),
        drive_w=0.010, f_hz=hm.F0 + best_df_ghz * 1e9, label_str=f"SOI p-i-n 50ps (+{best_df_ghz} GHz, 31.6 mW)"
    )

    # B. TPA-free AlGaAsOI Platform (Chang et al., Nat. Commun. 2020; Pu et al., Optica 2016)
    # n2 = 2.6e-17 m^2/W, beta_TPA = 0, A_eff = 1.1e-13 m^2 (400x600 nm or 300x600 nm), alpha0 = 0.4 dB/cm (9.21 m^-1)
    # n_g = 3.70, R1 = 6 um, kappa = 0.10 => Q ~ 2.13e4, FWHM ~ 9.0 GHz, tau_ph ~ 17.6 ps
    n2_algaas = 2.6e-17
    aeff_algaas = 1.1e-13
    alpha0_algaas = 9.2103  # 0.4 dB/cm
    ng_algaas = 3.70
    # Compute exact Q, FWHM, tau_ph, gamma
    tau_rt_al = ng_algaas * hm.LR / hm.C0
    rho0_al = np.exp(-0.5 * hm.LR * alpha0_algaas) * (hm.T_CPL ** 3)
    gamma_tot_al = (1.0 - rho0_al) / tau_rt_al
    tau_ph_al = 1.0 / (2.0 * gamma_tot_al)
    fwhm_al = 1.0 / (2.0 * np.pi * tau_ph_al)
    q_al = hm.F0 / fwhm_al

    def solve_algaas_honeycomb(f_hz, source_4, voltage=hm.BIAS_V, cross_factor=2.0, init_ip=None, init_im=None):
        """Exact 13-ring AlGaAsOI honeycomb solver (zero TPA/FCD/FCA)."""
        fb = hm.coupling_map(f_hz, voltage=voltage)
        s_ext = np.zeros(hm.NPORT, dtype=complex)
        s_ext[hm.INPUTS] = source_4
        lam = hm.C0 / f_hz
        t = float(np.sqrt(1.0 - hm.KAPPA ** 2))
        phi_lin = 2.0 * np.pi * hm.LR * ng_algaas * (f_hz - hm.F0) / hm.C0
        kerr_pref = 2.0 * np.pi * hm.LR * n2_algaas / lam
        art_const = float(np.exp(-0.5 * hm.LR * alpha0_algaas))
        rho_const = art_const * (t ** 3)

        ip = np.zeros(hm.N_NODES) if init_ip is None else np.asarray(init_ip, dtype=float).copy()
        im = np.zeros(hm.N_NODES) if init_im is None else np.asarray(init_im, dtype=float).copy()
        damp = 0.45 if init_ip is not None else 0.25
        tol = 1e-8 if init_ip is not None else 1e-11
        max_it = 300 if init_ip is not None else 1200
        res_val = 1.0
        for it in range(max_it):
            ieff_p = ip + cross_factor * im
            ieff_m = im + cross_factor * ip
            phi_p = phi_lin + kerr_pref * ieff_p
            phi_m = phi_lin + kerr_pref * ieff_m
            ep, em = np.exp(-1j * phi_p), np.exp(-1j * phi_m)
            ep1, em1 = np.exp(-1j * phi_p / 3.0), np.exp(-1j * phi_m / 3.0)
            den_p, den_m = 1.0 - rho_const * ep, 1.0 - rho_const * em

            t0_p = (t - (rho_const / t) * ep) / den_p
            t1_p = -(hm.KAPPA ** 2) * (art_const ** (1.0 / 3.0)) * ep1 / den_p
            t2_p = -(hm.KAPPA ** 2) * t * (art_const ** (2.0 / 3.0)) * (ep1 ** 2) / den_p
            t0_m = (t - (rho_const / t) * em) / den_m
            t1_m = -(hm.KAPPA ** 2) * (art_const ** (1.0 / 3.0)) * em1 / den_m
            t2_m = -(hm.KAPPA ** 2) * t * (art_const ** (2.0 / 3.0)) * (em1 ** 2) / den_m

            S_full = np.zeros((hm.NPORT, hm.NPORT), dtype=complex)
            for k in range(hm.N_NODES):
                blk = np.zeros((6, 6), dtype=complex)
                blk[1, 0] = blk[3, 2] = blk[5, 4] = t0_p[k]
                blk[3, 0] = blk[5, 2] = blk[1, 4] = t1_p[k]
                blk[5, 0] = blk[1, 2] = blk[3, 4] = t2_p[k]
                blk[0, 1] = blk[2, 3] = blk[4, 5] = t0_m[k]
                blk[4, 1] = blk[0, 3] = blk[2, 5] = t1_m[k]
                blk[2, 1] = blk[4, 3] = blk[0, 5] = t2_m[k]
                S_full[6 * k:6 * (k + 1), 6 * k:6 * (k + 1)] = blk

            a_in = np.linalg.solve(np.eye(hm.NPORT, dtype=complex) - fb @ S_full, s_ext)
            a_out = S_full @ a_in

            c0_p = (-1j * hm.KAPPA) / den_p
            c1_p = c0_p * (art_const ** (1.0 / 3.0)) * ep1
            c2_p = c0_p * t * (art_const ** (2.0 / 3.0)) * (ep1 ** 2)
            c0_m = (-1j * hm.KAPPA) / den_m
            c1_m = c0_m * (art_const ** (1.0 / 3.0)) * em1
            c2_m = c0_m * t * (art_const ** (2.0 / 3.0)) * (em1 ** 2)
            e_in = a_in.reshape(hm.N_NODES, 6)
            ep_in, em_in = e_in[:, [0, 2, 4]], e_in[:, [1, 3, 5]]
            new_ip = np.zeros(hm.N_NODES)
            new_im = np.zeros(hm.N_NODES)
            for k in range(hm.N_NODES):
                Dp = np.array([[c0_p[k], c2_p[k], c1_p[k]], [c1_p[k], c0_p[k], c2_p[k]], [c2_p[k], c1_p[k], c0_p[k]]])
                Dm = np.array([[c0_m[k], c1_m[k], c2_m[k]], [c2_m[k], c0_m[k], c1_m[k]], [c1_m[k], c2_m[k], c0_m[k]]])
                new_ip[k] = np.mean(abs(Dp @ ep_in[k]) ** 2) / aeff_algaas
                new_im[k] = np.mean(abs(Dm @ em_in[k]) ** 2) / aeff_algaas
            diff = np.linalg.norm(np.r_[new_ip - ip, new_im - im])
            scale = np.linalg.norm(np.r_[new_ip, new_im]) + 1e-12
            res_val = float(diff / scale)
            if res_val < tol:
                ip, im = new_ip, new_im
                break
            if it > 200 and res_val > 1e-4:
                damp = max(0.05, damp * 0.99)
            ip = (1.0 - damp) * ip + damp * new_ip
            im = (1.0 - damp) * im + damp * new_im

        p_abs_w = hm.LR * alpha0_algaas * (ip + im) * aeff_algaas
        dt_k = 2000.0 * p_abs_w  # Even at 2000 K/W thermal resistance
        return {
            "outputs_5": a_out[hm.OUTPUTS],
            "refs_4": a_out[hm.INPUTS],
            "i_plus": ip,
            "i_minus": im,
            "phi_p": phi_p,
            "phi_m": phi_m,
            "p_abs_mW": p_abs_w * 1e3,
            "dT_K": dt_k,
            "residual": res_val,
        }

    # Test AlGaAsOI at 15.8 mW (drive_w = 0.005 W, 5x lower than SOI!) and 9.5 mW (drive_w = 0.003 W)
    algaas_15p8 = eval_static_xor_generic(
        solve_algaas_honeycomb, drive_w=0.005, f_hz=hm.F0 - 3.5e9, label_str="AlGaAsOI pure Kerr (15.8 mW)"
    )
    algaas_9p5 = eval_static_xor_generic(
        solve_algaas_honeycomb, drive_w=0.003, f_hz=hm.F0 - 3.5e9, label_str="AlGaAsOI pure Kerr (9.5 mW)"
    )

    # Platform figure-of-merit comparison (gamma = 2*pi*n2 / (lam * A_eff))
    gamma_soi = 2.0 * np.pi * hm.N2_SI / (hm.LAM0 * hm.AEFF)
    gamma_algaas = 2.0 * np.pi * n2_algaas / (hm.LAM0 * aeff_algaas)
    # Typical Si3N4: n2 = 2.4e-19 m^2/W, A_eff = 1.0e-12 m^2 (1.0 um^2)
    gamma_sin = 2.0 * np.pi * 2.4e-19 / (hm.LAM0 * 1.0e-12)

    results["algaas_params"] = {
        "n2_m2_W": n2_algaas,
        "beta_TPA": 0.0,
        "A_eff_m2": aeff_algaas,
        "alpha0_dB_cm": 0.4,
        "n_g": ng_algaas,
        "Q": float(q_al),
        "FWHM_GHz": float(fwhm_al * 1e-9),
        "tau_ph_ps": float(tau_ph_al * 1e12),
    }
    results["algaas_15p8mW"] = algaas_15p8
    results["algaas_9p5mW"] = algaas_9p5
    results["platform_gamma_W_inv_m_inv"] = {
        "SOI": float(gamma_soi),
        "AlGaAsOI": float(gamma_algaas),
        "Si3N4": float(gamma_sin),
        "AlGaAsOI_over_SOI": float(gamma_algaas / gamma_soi),
        "SOI_over_Si3N4": float(gamma_soi / gamma_sin),
    }
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Running Part 1: R8, R2, S3, R1 ===", flush=True)
    r8a = run_r8a_single_unit_consistent()
    print("[R8a] Dispersive single unit @ 0.25pi cross=2: dPhi =", round(r8a["theta_0p25pi_cross2_disp"]["dphi_mrad"], 3),
          "mrad, cross=0:", round(r8a["theta_0p25pi_cross0_disp"]["dphi_mrad"], 3), "mrad", flush=True)
    print("[S3] Coupler loss sensitivity:", json.dumps(r8a["coupler_loss_sensitivity_S3"], indent=2), flush=True)

    r8b_r2 = run_r8b_and_r2_tcmt_and_rk4()
    print("[R8b] Fixed TCMT lossless conservation residuals:",
          {k: f"{v['residual']:.2e}" for k, v in r8b_r2["fixed_tcmt_lossless_conservation"].items()}, flush=True)
    print("[R2] Independent RK4 vs TM max field err:", f"{r8b_r2['rk4_vs_tm_max_field_err_sqrt_W']:.4e} sqrt(W)", flush=True)
    for row in r8b_r2["table_s3_port_audit"]:
        print(f"  {row['port']:8s}: TM={row['tm_mW']:.4f} mW ({row['port_level_dB_rel_Pin']:.1f} dB) | "
              f"Sim={row['circuit_sim_mW']:.4f} ({row['sim_vs_tm_rel_pct']:+.2f}%) | "
              f"RK4={row['rk4_tcmt_mW']:.4f} ({row['rk4_vs_tm_rel_pct']:+.2f}%)", flush=True)

    r1 = run_r1_soi_fcd_and_algaas()
    print("[R1] SOI p-i-n 12.2ps detuning sweep:", json.dumps(r1["soi_pin_12p2ps_detuning_sweep_79mW"], indent=2), flush=True)
    print("[R1] SOI p-i-n best blue 79mW:", r1["soi_pin_12p2ps_best_blue_79mW"], flush=True)
    print("[R1] SOI p-i-n best blue 31.6mW:", r1["soi_pin_12p2ps_best_blue_31p6mW"], flush=True)
    print("[R1] AlGaAsOI 15.8mW:", r1["algaas_15p8mW"], flush=True)
    print("[R1] AlGaAsOI 9.5mW:", r1["algaas_9p5mW"], flush=True)
    print("[R1] Platform gamma (W^-1 m^-1):", r1["platform_gamma_W_inv_m_inv"], flush=True)

    out = {"r8a_and_s3": r8a, "r8b_and_r2": r8b_r2, "r1_soi_and_algaas": r1}
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
