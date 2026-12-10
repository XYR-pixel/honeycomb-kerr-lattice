"""Near-resonance SOI TCMT with a first-order per-ring thermal model."""

import numpy as np

from rerun import hm, rc, suite

TAU_FC = 12.2e-12
TAU_TH = 10e-6
R_TH = 2000.0
V_REVERSE = 15.0
DN_DT = 1.86e-4
DUTY = 0.0015
DETUNING_HZ = 3.5e9
Q_E = 1.602176634e-19
PEAK_W = 0.079
SYMBOL_S = 25e-12
OFF_TAIL_S = 1e-9
TEMP_TOL_K = 1e-5
TEMP_RESIDUAL_MAX_K = 5e-4
RING_VOLUME = hm.LR * hm.AEFF


def optical_heat(pc_p, pc_m, n_cm3):
    power = pc_p + pc_m
    p2_eff = pc_p ** 2 + pc_m ** 2 + 4.0 * pc_p * pc_m
    p_linear = (hm.LR * hm.ALPHA0_SI) * power
    p_fca = (hm.LR * 1.45e-15) * n_cm3 * power
    p_tpa = (hm.LR * hm.BETA_TPA_SI / hm.AEFF) * p2_eff
    return p_linear, p_tpa, p_fca


def response(drive, temp_initial, *, substeps=10, rth=R_TH, tail=True):
    """Use the manuscript exponential TCMT update with an added local thermal state."""
    n_symbol, n_slots, n_inputs = drive.shape
    assert n_slots == 5 and n_inputs == 4
    dt = SYMBOL_S / (n_slots * substeps)
    off_steps = round(OFF_TAIL_S / dt) if tail else 0
    n_steps = n_symbol * n_slots * substeps + off_steps
    fb_u, fb_l = hm.coupling_map_split(hm.F0 + DETUNING_HZ, hm.BIAS_V)
    d_l, d_u = rc.TAU_LOWER / dt, rc.TAU_UPPER / dt
    buf_len = max(int(np.ceil(max(d_l, d_u))) + 5, 10)
    out_buf = np.zeros((buf_len, hm.NPORT), dtype=complex)
    buf_idx = 0
    a_p = np.zeros(hm.N_NODES, dtype=complex)
    a_m = np.zeros_like(a_p)
    n = np.zeros(hm.N_NODES)
    temp = temp_initial.copy()
    history = np.empty((4, n_steps, hm.N_NODES))
    out_slots = np.empty((n_symbol, n_slots, len(rc.OBS_PORTS_DEFAULT)), dtype=complex)
    dt_integrals = np.zeros(2)
    inp = np.zeros(4, dtype=complex)
    decay_n = np.exp(-dt / TAU_FC)
    tau_rt = suite.TAU_RT_SI
    gamma_tot = suite.GAMMA_TOT_SI
    cpl = suite.CPL_AMP_SI
    kerr, tpa = suite.KERR_SI, suite.TPA_SI
    dw = 2 * np.pi * DETUNING_HZ
    shift = suite.OMEGA0 / hm.NG
    g_pref = hm.BETA_TPA_SI * 1e-6 / (2 * suite.HBAR_OMEGA0 * hm.AEFF ** 2)
    n_step_pref = TAU_FC * (1 - decay_n)
    fca_pref = 0.5 * hm.C0 / hm.NG * 1e2
    th_inc = -np.expm1(-dt / TAU_TH)
    th_step_gain = rth * th_inc
    joule_pref = V_REVERSE * Q_E * RING_VOLUME * 1e6 / TAU_FC
    tpa_heat_pref = hm.LR * hm.BETA_TPA_SI / hm.AEFF
    lin_heat_pref = hm.LR * hm.ALPHA0_SI
    fca_heat_pref = hm.LR * 1.45e-15
    port_set = rc.OBS_PORTS_DEFAULT
    out_now = np.empty(hm.NPORT, dtype=complex)
    frame_steps = n_symbol * n_slots * substeps
    drive_slots = drive.reshape(-1, 4)
    for step in range(n_steps):
        live = step < frame_steps
        if live:
            slot, sub = divmod(step, substeps)
            inp = drive_slots[slot]
        elif step == frame_steps:
            inp = np.zeros(4, dtype=complex)
        s_u = suite._interp_linear(out_buf, buf_idx, buf_len, d_u)
        s_l = suite._interp_linear(out_buf, buf_idx, buf_len, d_l)
        inc = fb_u @ s_u + fb_l @ s_l
        inc[hm.INPUTS] += inp
        drv_p = np.sum(inc[rc.IN_EVEN], axis=1)
        drv_m = np.sum(inc[rc.IN_ODD], axis=1)
        pc_p, pc_m = abs(a_p) ** 2 / tau_rt, abs(a_m) ** 2 / tau_rt
        peff_p, peff_m = pc_p + 2 * pc_m, pc_m + 2 * pc_p
        p2_eff = pc_p ** 2 + pc_m ** 2 + 4.0 * pc_p * pc_m
        n = n * decay_n + (g_pref * p2_eff) * n_step_pref
        dn_fcd = -(8.8e-22 * n + 8.5e-18 * n ** 0.8)
        dw_fc = shift * dn_fcd
        gamma_fca = fca_pref * (1.45e-17 * n)
        dw_common = dw + dw_fc + shift * DN_DT * temp
        rp = -(gamma_tot + gamma_fca + tpa * peff_p) - 1j * (dw_common + kerr * peff_p)
        rm = -(gamma_tot + gamma_fca + tpa * peff_m) - 1j * (dw_common + kerr * peff_m)
        ep, em = np.exp(rp * dt), np.exp(rm * dt)
        a_p = ep * a_p + ((ep - 1.0) / rp) * (-1j * cpl * drv_p)
        a_m = em * a_m + ((em - 1.0) / rm) * (-1j * cpl * drv_m)
        out_now[rc.OUT_ODD] = inc[rc.IN_EVEN] - 1j * cpl * a_p[:, None]
        out_now[rc.OUT_EVEN] = inc[rc.IN_ODD] - 1j * cpl * a_m[:, None]
        out_buf[buf_idx] = out_now
        buf_idx = (buf_idx + 1) % buf_len

        heat_w = (
            (lin_heat_pref + fca_heat_pref * n) * (pc_p + pc_m)
            + tpa_heat_pref * p2_eff + joule_pref * n
        )
        temp += th_step_gain * heat_w - th_inc * temp
        history[0, step] = pc_p
        history[1, step] = pc_m
        history[2, step] = n
        history[3, step] = temp
        out_boundary = out_now[hm.ALL_BOUNDARY]
        dt_integrals[0] += float(np.vdot(inp, inp).real)
        dt_integrals[1] += float(np.vdot(out_boundary, out_boundary).real)
        if live and sub == substeps - 1:
            symbol, v = divmod(slot, n_slots)
            out_slots[symbol, v] = out_now[port_set]
    return out_slots, history, dt_integrals * dt, dt, off_steps * dt


def thermal_stats(history, optical_integrals, dt, t_on, cycle, dtail, start_temp):
    pc_p, pc_m, n, temp = history
    plin, ptpa, pfca = optical_heat(pc_p, pc_m, n)
    optical = plin + ptpa + pfca
    current = (Q_E * RING_VOLUME * 1e6 / TAU_FC) * n
    joule = V_REVERSE * current
    heat = optical + joule
    p_heat_avg = dt * np.sum(heat, axis=0) / cycle
    t_mean = R_TH * p_heat_avg
    in_energy, out_energy = optical_integrals
    absorption_energy = float(optical.sum() * dt)
    generated_charge_from_tpa = Q_E * ptpa.sum() * dt / (2 * suite.HBAR_OMEGA0)
    collected_charge = current.sum() * dt
    # Capture the exact integrated relation up to the split-step approximation
    # and verify that the off tail has returned optical and carrier states to zero.
    return {
        "cycle_us": float(cycle * 1e6), "optical_on_ns": float(t_on * 1e9),
        "resolved_off_tail_ns": float(dtail * 1e9), "carrier_end_cm-3": n[-1].tolist(),
        "P_circ_plus_minus_peak_mW_per_ring": ((pc_p + pc_m).max(axis=0) * 1e3).tolist(),
        "carrier_peak_cm-3_per_ring": n.max(axis=0).tolist(),
        "optical_absorption_peak_mW_per_ring": (optical.max(axis=0) * 1e3).tolist(),
        "linear_absorption_peak_mW_per_ring": (plin.max(axis=0) * 1e3).tolist(),
        "TPA_peak_mW_per_ring": (ptpa.max(axis=0) * 1e3).tolist(),
        "FCA_peak_mW_per_ring": (pfca.max(axis=0) * 1e3).tolist(),
        "I_photo_peak_mA_per_ring": (current.max(axis=0) * 1e3).tolist(),
        "Joule_peak_mW_per_ring": (joule.max(axis=0) * 1e3).tolist(),
        "total_heat_peak_mW_per_ring": (heat.max(axis=0) * 1e3).tolist(),
        "cycle_mean_heat_mW_per_ring": (p_heat_avg * 1e3).tolist(),
        "cycle_mean_delta_T_K_per_ring": t_mean.tolist(),
        "peak_delta_T_K_per_ring": np.maximum(temp.max(axis=0), start_temp).tolist(),
        "start_delta_T_K_per_ring": start_temp.tolist(),
        "delta_T_on_end_K_per_ring": temp[round(t_on / dt) - 1].tolist(),
        "energy_balance": {
            "in_J": float(in_energy), "all_18_out_J": float(out_energy),
            "ring_absorption_J": absorption_energy,
            "relative_residual_in_minus_out_minus_abs": float(
                (in_energy - out_energy - absorption_energy) / in_energy
            ),
            "TPA_generated_carrier_charge_C": float(generated_charge_from_tpa),
            "swept_charge_C": float(collected_charge),
            "relative_charge_mismatch": float(collected_charge / generated_charge_from_tpa - 1),
        },
    }


def periodic_burst(drive, *, substeps=10):
    t_on = len(drive) * SYMBOL_S
    cycle = t_on / DUTY
    initial = np.zeros(hm.N_NODES)
    error_list = []
    window_history = []
    for attempt in range(6):
        out, hist, energies, dt, tail_duration = response(drive, initial, substeps=substeps)
        dark = cycle - t_on - tail_duration
        decay = np.exp(-dark / TAU_TH)
        next_initial = hist[3, -1] * decay
        error = float(np.max(abs(next_initial - initial)))
        error_list.append(error)
        window = out[-40:].mean(axis=(0, 1))
        window_history.append(np.column_stack((window.real, window.imag)).tolist())
        approximate = attempt == 5 and max(error_list[-3:]) < TEMP_RESIDUAL_MAX_K
        if error < TEMP_TOL_K or approximate:
            diagnostics = thermal_stats(hist, energies, dt, t_on, cycle, tail_duration, initial)
            diagnostics["periodic_start_max_errors_K"] = error_list
            diagnostics["periodic_final_1ns_field_per_pass_sqrt_W"] = window_history
            diagnostics["periodic_start_quality"] = "approximate" if approximate else "strict"
            diagnostics["dt_ps"] = dt * 1e12
            return out, diagnostics
        if attempt == 0:
            # Exact periodic initial value if the first-cycle heating waveform
            # stayed unchanged, used only to initialize the fixed point.
            initial = next_initial / (-np.expm1(-cycle / TAU_TH))
        else:
            initial = next_initial
    raise RuntimeError(f"Thermal-periodic initial condition did not converge: {error_list}")


def readout(out, noise_rel):
    n_symbol = len(out)
    iq = np.concatenate((out.real, out.imag), axis=-1).reshape(n_symbol, -1)
    intensity = (abs(out) ** 2).reshape(n_symbol, -1)
    rng = np.random.default_rng(1234)
    iq += (noise_rel * (iq.std() + 1e-12)) * rng.standard_normal(iq.shape)
    intensity += (noise_rel * (intensity.std() + 1e-12)) * rng.standard_normal(intensity.shape)
    return iq, intensity
