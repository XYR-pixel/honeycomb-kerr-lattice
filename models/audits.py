"""Shared ROIs and physical power/phase/18-port audits for the resubmission."""

import numpy as np

from rerun import describe, hm, onn, rc

DT_PS = 0.5
SLOTS = 5
SPLITS = {
    "MC": {"washout": (0, 100), "train": (100, 1000), "test": (1000, 1500)},
    "dXOR": {"washout": (0, 100), "train": (100, 1000), "test": (1000, 1500)},
    "NARMA-10": {"washout": (0, 200), "train": (200, 1600), "test": (1600, 2200)},
}


def encoding():
    rng = np.random.default_rng(42)
    mask = rng.uniform(0.35, 1.0, size=(4, 5)) * np.exp(
        1j * rng.uniform(-np.pi, np.pi, size=(4, 5))
    )
    mask /= np.sqrt(np.mean(np.sum(abs(mask) ** 2, axis=0)))
    bias = np.array([0.8, -0.6j, 0.7, -0.5], dtype=complex)
    bias /= np.linalg.norm(bias)
    return mask, bias


def encode(u, scale_w):
    mask, bias = encoding()
    return np.sqrt(scale_w) * (0.55 * bias + 0.55 * np.asarray(u)[:, None, None] * mask.T)


def pack_complex(a):
    return np.stack([a.real, a.imag], axis=-1).tolist()


def mc_xor_data():
    rng = np.random.default_rng(2026)
    mc = rng.uniform(-1.0, 1.0, size=1500)
    bits = rng.integers(0, 2, size=1500)
    return mc, bits


def slots_power(drive):
    port_w = abs(drive) ** 2
    return np.concatenate([port_w, port_w.sum(axis=-1, keepdims=True)], axis=-1)


def power_row(power, start, stop):
    frame = 1e3 * power[start:stop]
    weights = frame.reshape(-1, frame.shape[-1])
    peak_flat = np.argmax(weights, axis=0)
    return {
        "mean_mW": weights.mean(axis=0).tolist(),
        "peak_mW": weights.max(axis=0).tolist(),
        "peak_at_symbol_and_slot_zero_based": [
            [start + int(i // frame.shape[1]), int(i % frame.shape[1])] for i in peak_flat
        ],
        "count_symbols": int(stop - start),
        "count_slots": int(weights.shape[0]),
    }


def frame_power(drive, task):
    power = slots_power(drive)
    return {
        "all": power_row(power, 0, len(drive)),
        **{part: power_row(power, *bounds) for part, bounds in SPLITS[task].items()},
    }


def pooled_power(runs):
    return {
        split: {
            "pooled_mean_mW": np.mean([x[split]["mean_mW"] for x in runs], axis=0).tolist(),
            "pooled_peak_mW": np.max([x[split]["peak_mW"] for x in runs], axis=0).tolist(),
            "mean_of_per_seed_peaks_mW": np.mean([x[split]["peak_mW"] for x in runs], axis=0).tolist(),
            "sample_SD_of_per_seed_peaks_mW": np.std(
                [x[split]["peak_mW"] for x in runs], axis=0, ddof=1
            ).tolist(),
        } for split in runs[0]
    }


def power_audit():
    mask, bias = encoding()
    seeds = list(range(2026, 2036))
    v_seeds = list(range(3026, 3036))
    mc, bits = mc_xor_data()
    result = {
        "source": "run_r4_r6_r7_r9_rc_suite.py / run_reservoir_conservative; "
                  "run_round2_fixes.py / main; run_rc_benchmarks.py / generate_narma10",
        "unit": "Port waves are sqrt(W), the 0.060/0.012 W quantities under the square root "
                "are encoding constants P_scale. Squared magnitudes give physical injected watts.",
        "column_order": ["Input_1", "Input_2", "Input_3", "Input_4", "total_simultaneous"],
        "complex_array_order": "[real,imaginary]; mask is input-by-slot",
        "mask_seed": 42, "bias": pack_complex(bias), "mask": pack_complex(mask),
        "bit_generation": "PCG64 seed 2026, 1500 uniform MC draws first, then 1500 integer bits",
        "peak_definition": "Observed max across the symbol interval and all five 5 ps slots, "
                           "each held through ten 0.5 ps steps. Total compares simultaneous "
                           "sum across the four ports, not the sum of four independent maxima.",
        "mean_definition": "Equal-duration slot average with the optical burst active or continuous input on. "
                           "Values exclude downstream coupling and loss and do not include dark gaps.",
        "zero_based_symbol_slices_half_open": SPLITS,
        "NARMA10_test_seeds": seeds, "NARMA10_bias_selection_seeds": v_seeds, "platforms": {},
    }
    for name, scale in (("SOI instantaneous", .060), ("AlGaAsOI", .012)):
        na = {
            str(seed): frame_power(encode(rc.generate_narma10(np.random.default_rng(seed))[1], scale), "NARMA-10")
            for seed in seeds + v_seeds
        }
        result["platforms"][name] = {
            "P_scale_W": scale,
            "MC": {"seed": 2026, "split_metrics": frame_power(encode(mc, scale), "MC")},
            "dXOR": {"seed": 2026, "split_metrics": frame_power(encode(2 * bits - 1, scale), "dXOR")},
            "NARMA-10": {
                "per_seed": na,
                "representative_seed": 2026,
                "aggregate_test": pooled_power([na[str(seed)] for seed in seeds]),
                "aggregate_selection": pooled_power([na[str(seed)] for seed in v_seeds]),
            },
        }
    return result


def phase_audit():
    wavelength = 1555.83e-9
    n_rounded = 2.3462
    order = 57
    phi = 2 * np.pi * hm.LR * n_rounded / wavelength
    phi_target = 2 * np.pi * order
    dphi = {
        str(df * 1e-9): 2 * np.pi * hm.LR * hm.NG * df / hm.C0
        for df in (-3.5e9, 0, +3.5e9)
    }
    beta0 = 2 * np.pi / hm.LAM0
    arm_delta = beta0 * (
        hm.N_EFF_MZI * hm.DL_MZI + (hm.TRIM_N - hm.N_EFF_MZI) * hm.TRIM_L
    )
    arm_order = round(arm_delta / (2 * np.pi))
    return {
        "audit_lambda_nm": wavelength * 1e9, "model_lambda_nm": hm.LAM0 * 1e9,
        "model_f0_Hz": hm.F0, "radius_um": hm.R1 * 1e6, "circumference_um": hm.LR * 1e6,
        "rounded_mode_neff": n_rounded, "raw_mode_neff": hm.NEFF0, "group_index": hm.NG,
        "unreferenced_cold_phase_rad": phi, "unreferenced_cold_phase_round_trips": phi / (2 * np.pi),
        "unreferenced_cold_phase_mod_2pi_rad": float(phi % (2 * np.pi)),
        "target_order": order, "target_phase_rad": phi_target,
        "model_subtracted_offset_equivalent_neff": order * wavelength / hm.LR,
        "additive_phase_correction_at_f0_rad": phi_target - phi,
        "additive_phase_correction_with_unrounded_inputs_rad": phi_target - beta0 * hm.LR * hm.NEFF0,
        "cold_phi_model_at_detunings_rad": dphi,
        "affine_ring_phase": "Phi_lin = 2*pi*L_r*n_g*(f-f0)/c; "
                             "the static subsegments use exp(-i Phi/3), exp(-i 2Phi/3). "
                             "m=57 is a representative gauge because it is divisible by 3.",
        "ring_bus_phase": "Static t=sqrt(1-kappa^2), cross=-i*kappa. "
                          "TCMT drive and emission -i*sqrt(2*gamma_e), no t prefactor; "
                          "all three port weights are 1, no absolute beta0 ring phase.",
        "amzi": {
            "n_eff": hm.N_EFF_MZI, "n_g": hm.N_G_MZI, "trim_n_eff": hm.TRIM_N,
            "trim_um": hm.TRIM_L * 1e6, "lower_um": hm.L4_MZI * 1e6,
            "upper_um": (hm.L4_MZI + hm.DL_MZI) * 1e6, "delta_L_um": hm.DL_MZI * 1e6,
            "V_pi": hm.V_PI, "cold_interarm_turns_nearest_integer": arm_order,
            "cold_zero_bias_interarm_phase_residual_rad": float(arm_delta - 2 * np.pi * arm_order),
            "dispersion_at_neg3p5GHz_rad": float(2 * np.pi * (-3.5e9) * rc.DELTA_TAU_MZI),
            "lower_delay_ps": rc.TAU_LOWER * 1e12, "upper_delay_ps": rc.TAU_UPPER * 1e12,
            "model": "beta_nom=2*pi*(f0*n_eff_MZI+n_g_MZI*df)/c; "
                     "beta_trim=2*pi*(f0*n_trim+n_g_MZI*df)/c; "
                     "phi_l=beta_nom*L4; phi_u=beta_nom*(L4+DL-Ltrim)+beta_trim*Ltrim+pi*(V/Vpi)^2; "
                     "p=exp(-i*phi); C=[[1,-i],[-i,1]]/sqrt(2); M=g C diag(p_u,p_l) C, with g=1.",
        },
    }


def boundary_audit():
    entries = []
    groups = (
        (hm.INPUTS, "input", True),
        (hm.INPUT_COMP, "input_complement", False),
        (hm.OUTPUTS, "forward", False),
        (hm.OUTPUT_COMP, "forward_complement", False),
    )
    for indices, group, injected in groups:
        for index, k in enumerate(indices, 1):
            k = int(k)
            ring, local_k = divmod(k, 6)
            ring += 1
            connection = next(name for name, pair in hm.PAIRS[ring].items() if pair == local_k // 2)
            readout = k in rc.OBS_PORTS_DEFAULT
            channel = f"Ref_{index}" if injected else (connection if readout else None)
            entries.append({
                "edge_bus": connection, "group": group, "ring": ring, "port": hm.PORTS[local_k],
                "solver_port_zero_based": k, "injected": injected, "baseline_task_readout": bool(readout),
                "readout_channel": channel, "in_lossless_boundary_power_sum": True,
            })
    assert list(hm.ALL_BOUNDARY) == [entry["solver_port_zero_based"] for entry in entries]
    assert len({entry["solver_port_zero_based"] for entry in entries}) == 18
    assert sum(entry["injected"] for entry in entries) == 4
    assert sum(entry["baseline_task_readout"] for entry in entries) == 9
    return {
        "rows": entries,
        "lossless_sum": "Sum squared outgoing waves over all 18 boundary ports; compare it to the "
                        "sum squared incident source waves at the four driven ports.",
        "baseline_dynamic_readout_order": ["Output_1", "Output_2", "Output_3", "Output_4", "Monitor",
                                            "Ref_1", "Ref_2", "Ref_3", "Ref_4"],
        "static_XOR_readout_for_PIN_rerun": ["Output_1", "Output_2", "Output_3", "Output_4"],
        "reflection": "Ref_i is the outgoing solution wave at exactly the injected Input_i index, "
                      "sampled by an external optical circulator. Each of the four input buses "
                      "and five output-side buses contributes two open lattice endpoints.",
    }
