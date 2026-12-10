"""Run the common SOI p-i-n operating condition and the non-simulation audits."""

import time

import numpy as np

import audits
from rerun import ROOT, CHECKPOINTS, TEST, describe, dump, hm, onn, rc, read, report_resources, suite
import thermal_tcmt as thermal
import run_r8_r2_r1_physics as static_source

DP_SEED = 2026


def saved_calculation(name, compute, substeps=10):
    path = CHECKPOINTS / "pin" / f"{name}_sub{substeps}.json"
    if path.exists():
        return read(path)
    print(f"[start] PIN {name} substeps={substeps}", flush=True)
    start = time.perf_counter()
    data = {**compute(), "elapsed_s": time.perf_counter() - start, "resources": report_resources()}
    dump(path, data)
    print(f"[done] PIN {name} substeps={substeps} {data['elapsed_s']:.2f}s {data['resources']}", flush=True)
    return data


def test_against_inherited():
    _, u, _ = rc.generate_narma10(np.random.default_rng(DP_SEED), n_len=96)
    outputs, _, _, _, _ = thermal.response(
        audits.encode(u, 0.06), np.zeros(hm.N_NODES), rth=0.0, tail=False
    )
    now = thermal.readout(outputs, 2e-4)
    old = suite.run_reservoir_conservative(
        u, pin_w=0.06, df_hz=3.5e9, include_fc=True, tau_fc_s=12.2e-12,
        noise_rel=2e-4, noise_seed=1234, voltage=hm.BIAS_V
    )
    diffs = [float(np.max(abs(n - o))) for n, o in zip(now, old)]
    scales = [float(np.max(abs(o))) for o in old]
    if max(np.array(diffs) / scales) > 1e-11:
        raise ValueError(f"Cold TCMT replay does not match the reference: {diffs}")
    return {
        "n_symbols": len(u), "seed": DP_SEED, "P_scale_W": .060, "R_th_K_W": 0.0,
        "max_absolute_feature_diffs_IQ_intensity": diffs,
        "max_feature_diff_over_max_reference_IQ_intensity": (np.array(diffs) / scales).tolist(),
    }


def static_pattern(index):
    pattern = onn.PATTERNS[index]
    source = np.sqrt(thermal.PEAK_W / np.sum(abs(pattern) ** 2)) * pattern
    drive = np.broadcast_to(source, (2200, 5, 4))
    output, diagnostics = thermal.periodic_burst(drive)
    # The last 1 ns avoids optical/carrier transients and defines an end-of-burst level.
    averaged = output[-40:, :, :5].mean(axis=(0, 1))
    raw = static_source.solve_honeycomb_soi_full_physics(
        hm.F0 + thermal.DETUNING_HZ, source, voltage=hm.BIAS_V,
        tau_fc_s=thermal.TAU_FC, include_thermal=False
    )
    return {
        "pattern_id": index, "input_complex_sqrt_W": audits.pack_complex(source),
        "pattern_input_mW_each_and_sum": (audits.slots_power(drive[:1, :1])[0, 0] * 1e3).tolist(),
        "AB_inputs": [int(pattern[1].real > 0), int(pattern[2].real > 0)],
        "output_complex_sqrt_W_final_window": audits.pack_complex(averaged),
        "window_power_avg_in_4_forward_mW": float((abs(output[-40:, :, :4]) ** 2).sum(axis=-1).mean() * 1e3),
        "thermal": diagnostics,
        "legacy_cold_scattering_crosscheck": {
            "optical_peak_absorption_mW_per_ring": raw["p_abs_mW"].tolist(),
            "carrier_cm-3_per_ring": raw["n_cm3"].tolist(),
            "output_complex_sqrt_W": audits.pack_complex(raw["outputs_5"]),
            "stationary_relative_residual": float(raw["residual"]),
        },
    }


def contrast(outputs):
    iq = np.column_stack((outputs[:, :4].real, outputs[:, :4].imag))
    raw = float(np.linalg.norm(iq[0] + iq[3] - iq[1] - iq[2]))
    span = float(np.linalg.norm(np.ptp(iq, axis=0)))
    return {"C_XOR": raw / span, "raw_contrast_sqrt_W": raw, "normalization_span_sqrt_W": span}


def static_result():
    patterns = [saved_calculation(f"static{index}", lambda: static_pattern(index)) for index in range(4)]
    hot = np.array([r["output_complex_sqrt_W_final_window"] for r in patterns])
    cold = np.array([r["legacy_cold_scattering_crosscheck"]["output_complex_sqrt_W"] for r in patterns])
    output = hot[..., 0] + 1j * hot[..., 1]
    cold_output = cold[..., 0] + 1j * cold[..., 1]
    return {
        "readout": "I/Q from the four forward logic outputs, averaged over the final 1 ns "
                   "of independent periodic, constant-amplitude bursts per pattern.",
        "input": "Four deterministic phase-coded truth-table patterns, no input jitter; "
                 "contrast computed from complex means. Classifier accuracy is unavailable for the new static protocol.",
        **contrast(output), "patterns": patterns,
        "legacy_cold_scattering_nominal_patterns_only": contrast(cold_output),
        "forward_insertion_loss_pattern_00_dB": float(10 * np.log10(
            patterns[0]["window_power_avg_in_4_forward_mW"] / (1e3 * thermal.PEAK_W)
        )),
    }


def dynamic(task, seed, p_scale, substeps):
    if task == "dXOR":
        _, bits = audits.mc_xor_data()
        drive = audits.encode(2 * bits - 1, p_scale)
        outputs, therm = thermal.periodic_burst(drive, substeps=substeps)
        iq, intensity = thermal.readout(outputs, noise_rel=5e-4)
        metric = {
            "lags": [1, 2, 3],
            "IQ_accuracy": rc.eval_delayed_xor(iq, bits, 100, 900, (1, 2, 3)),
            "intensity_accuracy": rc.eval_delayed_xor(intensity, bits, 100, 900, (1, 2, 3)),
        }
    else:
        _, u, y = rc.generate_narma10(np.random.default_rng(seed), n_len=2200)
        drive = audits.encode(u, p_scale)
        outputs, therm = thermal.periodic_burst(drive, substeps=substeps)
        iq, intensity = thermal.readout(outputs, noise_rel=2e-4)
        metric = {"IQ_NMSE": rc.eval_narma10_nmse(iq, y)[0], "intensity_NMSE": rc.eval_narma10_nmse(intensity, y)[0]}
    power = audits.frame_power(drive, task)
    if power["all"]["peak_mW"][-1] > 1e3 * thermal.PEAK_W + 1e-10:
        raise ValueError("Peak input constraint exceeded")
    return {"seed": seed, **metric, "actual_input": power, "thermal": therm}


def maxima(scenarios):
    keys = [
        "peak_delta_T_K_per_ring", "cycle_mean_delta_T_K_per_ring",
        "carrier_peak_cm-3_per_ring", "optical_absorption_peak_mW_per_ring", "I_photo_peak_mA_per_ring",
        "Joule_peak_mW_per_ring", "total_heat_peak_mW_per_ring",
    ]
    result = {}
    for key in keys:
        values = np.array([entry["thermal"][key] for entry in scenarios.values()])
        i, j = np.unravel_index(values.argmax(), values.shape)
        result[key.removesuffix("_per_ring")] = {
            "value": float(values[i, j]), "scenario": list(scenarios)[i], "ring": int(j) + 1,
        }
    result["max_relative_optical_balance_residual"] = max(abs(
        x["thermal"]["energy_balance"]["relative_residual_in_minus_out_minus_abs"]
    ) for x in scenarios.values())
    result["max_relative_charge_balance_residual"] = max(abs(
        x["thermal"]["energy_balance"]["relative_charge_mismatch"]
    ) for x in scenarios.values())
    return result


def run_audits():
    print("[audit] evaluating physical encoding, phase convention, and boundary ports", flush=True)
    dump(ROOT / "model_audits.json", {
        "input_power": audits.power_audit(), "phase_reference": audits.phase_audit(),
        "boundary_ports": audits.boundary_audit(),
    })



def run():
    run_audits()
    p_factor = float(audits.slots_power(audits.encode([-1, 1], 1.0))[..., -1].max())
    # Slot power is a convex quadratic in u. Its maximum on [-1,1] is
    # realized at an endpoint, independent of the seeds used for scoring.
    p_scale = thermal.PEAK_W / p_factor
    configuration = {
        "AMZI_bias": "Nominal, fixed by the original nominal static reference prior to rerun",
        "AMZI_bias_volts": hm.BIAS_V.tolist(), "AMZI_edge_order": hm.EDGES,
        "detuning_GHz": thermal.DETUNING_HZ * 1e-9, "tau_fc_ps": thermal.TAU_FC * 1e12,
        "reverse_bias_V": thermal.V_REVERSE, "duty_fraction": thermal.DUTY,
        "R_th_K_per_W_per_ring": thermal.R_TH, "tau_th_us": thermal.TAU_TH * 1e6,
        "dn_dT_K_inv": thermal.DN_DT, "ring_volume_m3": thermal.RING_VOLUME,
        "shared_peak_constraint_W": thermal.PEAK_W, "RC_P_scale_W": p_scale,
        "max_encoded_peak_per_W_P_scale": p_factor,
        "thermal_schedule": "Repeat each complete burst periodically, including washout and training. "
                            "The dXOR burst is 37.5 ns, static and NARMA bursts are 55 ns. "
                            "Period is on-time / 0.0015. Resolve a 1 ns optical/carrier off tail explicitly; "
                            "integrate remaining dark interval analytically. Scale is fixed using the exact slot "
                            "power envelope for u in [-1,1]. Report actual active interval means in each result.",
        "heat_model": "Each ring uses dT/dt=(R_th*(P_lin+P_TPA+P_FCA+V_rev*I_ph)-T)/tau_th, "
                      "with the TO phase feedback +(omega0/n_g)*(dn/dT)*T in the TCMT detuning coefficient. "
                      "P_TPA uses the same standing-wave cross term as carrier generation, "
                      "with P_TPA=2*hbar*omega0*G*V_ring. I_ph=q*V_ring*N/tau_fc assumes all effective "
                      "carrier removal is collected. Treat all modeled ring optical loss as local heat, "
                      "excluding AMZI, dark leakage, series-resistance parasitics and inter-ring heat transport. "
                      "This is a lumped modeled estimate for the assumed repeated burst, without a device-scale "
                      "calibration or a guaranteed worst-case temperature for arbitrary inputs and packaging.",
        "thermal_detuning_GHz_per_K": float(hm.F0 * thermal.DN_DT / hm.NG * 1e-9),
        "noise_seed": 1234, "noise_relative": {"dXOR": 5e-4, "NARMA-10": 2e-4},
        "symbol_ps": 25.0, "mask_seed": 42, "slots": 5, "dt_ps": 0.5,
    }
    dump(CHECKPOINTS / "pin" / "operating_condition.json", configuration)
    baseline = saved_calculation("cold_TCMT_equivalence", test_against_inherited)
    static = static_result()
    dxor = saved_calculation("dXOR", lambda: dynamic("dXOR", DP_SEED, p_scale, 10))
    test = [
        saved_calculation(f"NARMA_{seed}", lambda: dynamic("NARMA-10", seed, p_scale, 10))
        for seed in TEST
    ]
    # A representative refinement quantifies how well the inherited 0.5 ps step
    # survives the increased PIN peak power, without tuning the nominal result.
    refined_dx = saved_calculation("dXOR", lambda: dynamic("dXOR", DP_SEED, p_scale, 20), 20)
    refined_na = saved_calculation("NARMA_2026", lambda: dynamic("NARMA-10", DP_SEED, p_scale, 20), 20)
    scenarios = {f"static_{x['pattern_id']}": x for x in static["patterns"]}
    scenarios["dXOR"] = dxor
    scenarios.update({f"NARMA-10_{x['seed']}": x for x in test})
    results = {
        "operating_condition": configuration,
        "solver_cold_replay": baseline,
        "static_XOR": static,
        "dXOR": dxor,
        "NARMA-10": {
            "per_seed": test, "IQ_NMSE": describe([x["IQ_NMSE"] for x in test]),
            "intensity_NMSE": describe([x["intensity_NMSE"] for x in test]),
            "actual_input_aggregate": audits.pooled_power([x["actual_input"] for x in test]),
        },
        "worst_observed_across_primary_trace_cases": maxima(scenarios),
        "convergence_0p25_ps": {"dXOR": refined_dx, "NARMA_2026": refined_na},
        "limitations": "Heat and carrier metrics refer to these actual test traces or four truth-table patterns. "
                       "Optical settling is simulated in both cases, with the same rates and optical peak. "
                       "The steady-state segmented scattering check excludes heating and is a cross-check only. "
                       "Thermal mean is R_th times cycle-average dissipation; for a 25–36.67 us repetition period "
                       "the peak within a burst is a different metric.",
    }
    dump(ROOT / "pin_results.json", results)
