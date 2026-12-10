"""Checkpointed, serial run for the Optics Letters five-bias protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from runtime import limit_native_threads

limit_native_threads()

import numpy as np
import psutil
from threadpoolctl import threadpool_info

from bias_statistics import describe, paired
import honeycomb_paper_model as hm
import run_onn_and_network_sweeps as onn
import run_rc_benchmarks as rc
import run_r4_r6_r7_r9_rc_suite as suite

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "build" / "rerun"
REFERENCE = REPO / "data" / "reference"
CHECKPOINTS = ROOT / "checkpoints"
SELECTION = tuple(range(3026, 3036))
TEST = tuple(range(2026, 2036))
BIASES = {
    "Nominal bias": hm.BIAS_V.copy(),
    "Balanced 50/50": np.full(len(hm.EDGES), onn.balanced_amzi_voltage(onn.F_TEST)),
    "Central hex +0.35 V": hm.BIAS_V + np.array([0.35] * 6 + [0.0] * 9),
    "0.70x bias": hm.BIAS_V * 0.70,
    "Zero bias (0 V)": np.zeros(len(hm.EDGES)),
}
ZERO = "Zero bias (0 V)"
PLATFORMS = {
    "SOI": {"platform": "soi", "pin_w": 0.06, "tpa_scale": 1.0},
    "AlGaAsOI": {"platform": "algaas", "pin_w": 0.012, "tpa_scale": 0.0},
}
PROCESS = psutil.Process()


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_sources():
    sources = sorted((REPO / "models").glob("*.py")) + sorted((REPO / "data" / "inputs").glob("*.json"))
    sources += [
        REFERENCE / "historical_nonlinear.json",
        REFERENCE / "revision_part2_rc_r1_r4_r6_r7_r9.json",
    ]
    return {path.relative_to(REPO).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources}


def report_resources():
    children = PROCESS.children(recursive=True)
    if children:
        raise RuntimeError(f"Simulation process limit exceeded: {len(children) + 1}")
    memory = PROCESS.memory_info()
    return {
        "pid": PROCESS.pid,
        "simulation_processes": len(children) + 1,
        "os_threads": PROCESS.num_threads(),
        "rss_MiB": memory.rss / 2**20,
        "peak_rss_MiB": getattr(memory, "peak_wset", memory.rss) / 2**20,
        "available_system_MiB": psutil.virtual_memory().available / 2**20,
    }


def row(phase, platform, bias, seed, linear=False):
    i = list(BIASES).index(bias)
    path = CHECKPOINTS / phase / f"{platform}_{i}_{'linear' if linear else 'NL'}_{seed}.json"
    config = {
        **PLATFORMS[platform], "n2_scale": 0.0 if linear else 1.0, "df_hz": -3.5e9,
        "include_fc": False, "symbol_ps": 25.0, "n_virt": 5, "substeps": 10,
        "mask_seed": 42, "cross_factor": 2.0, "delay_mode": "split",
        "interp_mode": "linear", "noise_rel": 2e-4, "noise_seed": 1234,
        "voltage": BIASES[bias].tolist(),
    }
    if linear:
        config["tpa_scale"] = 0.0
    identifiers = {"seed": seed, "platform": platform, "bias": bias, "config": config}
    if path.exists():
        saved = read(path)
        if any(saved[key] != value for key, value in identifiers.items()):
            raise RuntimeError(f"Checkpoint configuration differs: {path}")
        return saved
    print(f"[start] {phase} {platform} {bias} seed={seed} linear={linear}", flush=True)
    start = time.perf_counter()
    _, u, y = rc.generate_narma10(np.random.default_rng(seed), n_len=2200)
    iq, intensity = suite.run_reservoir_conservative(u, **config)
    result = {
        **identifiers, "IQ": rc.eval_narma10_nmse(iq, y)[0],
        "intensity": rc.eval_narma10_nmse(intensity, y)[0],
        "provenance": "fresh TCMT", "elapsed_s": time.perf_counter() - start,
        "resources": report_resources(),
    }
    dump(path, result)
    print(f"[done] {phase} {platform} {bias} {seed} IQ={result['IQ']:.8f} "
          f"intensity={result['intensity']:.8f} {result['elapsed_s']:.2f}s "
          f"{result['resources']}", flush=True)
    return result


def select_biases():
    selection = {}
    for platform in PLATFORMS:
        candidates = {}
        for bias in BIASES:
            rows = [row("selection", platform, bias, seed) for seed in SELECTION]
            iq = [entry["IQ"] for entry in rows]
            candidates[bias] = {"IQ_NMSE_in_seed_order": iq, **describe(iq)}
        selected = min(candidates, key=lambda key: candidates[key]["mean"])
        selection[platform] = {"candidates": candidates, "selected_bias": selected}
        dump(CHECKPOINTS / "bias_selection.json", {
            "selection_seeds": SELECTION, "results": selection,
            "objective": "minimum unrounded mean seed I/Q NMSE; ties follow input bias order",
        })
        print(f"[selection locked] {platform}: {selected}", flush=True)
    return selection


def fir30():
    output = []
    for seed in TEST:
        raw, _, y = rc.generate_narma10(np.random.default_rng(seed), n_len=2200)
        x = np.column_stack([np.roll(raw, k) for k in range(1, 31)])
        output.append(rc.eval_narma10_nmse(x, y)[0])
    historical = read(REFERENCE / "revision_part2_rc_r1_r4_r6_r7_r9.json")
    old = historical["narma10_10seed_summary"]["Linear FIR (L=30)"]["all_seeds"]
    err = float(max(abs(np.asarray(output) - old)))
    if err > 2e-9:
        raise ValueError(f"Recomputed FIR30 disagrees with historical data: {err}")
    return output, err


def historical_nl(platform, bias, rows_qa):
    archive = read(REFERENCE / "historical_nonlinear.json")
    if archive["test_seeds"] != list(TEST):
        raise ValueError("Archived test seed order differs")
    records = archive["unified_results"]
    prefix = "SOI" if platform == "SOI" else "AlGaAsOI 12mW"
    key = f"{prefix} | {bias}"
    raw = records[key]
    result = {"IQ": raw["NARMA10_IQ_seeds"], "intensity": raw["NARMA10_Int_seeds"]}
    errors = {
        readout: max(abs(r[readout] - result[readout][TEST.index(r["seed"])]) for r in rows_qa)
        for readout in result
    }
    if max(errors.values()) > 2e-8:
        raise ValueError(f"Historical per-seed replay disagrees for {key}: {errors}")
    return result, {
        "source": (REFERENCE / "historical_nonlinear.json").relative_to(REPO).as_posix(),
        "key": key, "replayed_seeds": [r["seed"] for r in rows_qa], "max_abs_errors": errors,
        "matching_provenance": "Archived nonlinear sweep: ascending seeds, same exact voltage generation, "
        "platform, detuning, material, encoding scale, run_reservoir_conservative, and inherited defaults. "
        "The noise magnitude/seed, sequence generator, split, ridge implementation and feature definitions agree.",
    }


def test_bias(platform, bias, fir, with_fir):
    replay = [row("test", platform, bias, seed) for seed in (TEST[0], TEST[-1])]
    nl, provenance = historical_nl(platform, bias, replay)
    # Run all requested matched linear cases, including nominal if it happens to be selected.
    linear = [row("test", platform, bias, seed, linear=True) for seed in TEST]
    by_readout = {}
    for readout in ("IQ", "intensity"):
        linear_values = [r[readout] for r in linear]
        data = {
            "per_seed": [
                {"seed": seed, "NL": a, "matched_linear": b, **({"FIR30": c} if with_fir else {})}
                for seed, a, b, c in zip(TEST, nl[readout], linear_values, fir)
            ],
            "NL": describe(nl[readout]), "matched_linear": describe(linear_values),
            "vs_matched_linear": paired(nl[readout], linear_values),
        }
        if with_fir:
            data["vs_FIR30"] = paired(nl[readout], fir)
        by_readout[readout] = data
    return {"bias": bias, "NL_provenance": provenance, "readouts": by_readout}


def run_selection_and_test():
    selection = select_biases()
    fir, err = fir30()
    result = {
        "selection_seeds": SELECTION, "test_seeds": TEST,
        "test_seed_disclosure": "The original analysis already swept 2026–2035. "
        "These seeds were set aside for scoring in this rerun and were not used to choose these biases.",
        "rule": "Per platform, smallest unrounded mean I/Q NMSE across seeds 3026–3035. "
        "Order in BIASES resolves an exact tie. Intensity is evaluated at the I/Q-selected configuration.",
        "platform_parameters": PLATFORMS, "AMZI_edges": hm.EDGES,
        "bias_voltages_V": {k: v.tolist() for k, v in BIASES.items()},
        "split": {"washout": 200, "train": 1400, "test": 600, "ridge_validation_train_tail": 280},
        "ridge_grid": [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        "symbol_ps": 25.0, "slots": 5, "dt_ps": 0.5, "mask_seed": 42,
        "noise_seed": 1234, "relative_NARMA_noise": 2e-4, "detuning_GHz": -3.5,
        "selection": selection, "test": {},
        "FIR30": {
            "results_in_seed_order": fir, **describe(fir), "max_abs_error_vs_original": err,
            "definition": "readout-independent scalar digital input baseline with raw u[n-1] through u[n-30]; "
            "identical target, train/validation/test indices and ridge fitting; no optical readout or receiver noise. "
            "Comparison to intensity is valid as a digital benchmark, not as a detection-matched optical control.",
        },
    }
    for platform, choice in selection.items():
        result["test"][platform] = test_bias(platform, choice["selected_bias"], fir, with_fir=True)
        dump(ROOT / "bias_results.json", result)
    al_selected = selection["AlGaAsOI"]["selected_bias"]
    if al_selected == ZERO:
        result["AlGaAsOI_zero_bias_control"] = {"reuses_selected": True}
    else:
        result["AlGaAsOI_zero_bias_control"] = test_bias("AlGaAsOI", ZERO, fir, with_fir=False)
    dump(ROOT / "bias_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "bias", "pin", "audits"), default="all")
    stage = parser.parse_args().stage
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise RuntimeError("BLAS thread limit was not applied")
    print({"python": sys.version.split()[0], "numpy": np.__version__, "resources": report_resources()}, flush=True)
    if stage == "audits":
        from pin_and_power import run_audits
        run_audits()
        return

    before = snapshot_sources()
    provenance = CHECKPOINTS / "source_hashes_initial.json"
    if provenance.exists() and read(provenance) != before:
        raise ValueError("Code or input data changed since the checkpoints in build/rerun were created")
    if not provenance.exists():
        dump(provenance, before)

    if stage in ("all", "bias"):
        result = ROOT / "bias_results.json"
        if not result.exists() or "AlGaAsOI_zero_bias_control" not in read(result):
            run_selection_and_test()
    if stage in ("all", "pin"):
        from pin_and_power import run
        run()
    after = snapshot_sources()
    dump(ROOT / "source_integrity.json", {"all_unchanged": before == after, "initial": before, "final": after})
    if before != after:
        raise RuntimeError("Input hash changed during computation")


if __name__ == "__main__":
    sys.modules["rerun"] = sys.modules[__name__]
    main()
