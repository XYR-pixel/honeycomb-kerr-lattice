"""Train and independently assess fixed-Out2 Boolean functions using S20–S23."""
import argparse
from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter, time

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_trainable_mesh_logic import (
    ACYCLIC_MASK, FIXED_RANDOM_SEED, INPUT_JITTER, IQ_NOISE, fit_threshold, normalize, patterns,
)
from trainable_mesh_physics import ALGAAS, THETA_NOMINAL
from trainable_mesh_tcmt import OUTPUT, Protocol, TCMT
from run_trainable_mesh_round2_diagnostics import FIXTURES, json_write, terminal_summary


PHYSICS = replace(ALGAAS, kappa=.05, loss_db_cm=.1, detuning_ghz=-.6, power_mw=10.)
PROTOCOL = Protocol(maximum_hold_ps=32000.)
TRAIN_SEED = 40201210
TEST_SEED = 40961210
POOL_SEED = 40751001
FUNCTION_SEED = 40131003
DETUNE_SEED = 40331001
TRAIN_COUNT = 256
TEST_COUNT = 512
POOL_COUNT = 64
RESTARTS = 3
EVALS = 42
FINALISTS = 3
CLEAN_SHORTLIST = 14
XOR = 6
PARITY = 150
FAMILIES = {
    "full": (None, 1., 2., True),
    "tree": (ACYCLIC_MASK, 1., 2., True),
    "linear_full": (None, 0., 0., True),
    "linear_tree": (ACYCLIC_MASK, 0., 0., True),
    "fixed_random": (None, 1., 2., False),
    "spm_only": (None, 1., 0., True),
    "xpm_only": (None, 0., 2., True),
}
BASE = ("full", "tree", "linear_full", "linear_tree", "fixed_random")


def deadline_check(deadline):
    if deadline is not None and time() >= deadline:
        raise TimeoutError("Computation deadline reached")


def module(family, theta, shift=0.):
    mask, spm, xpm, _ = FAMILIES[family]
    condition = PHYSICS.as_linear() if spm == xpm == 0. else PHYSICS
    return TCMT(condition, theta, mask, spm=spm, xpm=xpm, resonance_shift_ghz=shift)


def label_for(bits, function_id):
    return (function_id >> np.arange(2**bits)) & 1


def truth_table(bits):
    codes = np.array([[int(x) for x in format(i, f"0{bits}b")] for i in range(2**bits)])
    # Integer weight and cut enumeration gives the complete small-n families:
    # 14 of 16 for two inputs and 104 of 256 for three. Verify both counts.
    attainable = set()
    powers = 2**np.arange(len(codes))
    for weights in product(range(-3, 4), repeat=bits):
        scores = codes @ weights
        for cut in np.r_[np.unique(scores), np.max(scores)+1]:
            attainable.add(int((scores >= cut) @ powers))
    rows = {}
    for index in range(2**(2**bits)):
        label = label_for(bits, index)
        rows[index] = {"id": index, "codes": ["".join(map(str, c)) for c in codes],
                       "labels": label.tolist(), "linearly_separable": index in attainable}
    return rows


def function_manifest(out):
    two, three = truth_table(2), truth_table(3)
    assert sum(row["linearly_separable"] for row in two.values()) == 14
    assert sum(row["linearly_separable"] for row in three.values()) == 104
    rng = np.random.default_rng(FUNCTION_SEED)
    ids = np.array(list(three))
    # Predetermined stratified random sample, including the explicit parity anchor.
    nonlinear = [i for i in ids if i != PARITY and not three[i]["linearly_separable"]]
    linear = [i for i in ids if three[i]["linearly_separable"]]
    more = np.r_[rng.choice(nonlinear, size=23, replace=False),
                 rng.choice(linear, size=16, replace=False)]
    manifest = {"2": list(two.values()), "3": [three[i] for i in np.r_[PARITY, rng.permutation(more)]],
                "function_seed": FUNCTION_SEED, "n_separable_in_all_256": 104,
                "n_nonlinear_threshold_in_selected_40": 24}
    json_write(out/"function_manifest.json", manifest)
    return manifest


def samples(bits, test=False):
    seed, n = (TEST_SEED, TEST_COUNT) if test else (TRAIN_SEED, TRAIN_COUNT)
    rng = np.random.default_rng(np.random.SeedSequence([seed, bits]))
    clean = patterns("xor" if bits == 2 else "parity3", PHYSICS.power_mw*1e-3)[0]
    code = rng.permutation(np.repeat(np.arange(len(clean)), n//len(clean)))
    jitter = INPUT_JITTER * rng.normal(size=(n, clean.shape[1]))
    source = normalize(clean[code]*(1+jitter), PHYSICS.power_mw*1e-3)
    noise = IQ_NOISE * (rng.normal(size=n) + 1j*rng.normal(size=n))
    return clean, source, code, noise


def proxy_ramp(model, wave, warm=None):
    if warm is not None:
        result = model.stationary(wave, warm)
        if result is not None:
            return result
    if model.condition.linear:
        return model.stationary(wave)
    state = None
    for f in (.18, .45, .72, 1.):
        solved = model.stationary(np.sqrt(f)*wave, state)
        if solved is None:
            return None
        state = solved
    return state


def proxy_scores(model, waves, warm=None):
    states = [proxy_ramp(model, wave, None if warm is None else warm[i]) for i, wave in enumerate(waves)]
    if any(state is None for state in states):
        return None, None
    states = np.asarray(states)
    return model.field(states, waves)[:, OUTPUT].real, states


def rank(scores, label):
    threshold, correct, width = fit_threshold(scores, label)
    margin = (2*label-1)*(scores-threshold)
    finite = margin[np.isfinite(margin)]
    return correct, width, float(np.min(finite)) if len(finite) else -np.inf


def gap(scores, label):
    return float(np.min(scores[label==1]) - np.max(scores[label==0]))


def packed_theta(theta):
    return np.round(np.mod(theta, 2*np.pi), 9).tobytes()


def pool(family, bits, waves, out, deadline):
    path = out/f"pool_{bits}_{family}.npz"
    if path.exists():
        data = np.load(path)
        return list(zip(data["theta"], data["scores"], data["states"], data["dynamic"])), int(data["failures"])
    rng = np.random.default_rng(np.random.SeedSequence([POOL_SEED, bits]))
    fixed = np.random.default_rng(FIXED_RANDOM_SEED).uniform(0, 2*np.pi, len(THETA_NOMINAL))
    anchor = np.array(json.loads(FIXTURES.read_text(encoding="utf-8"))["algaas_00"]["theta_rad"])
    candidates = [THETA_NOMINAL, anchor, fixed]
    for i in range(POOL_COUNT - len(candidates)):
        width = (.22, .55, 1.15, 2., None, None)[i % 6]
        theta = rng.uniform(0, 2*np.pi, len(THETA_NOMINAL)) if width is None else (
            (anchor if i % 2 else THETA_NOMINAL) + width*rng.normal(size=len(THETA_NOMINAL)))
        candidates.append(np.mod(theta, 2*np.pi))
    if not FAMILIES[family][3]:
        candidates = [fixed]
    rows, partially_resolved = [], []
    failures = 0
    for theta in candidates:
        deadline_check(deadline)
        model = module(family, theta)
        nominal = simulation(model, waves)
        dynamic = bool(nominal.converged.all())
        if dynamic:
            score, states = nominal.output.real, nominal.state
        else:
            score, states = proxy_scores(model, waves)
        if score is None:
            failures += 1
            if nominal.converged.any():
                partial = nominal.output.real.copy()
                partial[~nominal.converged] = np.nan
                partially_resolved.append((theta, partial, nominal.state, False))
            continue
        rows.append((theta, score, states, dynamic))
    # Preserve the same phase budget when no candidate has a full algebraic or
    # dynamical score. Partial clean trajectories can seed a noisy attempt,
    # but cannot enter the gradient proxy or qualify anyone for coverage.
    if not rows and FAMILIES[family][3]:
        rows = partially_resolved
    if rows:
        theta, scores, states, dynamic = map(np.asarray, zip(*rows))
    else:
        theta, scores, states, dynamic = [], [], [], []
    np.savez_compressed(path, theta=theta, scores=scores, states=states, dynamic=dynamic, failures=failures)
    print("pool", bits, family, len(rows), int(np.sum(dynamic)), failures, flush=True)
    return rows, failures


def refine(family, waves, label, seed, consider, restart, deadline):
    theta, score, states = seed
    valid = np.ones(len(label), dtype=bool)
    if restart == 2:
        cut, _, _ = fit_threshold(score, label)
        valid = ((score >= cut) == label)
        if len(np.unique(label[valid])) != 2:
            valid[:] = True
    positive, negative = (label == 1) & valid, (label == 0) & valid
    temperature = max(IQ_NOISE, (0.015 if restart == 0 else .005)*np.ptp(score))
    scale = max(.006, np.ptp(score))
    count, failures = 0, 0
    latest_theta, latest_states = theta.copy(), states

    def objective(theta):
        nonlocal count, failures, latest_theta, latest_states
        deadline_check(deadline)
        if count >= EVALS:
            raise StopIteration
        count += 1
        model = module(family, theta)
        scores, states = proxy_scores(model, waves, latest_states)
        if scores is None:
            failures += 1
            return 10.+np.sum((theta-latest_theta)**2), 2*(theta-latest_theta)
        latest_states, latest_theta = states, theta.copy()
        consider(theta, scores)
        a, b = -scores[positive]/temperature, scores[negative]/temperature
        l1, l0 = logsumexp(a), logsumexp(b)
        weights = np.zeros(len(label))
        weights[positive], weights[negative] = -np.exp(a-l1), np.exp(b-l0)
        derivatives = np.array([model.phase_gradient(states[i], waves[i]) for i in np.flatnonzero(valid)])
        return temperature*(l1+l0)/scale, weights[valid] @ derivatives / scale

    try:
        minimize(objective, theta, method="L-BFGS-B", jac=True,
                 options={"maxiter": EVALS, "maxfun": EVALS, "maxls": 14,
                          "gtol": 1e-8, "ftol": 1e-11})
    except StopIteration:
        pass
    return count, failures


def simulation(model, source):
    return model.march(source, PROTOCOL)


def raw_files(path, result, source, code, noise, clean):
    np.savez_compressed(path, source=source, pattern=code, iq_noise=noise,
                        field=result.output, converged=result.converged, hold_ps=result.hold_ps,
                        residual=result.scaled_residual, state_drift=result.state_drift_relative,
                        output_drift=result.output_drift, clean_out=clean.output,
                        clean_converged=clean.converged)


def quality(result, code, noise, label, threshold):
    values = (result.output+noise).real
    margins = (2*label[code]-1)*(values-threshold)
    good = ((values >= threshold) == label[code]) & result.converged
    per_pattern = []
    for i in range(len(label)):
        at = code == i
        actual = at & result.converged
        per_pattern.append({"code_index": i, "n": int(at.sum()), "correct": int(good[at].sum()),
                            "unresolved": int(np.sum(at & ~result.converged)),
                            "p05_margin_sqrt_W": float(np.quantile(margins[actual], .05)) if np.any(actual) else None})
    def finite_max(values):
        valid = values[np.isfinite(values)]
        return float(np.max(valid)) if len(valid) else None

    return {"n": len(good), "correct": int(good.sum()), "accuracy": float(good.mean()),
            "unresolved": int(np.sum(~result.converged)),
            "nonfinite_trajectories": int(np.sum(~np.isfinite(result.output))),
            "max_window_out2_drift_sqrt_W": finite_max(result.output_drift),
            "max_window_state_relative_drift": finite_max(result.state_drift_relative),
            "max_scaled_residual": finite_max(result.scaled_residual),
            "max_hold_ps": float(np.max(result.hold_ps)), "per_pattern": per_pattern}


def training(out, family, bits, index, bank, split, cache, deadline):
    path = out/f"fit_{bits}_{family}_{index:03d}.json"
    if path.exists():
        return
    clean, source, code, noise = split
    label = label_for(bits, index)
    start_clock = perf_counter()
    candidates = {}

    def consider(theta, score):
        key = packed_theta(theta)
        if key not in candidates:
            candidates[key] = (rank(score, label), np.mod(theta, 2*np.pi))

    rows, pool_failures = bank
    n_eval, failed = 0, 0
    can_train = FAMILIES[family][3]
    warm_dynamic = [row[:3] for row in rows if row[3]]
    warm_proxy = [row[:3] for row in rows if np.isfinite(row[1]).all()]
    starters = warm_dynamic or warm_proxy
    if can_train and starters and len(np.unique(label)) == 2:
        by_gap = sorted(starters, key=lambda row: gap(row[1], label), reverse=True)
        by_rank = sorted(starters, key=lambda row: rank(row[1], label), reverse=True)
        starts = (by_gap[0], by_gap[min(1, len(starters)-1)], by_rank[0])
        for restart, seed in enumerate(starts):
            n, bad = refine(family, clean, label, seed, consider, restart, deadline)
            n_eval += n
            failed += bad
    for theta, score, _, dynamic in rows:
        if not dynamic:
            consider(theta, score)
    if not can_train and not rows:
        theta = np.random.default_rng(FIXED_RANDOM_SEED).uniform(0, 2*np.pi, len(THETA_NOMINAL))
        candidates[packed_theta(theta)] = ((0, 0., 0.), theta)
    ranked = sorted(candidates.values(), key=lambda row: row[0], reverse=True)
    clean_checked, screened = [], []
    for proxy_rank, theta in ranked:
        if any(np.max(abs(np.angle(np.exp(1j*(theta-other))))) < .085 for other in clean_checked):
            continue
        deadline_check(deadline)
        nominal = simulation(module(family, theta), clean)
        clean_checked.append(theta)
        if nominal.converged.any():
            values = nominal.output.real.copy()
            values[~nominal.converged] = np.nan
            rank_nominal = rank(values, label)
            screened.append((int(nominal.converged.sum()), rank_nominal, theta, nominal, proxy_rank))
        if len(clean_checked) == (CLEAN_SHORTLIST if can_train else 1):
            break
    for theta, score, _ in warm_dynamic:
        cached = cache.get(packed_theta(theta))
        screened.append((len(clean), rank(score, label), theta, cached[0] if cached else None, rank(score, label)))
    screened.sort(key=lambda item: item[:2], reverse=True)
    retain = []
    for item in screened:
        theta = item[2]
        if any(np.max(abs(np.angle(np.exp(1j*(theta-other[2]))))) < .085 for other in retain):
            continue
        retain.append(item)
        if len(retain) == (FINALISTS if can_train else 1):
            break
    trials = []
    for _, _, theta, nominal, proxy_rank in retain:
        deadline_check(deadline)
        key = packed_theta(theta)
        if key not in cache:
            model = module(family, theta)
            if nominal is None:
                nominal = simulation(model, clean)
            result = simulation(model, source)
            cache[key] = nominal, result
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        nominal, result = cache[key]
        value = (result.output+noise).real
        value[~result.converged] = np.nan
        cut, _, width = fit_threshold(value, label[code])
        if not np.isfinite(cut):
            continue
        train_info = quality(result, code, noise, label, cut)
        margin = (2*label-1)*(nominal.output.real-cut)
        margin[~np.isfinite(margin)] = -np.inf
        candidate_rank = (int(nominal.converged.all() and result.converged.all()),
                          train_info["correct"], float(np.min(margin)), float(width))
        trials.append((candidate_rank, theta, cut, train_info, nominal, result, proxy_rank))
    record = {"family": family, "bits": bits, "id": index, "label": label.tolist(),
              "train_seed": TRAIN_SEED, "pool_success": len(warm_proxy), "pool_failures": pool_failures,
              "pool_partial_fallback": len(rows)-len(warm_proxy),
              "pool_fully_time_domain_resolved": len(warm_dynamic),
              "proxy_refinement_evals": n_eval, "proxy_refinement_failures": failed,
              "extra_clean_time_domain_screened": len(clean_checked),
              "time_domain_finalists_attempted": len(retain), "time_domain_finalists_scored": len(trials),
              "seconds": perf_counter()-start_clock}
    if trials:
        _, theta, cut, train_info, nominal, result, proxy_rank = max(trials, key=lambda trial: trial[0])
        record.update({"theta_rad": theta.tolist(), "threshold_sqrt_W": cut, "training": train_info,
                       "clean_time_domain_converged": nominal.converged.tolist(),
                       "clean_time_domain_readout_sqrt_W": [
                           float(value) if np.isfinite(value) else None for value in nominal.output.real],
                       "proxy_rank": [int(proxy_rank[0]), *[float(value) if np.isfinite(value) else None
                                                          for value in proxy_rank[1:]]]})
        raw_files(path.with_suffix(".npz"), result, source, code, noise, nominal)
    json_write(path, record)
    print("fit", bits, family, index, (record.get("training") or {}).get("correct"),
          (record.get("training") or {}).get("unresolved"), f'{record["seconds"]:.2f}s', flush=True)


def testing(out, family, bits, index, split, cache, deadline):
    from trainable_mesh_round2_compare import tmm_comparison

    fit = out/f"fit_{bits}_{family}_{index:03d}.json"
    path = out/f"test_{bits}_{family}_{index:03d}.json"
    if path.exists() or not fit.exists():
        return
    deadline_check(deadline)
    contents = fit.read_bytes()
    trained = json.loads(contents)
    model_ok = "theta_rad" in trained
    report = {"fit_sha256": hashlib.sha256(contents).hexdigest(), "test_seed": TEST_SEED,
              "family": family, "bits": bits, "id": index, "qualifies": False, "evaluated": model_ok}
    if model_ok:
        clean, source, code, noise = split
        theta = np.asarray(trained["theta_rad"])
        label, cut = np.asarray(trained["label"]), trained["threshold_sqrt_W"]
        key = packed_theta(theta)
        model = module(family, theta)
        if key not in cache:
            cache[key] = simulation(model, clean), simulation(model, source)
            if len(cache) > 32:
                cache.pop(next(iter(cache)))
        nominal, result = cache[key]
        report["heldout"] = held = quality(result, code, noise, label, cut)
        report["qualifies"] = bool(held["accuracy"] >= .95 and held["unresolved"] == 0
                                   and trained["training"]["unresolved"] == 0
                                   and all(trained["clean_time_domain_converged"])
                                   and np.all(nominal.converged))
        report["tmm_clean"] = tmm_comparison(model, nominal, clean, cut)
        raw_files(path.with_suffix(".npz"), result, source, code, noise, nominal)
    json_write(path, report)
    print("test", bits, family, index, report.get("heldout", {}).get("correct"),
          report.get("heldout", {}).get("unresolved"), report["qualifies"], flush=True)


def run_pairs(out, bits, families, ids, deadline):
    train = samples(bits)
    for family in families:
        bank = pool(family, bits, train[0], out, deadline)
        cache = {}
        for i in ids:
            training(out, family, bits, i, bank, train, cache, deadline)
    # Every fit for this stage is frozen on disk before the test split is created.
    test = samples(bits, test=True)
    for family in families:
        cache = {}
        for i in ids:
            testing(out, family, bits, i, test, cache, deadline)


def detuning(out, deadline):
    # Shared radial scales, and shared independent normal directions across XOR
    # and parity. A common +/- shift or an RMS-normalized independent perturbation.
    linewidth = module("full", THETA_NOMINAL).linewidth_ghz
    seeds = [DETUNE_SEED+i for i in range(5)]
    draws = np.array([np.random.default_rng(seed).normal(size=13) for seed in seeds])
    draws /= np.sqrt(np.mean(draws**2, axis=1, keepdims=True))
    levels = linewidth*np.array([0., .125, .25, .375, .5])
    save = out/"detuning.json"
    results = json.loads(save.read_text(encoding="utf-8")) if save.exists() else {
        "independent_draw_seeds": seeds, "linewidth_GHz": linewidth,
        "rms_levels_GHz": levels.tolist(), "tasks": {},
    }
    for bits, index, family in ((2, XOR, "full"), (3, PARITY, "full"),
                                (2, XOR, "tree"), (3, PARITY, "tree")):
        path = out/f"fit_{bits}_{family}_{index:03d}.json"
        if not path.exists():
            continue
        fit = json.loads(path.read_text(encoding="utf-8"))
        if "theta_rad" not in fit:
            continue
        verified = json.loads((out/f"test_{bits}_{family}_{index:03d}.json").read_text(encoding="utf-8"))
        key = str(bits) if family == "full" else f"{bits}_{family}"
        task = results["tasks"].setdefault(key, {"family": family, "bits": bits,
                                                "baseline_qualifies": verified["qualifies"], "rows": {}})
        clean, source, code, noise = samples(bits, test=True)
        label, cut = np.asarray(fit["label"]), fit["threshold_sqrt_W"]
        cases = {"zero": np.zeros(13)}
        for i, rms in enumerate(levels[1:], 1):
            cases[f"common_pos_{i}"] = np.repeat(rms, 13)
            cases[f"common_neg_{i}"] = np.repeat(-rms, 13)
            for seed, direction in enumerate(draws):
                cases[f"independent_{i}_{seed}"] = rms*direction
        for name, shifts in cases.items():
            if name in task["rows"]:
                continue
            deadline_check(deadline)
            model = module(family, fit["theta_rad"], shifts)
            state = model.march(source, PROTOCOL)
            nominal = model.march(clean, PROTOCOL)
            task["rows"][name] = {"shift_GHz": shifts.tolist(), "rms_GHz": float(np.sqrt(np.mean(shifts**2))),
                                  **quality(state, code, noise, label, cut)}
            raw_files(out/f"detune_{key}_{name}.npz", state, source, code, noise, nominal)
            json_write(save, results)
            print("detune", key, name, task["rows"][name]["correct"], task["rows"][name]["unresolved"], flush=True)


def numerics(out, deadline):
    rows = {}
    cases = ((2, XOR), (2, 9), (3, PARITY), (3, 53), (3, 235))
    selected = list(product(cases, ("full", "tree")))
    selected.extend(product(((2, XOR), (3, PARITY)), ("spm_only", "xpm_only")))
    for (bits, index), family in selected:
        path = out/f"fit_{bits}_{family}_{index:03d}.json"
        baseline_path = out/f"test_{bits}_{family}_{index:03d}.npz"
        if not path.exists() or not baseline_path.exists():
            continue
        clean, source, code, noise = samples(bits, test=True)
        fit = json.loads(path.read_text(encoding="utf-8"))
        model = module(family, fit["theta_rad"])
        cut = fit["threshold_sqrt_W"]
        label = label_for(bits, index)
        with np.load(baseline_path) as baseline:
            base_out, base_resolved = baseline["field"], baseline["converged"]
        key = f"{bits}/{family}/{index}"
        rows[key] = {}
        for step in (4., 2.):
            deadline_check(deadline)
            protocol = replace(PROTOCOL, step_ps=step, maximum_hold_ps=48000.)
            result = model.march(source, protocol)
            nominal = model.march(clean, protocol)
            valid = base_resolved & result.converged
            diff = abs((result.output-base_out).real[valid])
            disagreements = ((result.output+noise).real >= cut) != ((base_out+noise).real >= cut)
            rows[key][str(step)] = {**quality(result, code, noise, label, cut),
                "protocol": asdict(protocol), "comparison_pairs": int(valid.sum()),
                "difference_p95_Re_sqrt_W": float(np.quantile(diff, .95)) if len(diff) else None,
                "difference_max_Re_sqrt_W": float(np.max(diff)) if len(diff) else None,
                "decision_disagreements": int(np.sum(disagreements & valid))}
            raw_files(out/f"numerics_{bits}_{family}_{index:03d}_{step:g}ps.npz",
                      result, source, code, noise, nominal)
            json_write(out/"coverage_numerics.json", rows)
            print("numerics", key, step, rows[key][str(step)]["correct"], rows[key][str(step)]["unresolved"], flush=True)


def delayed_logic(out, deadline):
    """Check nominal codewords with the physical AMZI envelope delays."""
    cases = ((2, "full", 9), (2, "tree", XOR), (3, "full", 53))
    report = {}
    protocol = replace(PROTOCOL, step_ps=.2, maximum_hold_ps=36000.)
    for bits, family, index in cases:
        fit = out/f"fit_{bits}_{family}_{index:03d}.json"
        test = out/f"test_{bits}_{family}_{index:03d}.json"
        if not fit.exists() or not test.exists():
            continue
        trained = json.loads(fit.read_text(encoding="utf-8"))
        model = module(family, trained["theta_rad"])
        cut = trained["threshold_sqrt_W"]
        case = {"protocol": asdict(protocol), "rows": []}
        for i, wave in enumerate(samples(bits)[0]):
            deadline_check(deadline)
            result = model.with_delays(wave, protocol, deadline=deadline)
            field = result.output[0].real
            instant = trained["clean_time_domain_readout_sqrt_W"][i]
            case["rows"].append({
                "code": format(i, f"0{bits}b"), "label": trained["label"][i],
                "instantaneous_readout_sqrt_W": instant, "correct": bool((field >= cut) == trained["label"][i]),
                "same_threshold_decision": bool((field >= cut) == (instant >= cut)),
                "delta_Re_sqrt_W": float(field-instant), **terminal_summary(result),
            })
            np.savetxt(out/f"delay_logic_{family}_{index:03d}_{i}.csv", result.trace, delimiter=",",
                       header="t_ps,power_fraction,Out2_re_sqrtW,Out2_im_sqrtW,sum_Pcirc_W,max_Pcirc_W")
            report[f"{bits}/{family}/{index}"] = case
            json_write(out/"coverage_with_delays.json", report)
            print("delayed logic", family, index, i, case["rows"][-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", required=True,
                        choices=("two", "parity", "three", "detuning", "ablation", "numerics", "delayed-logic"))
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    out, deadline = args.out, args.deadline_epoch
    out.mkdir(parents=True, exist_ok=True)
    manifest = function_manifest(out)
    json_write(out/"coverage_protocol.json", {
        "condition": asdict(PHYSICS), "protocol": asdict(PROTOCOL),
        "train_seed": TRAIN_SEED, "test_seed": TEST_SEED, "train_n": TRAIN_COUNT, "test_n": TEST_COUNT,
        "input_amplitude_jitter_sd": INPUT_JITTER, "readout_I_and_Q_noise_sd_sqrt_W": IQ_NOISE,
        "qualification": "accuracy >= .95 and all train, clean and test trajectories converged",
        "pool_candidates": POOL_COUNT, "pool_seed": POOL_SEED, "restarts": RESTARTS,
        "maximum_proxy_evals_per_restart": EVALS, "time_domain_finalists": FINALISTS,
        "additional_clean_time_domain_screen_limit": CLEAN_SHORTLIST,
        "fixed_random_phase_seed": FIXED_RANDOM_SEED, "cut_edges_one_based": (np.flatnonzero(ACYCLIC_MASK==0)+1).tolist(),
        "readout": "Re(E_Out2), gain 1, output 1 when >= training threshold",
    })
    try:
        if args.stage == "two":
            run_pairs(out, 2, BASE, range(16), deadline)
        elif args.stage == "parity":
            run_pairs(out, 3, BASE, [PARITY], deadline)
        elif args.stage == "three":
            ids = [row["id"] for row in manifest["3"] if row["id"] != PARITY]
            for start in range(0, len(ids), 8):
                run_pairs(out, 3, BASE, ids[start:start+8], deadline)
        elif args.stage == "detuning":
            detuning(out, deadline)
        elif args.stage == "ablation":
            run_pairs(out, 2, ("spm_only", "xpm_only"), range(16), deadline)
            run_pairs(out, 3, ("spm_only", "xpm_only"), [PARITY], deadline)
        elif args.stage == "numerics":
            numerics(out, deadline)
        elif args.stage == "delayed-logic":
            delayed_logic(out, deadline)
    except TimeoutError as error:
        print(str(error), flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
