"""Fit and test fixed-projection logic by training only the 15 AMZI phases."""
import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import honeycomb_paper_model as paper
from run_onn_and_network_sweeps import ACYCLIC_MASK, INPUT_JITTER, IQ_NOISE, PATTERNS
from run_trainable_mesh_cascade import check_deadline, solve_with_ramp, start_audit, write_json
from trainable_mesh_physics import ALGAAS, N_PHASES, SOI, THETA_NOMINAL, Condition, ConvergenceError, Mesh


READOUT_PORT = paper.OUTPUTS[1]
PHI_0_RAD = 0.0
GAIN = 1.0
TRAIN_SEED = 131547
TEST_SEED = 224183
BIAS_SEED = 612107
FIXED_RANDOM_SEED = 6140030
TASKS = ("xor", "xnor", "parity3", "circle")
SELECTION_BARS = {"xor": .95, "xnor": .95, "parity3": .90}
PARITY_BITS = np.array([[int(b) for b in f"{i:03b}"] for i in range(8)])


def projection(field):
    return GAIN * (np.exp(1j * PHI_0_RAD) * field).real


def circle_codes(coords):
    waves = np.ones((len(coords), 4), dtype=complex)
    waves[:, 1:3] = np.exp(1j * np.pi / 2 * coords)
    waves[:, 3] = .4
    return waves


def circle_points(rng, count):
    label = np.repeat(np.arange(2), count // 2)
    r_min = np.array([.25, .72])[label]
    r_max = np.array([.43, .91])[label]
    radius = np.sqrt(rng.uniform(r_min**2, r_max**2))
    angle = rng.uniform(0, 2*np.pi, count)
    coords = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return coords, label


def normalize(waves, power_w):
    return waves * np.sqrt(power_w / np.sum(abs(waves)**2, axis=-1))[..., None]


def patterns(task, power_w):
    if task == "parity3":
        waves = np.column_stack((np.ones(len(PARITY_BITS)), 2 * PARITY_BITS - 1)).astype(complex)
        labels = PARITY_BITS.sum(axis=1) % 2
        names = [f"{i:03b}" for i in range(len(labels))]
    else:
        waves = PATTERNS
        labels = np.array([0, 1, 1, 0])
        if task == "xnor":
            labels = 1 - labels
        names = [f"{i:02b}" for i in range(len(labels))]
    return normalize(waves, power_w), labels, names


def make_split(task, power_w, *, test=False, seed_offset=0):
    task_index = TASKS.index(task)
    split_seed = (TEST_SEED if test else TRAIN_SEED) + seed_offset
    rng = np.random.default_rng(np.random.SeedSequence([split_seed, task_index]))
    size = (256 if test else 128) if task == "circle" else (512 if test else 256)
    if task == "circle":
        coords, labels = circle_points(rng, size)
        codes = circle_codes(coords)
        pattern_index = np.full(size, -1)
    else:
        waves, nominal_labels, _ = patterns(task, power_w)
        pattern_index = np.repeat(np.arange(len(waves)), size // len(waves))
        coords = np.empty((size, 0))
        labels = nominal_labels[pattern_index]
        codes = waves[pattern_index]
    idx = rng.permutation(size)
    codes, labels, coords, pattern_index = codes[idx], labels[idx], coords[idx], pattern_index[idx]
    noise = IQ_NOISE * (rng.normal(size=size) + 1j*rng.normal(size=size))
    jitter = INPUT_JITTER * rng.normal(size=codes.shape)
    return {"source": normalize(codes * (1 + jitter), power_w), "labels": labels,
            "iq_noise": noise, "amplitude_jitter": jitter, "coordinates": coords,
            "pattern_index": pattern_index}


def design_inputs(task, train, power_w):
    if task != "circle":
        return patterns(task, power_w)
    label = train["labels"]
    indices = np.r_[np.flatnonzero(label == 0)[:8], np.flatnonzero(label == 1)[:8]]
    waves = normalize(circle_codes(train["coordinates"][indices]), power_w)
    return waves, label[indices], [f"train_{i}" for i in indices]


def gap(scores, labels):
    return float(np.min(scores[labels == 1]) - np.max(scores[labels == 0]))


def fit_threshold(scores, labels):
    """One-sided empirical threshold. Tie-break at the widest empirical cut."""
    finite = np.isfinite(scores)
    if not np.any(finite):
        return np.nan, 0, 0.0
    scores, labels = scores[finite], labels[finite]
    index = np.argsort(scores)
    scores, labels = scores[index], labels[index]
    cuts = np.r_[0, np.flatnonzero(np.diff(scores) > 0) + 1, len(scores)]
    n_zero = np.r_[0, np.cumsum(labels == 0)]
    n_one = np.r_[0, np.cumsum(labels == 1)]
    correct = n_zero[cuts] + n_one[-1] - n_one[cuts]
    # Include the two constant classifiers and a fixed margin for each extreme.
    bounds = np.r_[scores[0] - 2 * IQ_NOISE, scores, scores[-1] + 2 * IQ_NOISE]
    widths = bounds[cuts + 1] - bounds[cuts]
    best = np.lexsort((widths, correct))[-1]
    index = cuts[best]
    return float(.5 * (bounds[index] + bounds[index + 1])), int(correct[best]), float(widths[best] / 2)


def clean_rank(scores, labels):
    _, correct, width = fit_threshold(scores, labels)
    return correct, width, gap(scores, labels)


def best_starts(theta_nominal, task, amount, seed_offset):
    rng = np.random.default_rng(np.random.SeedSequence([BIAS_SEED + seed_offset, TASKS.index(task)]))
    yield theta_nominal.copy()
    for index in range(amount - 1):
        spread = (.18, .55, 1.15, 2.0, None, None)[index % 6]
        theta = rng.uniform(0, 2*np.pi, N_PHASES) if spread is None else (
            theta_nominal + spread * rng.normal(size=N_PHASES)
        )
        yield np.mod(theta, 2*np.pi)


def independent_state(mesh, wave, deadline):
    """Try cold and power ramp, and then a fine fixed input-power continuation."""
    try:
        return solve_with_ramp(mesh, wave, deadline)
    except ConvergenceError:
        prior = None
        for fraction in np.linspace(.04, 1., 25):
            check_deadline(deadline)
            prior = mesh.solve(wave * np.sqrt(fraction), None if prior is None else prior.power)
        prior.method = "power_fine/" + prior.method
        return prior


def clean_sim(mesh, waves, deadline, initial=None):
    states = []
    for i, source in enumerate(waves):
        check_deadline(deadline)
        if initial is None:
            state = independent_state(mesh, source, deadline)
        else:
            try:
                state = mesh.solve(source, initial[i].power, fallback=False)
            except ConvergenceError:
                state = independent_state(mesh, source, deadline)
        states.append(state)
    readout = projection(np.array([z.outgoing[READOUT_PORT] for z in states]))
    return readout, states


def sample_sim(mesh, split, deadline, nominal=None):
    output = np.full(len(split["labels"]), complex(np.nan, np.nan))
    residuals = np.full(len(output), np.nan)
    methods = {}
    for i, (source, pattern) in enumerate(zip(split["source"], split["pattern_index"])):
        check_deadline(deadline)
        try:
            if nominal is None:
                state = independent_state(mesh, source, deadline)
            else:
                try:
                    state = mesh.solve(source, nominal[pattern].power, fallback=False)
                except ConvergenceError:
                    state = independent_state(mesh, source, deadline)
            output[i] = state.outgoing[READOUT_PORT]
            residuals[i] = state.residual
            methods[state.method] = methods.get(state.method, 0) + 1
        except ConvergenceError:
            methods["unresolved"] = methods.get("unresolved", 0) + 1
    return projection(output + split["iq_noise"]), output, residuals, methods


def objective_search(condition, mask, waves, labels, seed_theta, seed_scores, seed_states,
                     *, subset, budget, register, deadline):
    """Maximize an annealed smooth margin on all labels or the seed's correct subset."""
    valid = np.ones(len(labels), dtype=bool)
    if subset:
        seed_cut, _, _ = fit_threshold(seed_scores, labels)
        valid = (seed_scores >= seed_cut) == labels
        if len(np.unique(labels[valid])) < 2:
            valid[:] = True
    positive, negative = valid & (labels == 1), valid & (labels == 0)
    latest_theta, latest_scores, latest_states = seed_theta, seed_scores, seed_states
    evaluations = failures = 0
    scale = max(.01, np.ptp(seed_scores))
    best_theta, best_value = seed_theta, np.inf
    temperatures = (max(4*IQ_NOISE, .04*scale), max(IQ_NOISE*.5, .005*scale))

    def obj(theta, temperature):
        nonlocal latest_theta, latest_scores, latest_states, evaluations, failures, best_theta, best_value
        check_deadline(deadline)
        evaluations += 1
        mesh = Mesh(condition, theta, mask)
        try:
            if not np.array_equal(theta, latest_theta):
                new_scores, new_states = clean_sim(mesh, waves, deadline, latest_states)
                latest_theta, latest_scores, latest_states = theta.copy(), new_scores, new_states
            scores = latest_scores
            lo = -scores[positive] / temperature
            hi = scores[negative] / temperature
            log_lo, log_hi = logsumexp(lo), logsumexp(hi)
            value = temperature * (log_lo + log_hi) / scale
            deriv = np.zeros(N_PHASES)
            pos_weights = iter(-np.exp(lo - log_lo))
            neg_weights = iter(np.exp(hi - log_hi))
            for i in np.flatnonzero(valid):
                weight = next(pos_weights) if labels[i] else next(neg_weights)
                deriv += weight * mesh.readout_gradient(latest_states[i])
            register(theta, scores)
            if value < best_value:
                best_theta, best_value = theta.copy(), value
            return value, deriv / scale
        except (ConvergenceError, np.linalg.LinAlgError):
            failures += 1
            # Let the line search shrink from an unresolved proposal.
            return 100.0 + np.sum((theta - latest_theta)**2), 2 * (theta - latest_theta)

    for stage, temperature in enumerate(temperatures):
        stage_limit = budget // 2 if stage == 0 else budget - evaluations
        if stage_limit <= 0:
            break
        start_evals = evaluations

        def limited(theta):
            if evaluations - start_evals >= stage_limit:
                raise StopIteration
            return obj(theta, temperature)

        start = best_theta
        best_value = np.inf
        try:
            minimize(limited, start, method="L-BFGS-B", jac=True,
                     options={"maxfun": stage_limit, "maxiter": stage_limit, "maxls": 16,
                              "gtol": 5e-10, "ftol": 3e-12, "maxcor": 10})
        except StopIteration:
            pass
    return evaluations, failures


def retained_candidates(records, limit):
    """Keep high-ranked candidates with distinct bias vectors."""
    shortlist = []
    for row in sorted(records, key=lambda r: r[0], reverse=True):
        theta = row[1]
        if any(np.max(abs(np.angle(np.exp(1j * (theta - item[1]))))) < .065 for item in shortlist):
            continue
        shortlist.append(row)
        if len(shortlist) == limit:
            return shortlist
    return shortlist


def train_group(condition, task, variant, budget, deadline, checkpoint_path, seed_offset):
    mask = ACYCLIC_MASK if variant == "tree" else None
    if variant == "linear":
        condition = condition.as_linear()
    power_w = condition.power_mw * 1e-3
    train = make_split(task, power_w, seed_offset=seed_offset)
    waves, labels, names = design_inputs(task, train, power_w)
    records = []
    seeds = []
    proposal_evals = gradient_evals = root_failures = 0

    def register(theta, scores):
        records.append((clean_rank(scores, labels), np.mod(theta, 2*np.pi), scores.copy()))

    if variant == "fixed_random":
        thetas = [np.random.default_rng(FIXED_RANDOM_SEED).uniform(0, 2*np.pi, N_PHASES)]
    else:
        thetas = best_starts(THETA_NOMINAL, task, budget["proposals"], seed_offset)
    for theta in thetas:
        proposal_evals += 1
        mesh = Mesh(condition, theta, mask)
        try:
            scores, states = clean_sim(mesh, waves, deadline)
        except ConvergenceError:
            root_failures += 1
            continue
        register(theta, scores)
        seeds.append((clean_rank(scores, labels), theta, scores, states))
    if variant != "fixed_random" and seeds:
        primary = sorted(seeds, key=lambda r: (r[0][2], r[0][:2]), reverse=True)
        subset = sorted(seeds, key=lambda r: r[0], reverse=True)
        for i in range(budget["restarts"]):
            sub = bool(i % 2)
            ranked = subset if sub else primary
            _, theta, scores, states = ranked[(i // 2) % len(ranked)]
            count, failed = objective_search(
                condition, mask, waves, labels, theta, scores, states,
                subset=sub, budget=budget["steps"], register=register, deadline=deadline,
            )
            gradient_evals += count
            root_failures += failed
    trials = []
    finalists = 1 if variant == "fixed_random" else budget["finalists"]
    for _, theta, scores_optimized in retained_candidates(records, 2 * finalists):
        mesh = Mesh(condition, theta, mask)
        try:
            plain, nominal = clean_sim(mesh, waves, deadline)
        except ConvergenceError:
            root_failures += 1
            continue
        # The root must be reproducible by a standalone solve of the saved phase vector.
        if np.max(abs(plain - scores_optimized)) > IQ_NOISE / 20:
            root_failures += 1
            continue
        score, field, residuals, methods = sample_sim(
            mesh, train, deadline, None if task == "circle" else nominal,
        )
        threshold, correct, width = fit_threshold(score, train["labels"])
        if not np.isfinite(threshold):
            continue
        signed = (2*labels - 1) * (plain - threshold)
        trial = ((correct, gap(plain, labels), width), theta, threshold, plain, signed,
                 score, field, residuals, methods, nominal)
        trials.append(trial)
        if len(trials) >= finalists:
            break

    result = {
        "task": task, "variant": variant, "condition": asdict(condition), "seed_offset": seed_offset,
        "search_budget": budget, "phase_candidate_evals": proposal_evals,
        "gradient_evals": gradient_evals, "search_root_or_branch_failures": root_failures,
        "finalists_evaluated": len(trials), "pattern_names": names, "labels": labels.tolist(),
        "reference_sources_sqrt_W_re_im": np.stack((waves.real, waves.imag), axis=-1).tolist(),
        "readout": {"port": "Out2", "phi0_rad": PHI_0_RAD, "gain": GAIN, "direction": "score >= threshold"},
    }
    if not trials:
        result["status"] = "No finalist with an independently reproduced solution"
        write_json(checkpoint_path, result)
        return result
    rank, theta, threshold, plain, signed, score, field, residuals, methods, nominal = max(trials, key=lambda p: p[0])
    result.update({
        "status": "fit", "theta_rad": theta.tolist(), "threshold_sqrt_W": threshold,
        "design_scores_sqrt_W": plain.tolist(), "design_signed_margins_sqrt_W": signed.tolist(),
        "design_gap_sqrt_W": gap(plain, labels),
        "design_max_residual": float(max(z.residual for z in nominal)),
        "train_correct": rank[0], "train_n": len(score), "train_correct_fraction": rank[0] / len(score),
        "train_solver_methods": methods,
    })
    write_json(checkpoint_path, result)
    np.savez_compressed(checkpoint_path.with_suffix(".npz"), **train, score=score,
                        output=field, residual=residuals, design_source=waves,
                        design_power=np.stack([z.power for z in nominal]),
                        design_label=labels, theta=theta, threshold=threshold)
    return result


def grouped_configs(cascade_directory):
    ranked = json.loads((cascade_directory / "cascade_ranked.json").read_text(encoding="utf-8"))
    return {"soi_nominal": SOI, "soi_cascade_best": Condition(**ranked["SOI"][0]),
            "algaas_cascade_best": Condition(**ranked["AlGaAsOI"][0])}


def selection_key(conditions):
    ratios = [row.get("train_correct_fraction", 0) / SELECTION_BARS[row["task"]] for row in conditions]
    gaps = [row.get("design_gap_sqrt_W", -1.) for row in conditions]
    return sum(v >= 1. for v in ratios), min(ratios), min(gaps), sum(ratios)


def fitting(cascade_dir, out, budget, deadline, configs=None, include_circle=True, seed_offset=0):
    out.mkdir(parents=True, exist_ok=True)
    configs = grouped_configs(cascade_dir) if configs is None else configs
    fitted = {}
    for name, cond in configs.items():
        fitted[name] = {}
        for task in SELECTION_BARS:
            print("bias search", name, "full", task, flush=True)
            path = out / f"fit_{name}_full_{task}.json"
            fitted[name][task] = train_group(cond, task, "full", budget, deadline, path, seed_offset)
            print("fit", task, fitted[name][task].get("train_correct_fraction"),
                  fitted[name][task].get("design_gap_sqrt_W"), flush=True)
    selected = max(fitted, key=lambda key: selection_key(list(fitted[key].values())))
    print("training-only material selection", selected, flush=True)
    frozen = {"selected": selected, "condition": asdict(configs[selected]), "seed_offset": seed_offset,
              "selection_keys": {name: list(selection_key(list(results.values()))) for name, results in fitted.items()},
              "groups": {f"full/{task}": f"fit_{selected}_full_{task}.json" for task in SELECTION_BARS}}
    write_json(out / "selected_platform.json", frozen)
    for variant in ("linear", "fixed_random", "tree", "full"):
        for task in TASKS if include_circle else tuple(SELECTION_BARS):
            if variant == "full" and task != "circle":
                continue
            print("bias search", selected, variant, task, flush=True)
            path = f"fit_{selected}_{variant}_{task}.json"
            row = train_group(configs[selected], task, variant, budget, deadline, out / path, seed_offset)
            frozen["groups"][f"{variant}/{task}"] = path
            print("fit", task, row.get("train_correct_fraction"), row.get("design_gap_sqrt_W"), flush=True)
            write_json(out / "selected_platform.json", frozen)
    frozen["training_complete"] = True
    write_json(out / "selected_platform.json", frozen)


def heldout_group(fit, out, deadline):
    task, variant = fit["task"], fit["variant"]
    if fit["status"] != "fit":
        return {"task": task, "variant": variant, "status": fit["status"]}
    cond = Condition(**fit["condition"])
    theta, threshold = np.array(fit["theta_rad"]), fit["threshold_sqrt_W"]
    mesh = Mesh(cond, theta, ACYCLIC_MASK if variant == "tree" else None)
    split = make_split(task, cond.power_mw * 1e-3, test=True, seed_offset=fit.get("seed_offset", 0))
    audit = []
    nominal = None
    if task != "circle":
        waves, _, modes = patterns(task, cond.power_mw * 1e-3)
        scores, nominal = clean_sim(mesh, waves, deadline)
        if np.max(abs(scores - fit["design_scores_sqrt_W"])) > IQ_NOISE / 20:
            raise RuntimeError("Saved bias did not reproduce the frozen training decision scores")
        if variant == "full":
            audit = [start_audit(mesh, wave, state, mode, deadline)
                     for wave, state, mode in zip(waves, nominal, modes)]
    score, output, residuals, methods = sample_sim(mesh, split, deadline, nominal)
    labels = split["labels"]
    finite = np.isfinite(score)
    signed = (2 * labels - 1) * (score - threshold)
    correct = finite & (signed >= 0) & ((score >= threshold) == labels)
    count = len(score)
    result = {**fit, "test_correct": int(np.count_nonzero(correct)), "test_n": count,
              "test_correct_fraction": float(np.mean(correct)), "test_solver_methods": methods,
              "test_unresolved": int(np.count_nonzero(~finite)),
              "test_max_residual": float(np.max(residuals[finite])) if np.any(finite) else None,
              "test_margin_quantiles_sqrt_W": np.quantile(signed[finite], [0, .05, .5, .95, 1]).tolist() if np.any(finite) else None,
              "test_input_power_mW_range": (1e3*np.array([np.min(np.sum(abs(split["source"])**2, axis=1)),
                                                        np.max(np.sum(abs(split["source"])**2, axis=1))])).tolist(),
              "initialization_audit": audit}
    if task != "circle":
        result["test_per_pattern_correct_fraction"] = [
            float(np.mean(correct[split["pattern_index"] == i])) for i in range(len(waves))
        ]
    path = out / f"test_{variant}_{task}"
    np.savez_compressed(path.with_suffix(".npz"), **split, score=score, output=output,
                        residual=residuals, prediction=score >= threshold, correct=correct,
                        theta=theta, threshold=threshold)
    write_json(path.with_suffix(".json"), result)
    return result


def test(out, deadline):
    summary = {}
    frozen = json.loads((out / "selected_platform.json").read_text(encoding="utf-8"))
    if not frozen.get("training_complete"):
        raise RuntimeError("Complete the selected training budget before opening the test set")
    for group, path in frozen["groups"].items():
        print("frozen test", group, flush=True)
        fit = json.loads((out / path).read_text(encoding="utf-8"))
        summary[group] = heldout_group(fit, out, deadline)
        print(group, summary[group].get("test_correct_fraction"), flush=True)
        write_json(out / "heldout_results.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("fit", "test"))
    parser.add_argument("--cascade-dir", type=Path)
    parser.add_argument("--refined-soi", type=Path,
                        help="Test the SOI shared-bias winner's optical condition from cascade_refined_conditions.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    parser.add_argument("--proposals", type=int, default=96)
    parser.add_argument("--restarts", type=int, default=12)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--finalists", type=int, default=6)
    parser.add_argument("--skip-circle", action="store_true")
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="Nonnegative offset for the training, test, and phase-search seeds")
    args = parser.parse_args()
    deadline = args.deadline.timestamp() if args.deadline else None
    if args.stage == "fit":
        if (args.cascade_dir is None) == (args.refined_soi is None):
            parser.error("Specify exactly one of --cascade-dir and --refined-soi for fitting")
        if args.seed_offset < 0:
            parser.error("--seed-offset must be nonnegative")
        budget = {field: getattr(args, field) for field in ("proposals", "restarts", "steps", "finalists")}
        if min(budget.values()) < 1 or budget["steps"] < 2:
            parser.error("Search budgets must be positive and --steps at least two")
        configs = None
        if args.refined_soi is not None:
            refined = json.loads(args.refined_soi.read_text(encoding="utf-8"))
            configs = {"soi_refined_shared_bias": Condition(**refined["SOI_refined_shared_bias"]["condition"])}
        fitting(args.cascade_dir, args.out, budget, deadline, configs=configs,
                include_circle=not args.skip_circle, seed_offset=args.seed_offset)
    else:
        test(args.out, deadline)
