"""Cascade experiments using fixed-topology steady-state S18/S19 simulations."""
import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.optimize import root

import honeycomb_paper_model as paper
from run_onn_and_network_sweeps import PATTERNS
from trainable_mesh_physics import (
    ALGAAS, EDGE_PINS, N, SOI, THETA_NOMINAL, Condition, ConvergenceError, Mesh,
    by_direction, ring_response,
)


PATTERN_NAMES = ("00", "01", "10", "11")
KAPPAS = (.05, .075, .10, .15, .20, .30)
DETUNINGS = (-10., -7., -5., -3.5, -2., -1., -.5, 0., .5, 2., 3.5)
LOSS_DB_CM = (.1, .4, 2., 10., 40., 100.)
ETA_STEPS = (1e-3, 5e-4, 2.5e-4)
ETA_POWER_FLOOR_W = 1e-10


def check_deadline(deadline):
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("Reached the requested calculation deadline")


def write_json(path, obj):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def s41_sources(condition):
    return PATTERNS * np.sqrt(condition.power_mw / 3160)


def eta(power):
    sums = np.sum(power, axis=-1)
    return np.divide(power[..., 0] - power[..., 1], sums,
                     out=np.full(sums.shape, np.nan), where=sums >= ETA_POWER_FLOOR_W)


def db_ratio(value, reference):
    return float(10 * np.log10(value / reference)) if value > 0 else None


def optics(condition, source, state):
    total_in = float(np.sum(abs(source)**2))
    dphi = state.phase[:, 0] - state.phase[:, 1]
    linewidth = condition.linewidth()["phase_FWHM_rad"]
    flags = abs(dphi) > .1 * linewidth
    out_p = abs(state.outgoing[paper.OUTPUTS])**2
    out_boundary = abs(state.outgoing[paper.ALL_BOUNDARY])**2
    result_eta = eta(state.power)
    return {
        "source_sqrt_W_re_im": [[float(a.real), float(a.imag)] for a in source],
        "Pin_mW": total_in * 1e3,
        "cold_linewidth": condition.linewidth(),
        "dPhi_mrad_M1_to_M13": (dphi * 1e3).tolist(),
        "Pcirculating_plus_minus_W_M1_to_M13": state.power.tolist(),
        "eta_M1_to_M13": [float(x) if np.isfinite(x) else None for x in result_eta],
        "rings_gt_10pct": (np.flatnonzero(flags) + 1).tolist(),
        "count_gt_10pct": int(np.sum(flags)),
        "max_dPhi_FWHM": float(np.max(abs(dphi)) / linewidth),
        "forward_out1_to_out4_mW": (1e3 * out_p[:4]).tolist(),
        "monitor_mW": float(out_p[4] * 1e3),
        "boundary_18_mW": (1e3 * out_boundary).tolist(),
        "forward_total_mW": float(np.sum(out_p[:4]) * 1e3),
        "forward_over_incident_dB": db_ratio(np.sum(out_p[:4]), total_in),
        "boundary_total_mW": float(np.sum(out_boundary) * 1e3),
        "unreturned_mW": float((total_in - np.sum(out_boundary)) * 1e3),
        "raw_Out2_sqrt_W_re_im": [float(state.outgoing[paper.OUTPUTS[1]].real),
                                    float(state.outgoing[paper.OUTPUTS[1]].imag)],
        "residual": float(state.residual),
        "method": state.method,
    }


def solve_with_ramp(mesh, source, deadline):
    check_deadline(deadline)
    try:
        return mesh.solve(source)
    except ConvergenceError:
        state = None
        for fraction in (.11, .25, .43, .62, .81, 1.):
            check_deadline(deadline)
            state = mesh.solve(source * np.sqrt(fraction), None if state is None else state.power)
        state.method = "power_up/" + state.method
        return state


def solve_multistart(mesh, source, pattern, deadline):
    """Rescue a nominal audit when the standard cold and power-up paths fail."""
    try:
        return solve_with_ramp(mesh, source, deadline)
    except ConvergenceError as cold_failure:
        last_failure = cold_failure
    rng = np.random.default_rng(76201 + PATTERN_NAMES.index(pattern))
    external = mesh.external(source)
    cold = mesh.evaluate(np.zeros((N, 2)), external).next_power
    guesses = [scale * cold for scale in (.15, .35, .65, 1., 1.8, 3.)]
    peak = max(np.max(cold), np.sum(abs(source) ** 2))
    guesses.extend(peak * rng.uniform(0, 1, (N, 2))**2 for _ in range(32))
    for i, guess in enumerate(guesses):
        check_deadline(deadline)
        try:
            state = mesh.solve(source, guess)
            state.method = f"rescue_guess_{i}/" + state.method
            return state
        except ConvergenceError as error:
            last_failure = error
    for offset in (1.8, -1.8, 4., -4.):
        try:
            state = detuning_path(mesh, source, offset, deadline)
            state.method = f"rescue_detuning_{offset:+g}/" + state.method
            return state
        except ConvergenceError as error:
            last_failure = error
    raise last_failure


def detuning_path(mesh, source, offset_ghz, deadline):
    state = None
    for offset in np.linspace(offset_ghz, 0., 13):
        check_deadline(deadline)
        condition = replace(mesh.condition, detuning_ghz=mesh.condition.detuning_ghz + offset)
        step_mesh = Mesh(condition, mesh.theta, mesh.mask)
        state = step_mesh.solve(source, None if state is None else state.power)
    return state


def local_power(condition, b_incoming, guess):
    """Re-solve only the receiving ring; all its incident fields are prescribed."""
    inc = by_direction(b_incoming)

    def residual(power):
        _, drives, _ = ring_response(condition, power.reshape(1, 2))
        arc = np.einsum("rdij,rdj->rdi", drives, inc)
        return np.mean(abs(arc)**2, axis=-1).ravel() - power

    sol = root(residual, guess, method="hybr", options={"xtol": 1e-11})
    final_error = np.max(abs(residual(sol.x))) / max(np.max(sol.x), ETA_POWER_FLOOR_W)
    if np.min(sol.x) < -1e-10 or final_error > 1e-8:
        raise ConvergenceError(f"local residual {final_error:.3e}")
    return sol.x, final_error


def edge_derivatives(mesh, source, mode, state, name, deadline):
    """Take both directions of each extant edge with no external-drive variation."""
    results = []
    baseline_eta = eta(state.power)
    for edge, ((a, b), (left, right)) in enumerate(zip(paper.EDGES, EDGE_PINS), 1):
        if not mesh.mask[edge - 1]:
            continue
        for node_a, node_b, a_ports, b_ports in ((a, b, left, right), (b, a, right, left)):
            ia, ib = node_a - 1, node_b - 1
            total = np.sum(state.power[ia])
            for nominal_h in ETA_STEPS:
                check_deadline(deadline)
                entry = {"condition": name, "mode": mode, "edge": edge, "from": node_a, "to": node_b,
                         "eta_A0": baseline_eta[ia], "eta_B0": baseline_eta[ib],
                         "P_A_total_W": total, "P_B_total_W": np.sum(state.power[ib]),
                         "requested_step_eta": nominal_h}
                results.append(entry)
                if not np.isfinite(baseline_eta[[ia, ib]]).all():
                    entry["status"] = "eta denominator below floor"
                    continue
                h = min(nominal_h, .4 * (1 - abs(baseline_eta[ia])))
                if h < 1e-8:
                    entry["status"] = "degenerate central step at directional boundary"
                    continue
                entry["actual_step_eta"] = h
                for method in ("direct_edge_B_relocked", "clamp_A_relock_other_12"):
                    changes, errors = [], []
                    try:
                        for sign in (-1, 1):
                            swapped = state.power[ia] + sign * .5 * h * total * np.array([1., -1.])
                            if method == "direct_edge_B_relocked":
                                new_blocks, *_ = ring_response(mesh.condition, swapped[None])
                                a0 = state.incoming[6*ia:6*(ia+1)]
                                delta_a_out = (new_blocks[0] - state.blocks[ia]) @ a0
                                transient_edge = mesh.feedback[np.ix_(b_ports, a_ports)]
                                b_in = state.incoming[6*ib:6*(ib+1)].copy()
                                b_in[b_ports - 6*ib] += transient_edge @ delta_a_out[a_ports - 6*ia]
                                bp, err = local_power(mesh.condition, b_in, state.power[ib])
                            else:
                                solved = mesh.solve(source, state.power, clamp=(ia, swapped))
                                bp, err = solved.power[ib], solved.residual
                            candidate_eta = float(eta(bp))
                            if not np.isfinite(candidate_eta):
                                raise ConvergenceError("perturbed eta denominator below floor")
                            changes.append(candidate_eta)
                            errors.append(err)
                        entry[method] = (changes[1] - changes[0]) / (2*h)
                        entry[method + "_max_residual"] = max(errors)
                    except ConvergenceError as error:
                        entry[method + "_failure"] = str(error)
                entry["status"] = "complete"
    return results


def start_audit(mesh, source, baseline, pattern, deadline):
    """Finite initial-state and power-continuation checks at the same target point."""
    rng = np.random.default_rng(54001 + int(pattern, 2))
    scale = np.max(baseline.power)
    inits = {"zero": None, "reversed": baseline.power[:, ::-1].copy(),
             "baseline_x0.5": .5*baseline.power, "baseline_x2": 2*baseline.power,
             "flat_half_max": np.full_like(baseline.power, .5*scale)}
    inits.update({f"random_{i}": rng.uniform(0, 1.5*scale, (N, 2)) for i in range(6)})
    runs = []

    def record(name, state, error=None):
        entry = {"method": name}
        if error is None:
            entry.update({"relative_distance": float(np.max(abs(state.power - baseline.power)) / scale),
                          "residual": float(state.residual),
                          "power_plus_minus_W": state.power.tolist(),
                          "count_gt_10pct": optics(mesh.condition, source, state)["count_gt_10pct"]})
        else:
            entry["error"] = str(error)
        runs.append(entry)

    for name, init in inits.items():
        check_deadline(deadline)
        try:
            record(name, mesh.solve(source, init))
        except ConvergenceError as error:
            record(name, None, error)
    # The downward sweep starts at the top of the allowed optical range.
    # These are numerical continuations, not time-domain or hysteresis simulations.
    max_fraction = min(1.20, 10.0 / mesh.condition.power_mw) if mesh.condition.platform == "AlGaAsOI" else 1.20
    paths = {"power_up": np.linspace(.05, 1., 11)}
    if max_fraction > 1 + 1e-9:
        paths["power_down"] = np.linspace(max_fraction, 1., 9)
    else:
        runs.append({"method": "power_down", "skipped": "at AlGaAsOI power cap"})
    for name, fractions in paths.items():
        state = None
        try:
            for fraction in fractions:
                check_deadline(deadline)
                state = mesh.solve(source * np.sqrt(fraction), None if state is None else state.power)
            record(name, state)
        except ConvergenceError as error:
            record(name, None, error)
    for direction, offset in (("detuning_down", 1.5), ("detuning_up", -1.5)):
        try:
            record(direction, detuning_path(mesh, source, offset, deadline))
        except ConvergenceError as error:
            record(direction, None, error)
    mapped, _ = mesh.derivatives(baseline)
    closure = np.eye(2*N) - mapped
    return {"mode": pattern, "runs": runs, "closure_J_condition_number": float(np.linalg.cond(closure))}


def run_condition(condition, deadline, theta=None, *, rescue=False):
    mesh = Mesh(condition) if theta is None else Mesh(condition, theta)
    scores, solutions = {}, {}
    for pattern, source in zip(PATTERN_NAMES, s41_sources(condition)):
        try:
            result = solve_multistart(mesh, source, pattern, deadline) if rescue else solve_with_ramp(mesh, source, deadline)
            solutions[pattern] = result
            scores[pattern] = optics(condition, source, result)
        except ConvergenceError as error:
            scores[pattern] = {"failure": str(error)}
    return scores, solutions


def grid():
    for baseline in (SOI, ALGAAS):
        for kappa in KAPPAS:
            for loss in LOSS_DB_CM:
                for detuning in DETUNINGS:
                    yield replace(baseline, kappa=kappa, loss_db_cm=loss,
                                  detuning_ghz=detuning, power_mw=10.0 if baseline == ALGAAS else 79.0)


def robustness_rank(modes):
    if any("failure" in m for m in modes.values()):
        return (-1, -1., -1.)
    return (min(m["count_gt_10pct"] for m in modes.values()),
            np.mean([m["count_gt_10pct"] for m in modes.values()]),
            min(m["forward_total_mW"] for m in modes.values()))


def rank_sweep(rows):
    by_platform = {}
    for row in rows:
        rank = robustness_rank(row["modes"])
        if rank[0] >= 0:
            by_platform.setdefault(row["condition"]["platform"], []).append((rank, row["condition"]))
    return {name: [data for _, data in sorted(group, key=lambda x: x[0], reverse=True)]
            for name, group in by_platform.items()}


def refinement(out, coarse, deadline):
    """Refine the strong-circulation regime, then vary one common phase vector."""
    out.mkdir(parents=True, exist_ok=True)
    prior = json.loads((coarse / "cascade_ranked.json").read_text(encoding="utf-8"))
    rows = {"SOI": [], "AlGaAsOI": []}
    with (out / "cascade_refine_grid.jsonl").open("w", encoding="utf-8") as log:
        for nominal in (SOI, ALGAAS):
            base = Condition(**prior[nominal.platform][0])
            index = 0
            for kappa in (.05, .055, .06, .065, .07, .075):
                for loss in (.1, .4, 1., 2.):
                    for detuning in np.round(np.arange(-2.0, .81, .1), 2):
                        check_deadline(deadline)
                        cond = replace(base, kappa=kappa, loss_db_cm=loss,
                                       detuning_ghz=float(detuning))
                        scores, _ = run_condition(cond, deadline)
                        entry = {"condition": asdict(cond), "modes": scores}
                        rows[nominal.platform].append(entry)
                        log.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")
                        log.flush()
                        index += 1
                        if index % 116 == 0:
                            print("refine grid", nominal.platform, index, flush=True)

    audits = {}
    edges = []

    def audited(name, cond, theta, *, rescue=False):
        modes, states = run_condition(cond, deadline, theta, rescue=rescue)
        mesh = Mesh(cond, theta)
        steps = []
        for pattern, source in zip(PATTERN_NAMES, s41_sources(cond)):
            if pattern in states:
                steps.append(start_audit(mesh, source, states[pattern], pattern, deadline))
                edges.extend(edge_derivatives(mesh, source, pattern, states[pattern], name, deadline))
        audits[name] = {"condition": asdict(cond), "theta_rad": theta.tolist(), "modes": modes,
                        "initialization_audit": steps}
        write_json(out / "cascade_refined_conditions.json", audits)
        write_csv(out / "refined_edge_derivatives.csv", edges)

    audited("AlGaAsOI_nominal_multistart", ALGAAS, THETA_NOMINAL, rescue=True)
    with (out / "cascade_refine_bias.jsonl").open("w", encoding="utf-8") as log:
        for platform, results in rows.items():
            for row in results:
                row["rank"] = robustness_rank(row["modes"])
            results.sort(key=lambda row: row["rank"], reverse=True)
            winner = Condition(**results[0]["condition"])
            print("refine nominal winner", winner, results[0]["rank"], flush=True)
            audited(platform + "_refined_nominal", winner, THETA_NOMINAL)
            audited(platform + "_coarse_reaudit", Condition(**prior[platform][0]), THETA_NOMINAL)
            # The same 15 phases are used for all four S4.1 codewords in each bias trial.
            # Use three distinct optical conditions from the nominal-bias screen.
            diverse = []
            for candidate in results:
                cond = Condition(**candidate["condition"])
                if any(cond.kappa == other.kappa and abs(cond.detuning_ghz-other.detuning_ghz) < .25
                       for other in diverse):
                    continue
                diverse.append(cond)
                if len(diverse) == 3:
                    break
            rng = np.random.default_rng(87642)
            trial_winners = [(results[0]["rank"], winner, THETA_NOMINAL)]
            for cond in diverse:
                for trial in range(128):
                    check_deadline(deadline)
                    spread = (.12, .30, .65, 1.1)[trial % 4]
                    theta = np.mod(THETA_NOMINAL + spread*rng.normal(size=len(paper.EDGES)), 2*np.pi)
                    modes, _ = run_condition(cond, deadline, theta)
                    rank = robustness_rank(modes)
                    entry = {"condition": asdict(cond), "seed": 87642, "trial": trial,
                             "theta_rad": theta.tolist(), "rank": rank, "modes": modes}
                    log.write(json.dumps(entry, separators=(",", ":"), allow_nan=False) + "\n")
                    log.flush()
                    trial_winners.append((rank, cond, theta))
            rank, cond, theta = max(trial_winners, key=lambda item: item[0])
            print("refine shared-bias winner", cond, rank, flush=True)
            audited(platform + "_refined_shared_bias", cond, theta)
    print("cascade refinement complete", flush=True)


def execute(out, deadline):
    out.mkdir(parents=True, exist_ok=True)
    conditions = {"SOI_nominal": SOI, "AlGaAsOI_nominal": ALGAAS, "SOI_linear_nominal": SOI.as_linear()}
    print("baseline and directional perturbations", flush=True)
    baseline_data, edge_rows = {}, []

    def audit_condition(name, cond, with_start_audit):
        modes, states = run_condition(cond, deadline)
        check = []
        mesh = Mesh(cond)
        for pattern, source in zip(PATTERN_NAMES, s41_sources(cond)):
            if pattern not in states:
                continue
            state = states[pattern]
            edge_rows.extend(edge_derivatives(mesh, source, pattern, state, name, deadline))
            if with_start_audit:
                check.append(start_audit(mesh, source, state, pattern, deadline))
        baseline_data[name] = {"condition": asdict(cond), "modes": modes, "initialization_audit": check}
        write_json(out / "cascade_conditions.json", baseline_data)
        if edge_rows:
            write_csv(out / "edge_derivatives.csv", edge_rows)

    for name, cond in conditions.items():
        audit_condition(name, cond, False)

    print("grid: kappa, alpha0, detuning (both platforms)", flush=True)
    sweep = []
    with (out / "cascade_sweep.jsonl").open("w", encoding="utf-8") as log:
        for index, cond in enumerate(grid(), 1):
            check_deadline(deadline)
            scores, _ = run_condition(cond, deadline)
            row = {"condition": asdict(cond), "modes": scores}
            log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            log.flush()
            sweep.append(row)
            if index % 66 == 0:
                print("grid points complete:", index, datetime.now().astimezone().isoformat(), flush=True)

    ranked = rank_sweep(sweep)
    write_json(out / "cascade_ranked.json", ranked)
    for platform, candidates in ranked.items():
        if not candidates:
            continue
        top = Condition(**candidates[0])
        name = platform + "_sweep_best"
        print("auditing", name, top, flush=True)
        audit_condition(name, top, True)
    print("cascade complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=datetime.fromisoformat,
                        help="Absolute ISO 8601 timestamp including UTC offset")
    parser.add_argument("--refine-from", type=Path, help="Run the fine grid and shared-bias screen from a coarse output directory")
    args = parser.parse_args()
    deadline = args.deadline.timestamp() if args.deadline else None
    if args.refine_from:
        refinement(args.out, args.refine_from, deadline)
    else:
        execute(args.out, deadline)
