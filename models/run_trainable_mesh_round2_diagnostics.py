"""Numerical validation and directional power diagnostics for round two."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import time

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.optimize import root

import honeycomb_paper_model as paper
from run_trainable_mesh_logic import independent_state
from trainable_mesh_physics import Condition, ConvergenceError, Mesh
from trainable_mesh_tcmt import N, OUTPUT, Protocol, TAU_LOWER_PS, TAU_UPPER_PS, TCMT


FIXTURES = Path(__file__).resolve().parents[1] / "data" / "inputs" / "trainable_mesh_round2_roots.json"
STATE_DIFF = .02
FIELD_DIFF = 3e-5


def json_write(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def check_time(deadline):
    if deadline is not None and time() >= deadline:
        raise TimeoutError("Reached the diagnostics deadline")


def pair(value):
    return np.stack((np.real(value), np.imag(value)), axis=-1).tolist()


def read_pair(value):
    value = np.asarray(value)
    return value[..., 0] + 1j*value[..., 1]


def terminal_summary(result):
    report = {
        "Out2_sqrt_W": pair(result.output[0]),
        "converged": bool(result.converged[0]),
        "hold_ps": float(result.hold_ps[0]),
        "state_drift_relative": float(result.state_drift_relative[0]),
        "Out2_drift_sqrt_W": float(result.output_drift[0]),
        "scaled_residual": float(result.scaled_residual[0]),
        "max_circulation_W": float(np.max(abs(result.state[0])**2)),
    }
    if result.all_port_drift is not None:
        report["max_all_port_drift_sqrt_W"] = result.all_port_drift
    return report


def compare_workpoint(model, source, terminal, fixture):
    mesh = Mesh(model.condition, model.theta)
    external = mesh.external(source)
    test_states = []
    for name, powers in fixture["tmm_power_W"].items():
        stationary = mesh.evaluate(np.asarray(powers), external)
        residual = np.max(abs(stationary.next_power-stationary.power)) / np.max(stationary.next_power)
        test_states.append((name, stationary, float(residual)))
    for name, initial in (("tmm_cold_ramp", None), ("tmm_seeded_by_tcmt", abs(terminal.state[0].reshape(N, 2))**2)):
        try:
            state = independent_state(mesh, source, None) if initial is None else mesh.solve(source, initial)
            test_states.append((name, state, state.residual))
        except ConvergenceError:
            pass
    tcmt_output = terminal.output[0]
    tcmt_power = abs(terminal.state[0].reshape(N, 2))**2
    records = {}
    for name, stationary, residual in test_states:
        field = stationary.outgoing[OUTPUT]
        difference = abs(field-tcmt_output)
        offset = stationary.power - tcmt_power
        shifted_a = model.a + np.diag(model.nonlinear_rate(stationary.power.ravel()))
        guess = np.linalg.solve(shifted_a, -(source @ model.drives))

        def rhs(z):
            state = z[:2*N] + 1j*z[2*N:]
            result = model.a @ state + model.nonlinear(state) + source @ model.drives
            return np.r_[result.real, result.imag]

        fit = root(rhs, np.r_[guess.real, guess.imag], options={"xtol": 1e-11})
        candidate = fit.x[:2*N] + 1j*fit.x[2*N:]
        fit_residual = np.max(abs(rhs(fit.x))) / (2*model.gamma*max(np.max(abs(candidate)), 1e-12))
        counterpart = model.field(candidate, source)[OUTPUT] if fit_residual < 1e-8 else None
        threshold = fixture.get("threshold_sqrt_W", 0.0)
        records[name] = {
            "TMM_residual": residual, "TMM_Out2_sqrt_W": pair(field),
            "direct_field_difference_sqrt_W": float(difference),
            "delta_signed_readout_sqrt_W": float(tcmt_output.real-field.real),
            "same_decision": bool((field.real >= threshold) == (tcmt_output.real >= threshold)),
            "power_relative_difference": float(np.max(abs(offset)) / max(np.max(tcmt_power), np.max(stationary.power))),
            "tcmt_cw_counterpart_Out2_sqrt_W": pair(counterpart) if counterpart is not None else None,
            "tcmt_cw_counterpart_residual": float(fit_residual),
            "counterpart_relative_state_difference": (
                float(np.max(abs(candidate-terminal.state[0])) / np.max(abs(terminal.state[0])))
                if counterpart is not None else None),
            "matched_equation_field_offset_sqrt_W": float(abs(counterpart-field)) if counterpart is not None else None,
            "tcmt_cw_counterpart_stability_ps_inverse": (
                float(np.max(np.linalg.eigvals(jacobian(rhs, fit.x)).real)) if counterpart is not None else None),
        }
    return records


def jacobian(function, state):
    h = 1e-6
    return np.column_stack([(function(state+step) - function(state-step))/(2*h)
                            for step in h*np.eye(len(state))])


def local_branch(model, source, seed, fraction, direction, step=.001, count=45):
    stationary = seed
    rows = []
    for target in fraction+direction*step*np.arange(count):
        if not 0 <= target <= 1.5:
            break
        field = source*np.sqrt(target)
        candidate = model.stationary(field, stationary)
        power = float(target*model.condition.power_mw)
        if candidate is None:
            rows.append({"power_mW": power, "status": "no_nearby_root"})
            break
        distance = np.max(abs(candidate-stationary))/max(np.max(abs(stationary)), .01)
        if distance > .20:
            rows.append({"power_mW": power, "status": "large_root_jump",
                         "relative_state_jump": float(distance)})
            break
        eigenvalues = np.linalg.eigvals(model.jacobian(candidate))
        leading = eigenvalues[np.argmax(eigenvalues.real)]
        rows.append({"power_mW": power, "status": "root",
                     "max_real_eig_ps_inverse": float(leading.real),
                     "imag_eig_magnitude_ps_inverse": float(abs(leading.imag)),
                     "Out2_sqrt_W": pair(model.field(candidate, field)[OUTPUT])})
        stationary = candidate
    return rows


def sweep(model, source, protocol, increments, fixture, *, local_stability=False, deadline=None):
    grid = np.linspace(0, 1.5, increments + 1)
    visited = np.r_[grid, grid[-2::-1]]
    rows, states, reference_points = [], [], []
    initial = None
    previous = 0.0
    for target in visited:
        check_time(deadline)
        terminal = model.march(source, protocol, start=previous, finish=target, initial=initial)
        states.append(terminal.state[0])
        rows.append({"fraction": float(target), "power_mW": float(target*model.condition.power_mw),
                     **terminal_summary(terminal)})
        if np.isclose(target, 1.0):
            reference_points.append(terminal)
        previous, initial = target, terminal.state
    up, down = rows[:len(grid)], rows[len(grid)-1:][::-1]
    state = np.asarray(states)
    au, ad = state[:len(grid)], state[len(grid)-1:][::-1]
    state_delta = np.max(abs(au-ad), axis=1) / np.maximum(np.max(np.maximum(abs(au), abs(ad)), axis=1), .01)
    y_delta = abs(read_pair([row["Out2_sqrt_W"] for row in up]) - read_pair([row["Out2_sqrt_W"] for row in down]))
    valid = np.array([l["converged"] and r["converged"] for l, r in zip(up, down)])
    distinct = (state_delta > STATE_DIFF) & valid
    bounds = np.flatnonzero(np.diff(np.r_[False, distinct, False])).reshape(-1, 2)
    intervals = []
    for start, stop in bounds:
        power = model.condition.power_mw
        lower = [up[start-1]["power_mW"], up[start]["power_mW"]] if start > 0 and valid[start-1] else None
        upper = [up[stop-1]["power_mW"], up[stop]["power_mW"]] if stop < len(grid) and valid[stop] else None
        row = {
            "distinct_grid_span_mW": [float(grid[start]*power), float(grid[stop-1]*power)],
            "lower_bound_bracket_mW": lower, "upper_bound_bracket_mW": upper,
            "width_range_mW": [upper[0]-lower[1], upper[1]-lower[0]] if lower and upper else None,
            "signed_workpoint_to_lower_mW": [power-lower[1], power-lower[0]] if lower else None,
            "signed_upper_to_workpoint_mW": [upper[0]-power, upper[1]-power] if upper else None,
        }
        if local_stability:
            row["algebraic_down_branch_toward_lower_power"] = local_branch(
                model, source, ad[start], grid[start], -1.)
            row["algebraic_up_branch_toward_higher_power"] = local_branch(
                model, source, au[stop-1], grid[stop-1], 1.)
        intervals.append(row)
    return {"protocol": asdict(protocol), "up": up, "down": down,
            "power_step_mW": float(1.5/increments*model.condition.power_mw),
            "paired_converged": int(valid.sum()), "paired_total": len(grid),
            "resolved_direction_pairs": int(distinct.sum()),
            "resolved_field_difference_pairs": int(np.sum((y_delta > FIELD_DIFF) & valid)),
            "relative_state_difference": state_delta.tolist(), "Out2_difference_sqrt_W": y_delta.tolist(),
            "intervals": intervals,
            "workpoint_root_comparisons": {
                direction: compare_workpoint(model, source, terminal, fixture)
                for direction, terminal in zip(("up", "down"), reference_points)
            }}


def cold_check(model, source):
    c = model.condition.as_linear()
    transfer_width = paper.F0 * 1e-9 / c.linewidth()["cold_loaded_Q_FWHM"]
    frequency = np.array([-1., -.5, 0., .5, 1.]) * transfer_width
    rows = []
    for detuning in frequency:
        condition = replace(c, detuning_ghz=float(detuning))
        tcmt = TCMT(condition, model.theta)
        tm_mesh = Mesh(condition, model.theta)
        cw_state = np.linalg.solve(tcmt.a, -(source @ tcmt.drives))
        tcmt_cw = tcmt.field(cw_state, source)
        tm = tm_mesh.solve(source)
        terminal = tcmt.march(source, Protocol(step_ps=4., maximum_hold_ps=22400.))
        tmm = tm.outgoing
        active = abs(tmm[paper.ALL_BOUNDARY]) > FIELD_DIFF
        phase = np.angle(tcmt_cw[paper.ALL_BOUNDARY][active] / tmm[paper.ALL_BOUNDARY][active])
        isolated = paper.ring_block_and_drives(condition.frequency, np.zeros(1), np.zeros(1),
                                              n2=0., beta_tpa=0., alpha0=c.alpha0, kappa=c.kappa, ng=c.ng)[0][0,3,0]
        isolated_tcmt = -(tcmt.kappa**2/tcmt.tau) / (tcmt.gamma+1j*2*np.pi*detuning*1e-3)
        rows.append({
            "detuning_GHz": float(detuning), "tcmt": terminal_summary(terminal),
            "tmm_Out2_sqrt_W": pair(tmm[OUTPUT]), "tcmt_cw_Out2_sqrt_W": pair(tcmt_cw[OUTPUT]),
            "max_boundary_complex_field_difference_sqrt_W": float(np.max(abs(tcmt_cw[paper.ALL_BOUNDARY]-tmm[paper.ALL_BOUNDARY]))),
            "max_significant_boundary_phase_difference_rad": float(np.max(abs(phase))),
            "tcmt_tmm_boundary_ports_compared": len(paper.ALL_BOUNDARY),
            "tcmt_tmm_boundary_Re_sign_disagreements_above_tolerance": int(np.sum(
                (tcmt_cw[paper.ALL_BOUNDARY].real*tmm[paper.ALL_BOUNDARY].real < 0)
                & (np.minimum(abs(tcmt_cw[paper.ALL_BOUNDARY].real), abs(tmm[paper.ALL_BOUNDARY].real)) > FIELD_DIFF))),
            "isolated_1_3_drop_tmm": pair(isolated), "isolated_1_3_drop_tcmt": pair(isolated_tcmt),
        })
    return {"tmm_cold_FWHM_GHz": transfer_width, "tcmt_cold_FWHM_GHz": model.linewidth_ghz,
            "rows": rows}


def stability_audit(out, fixture, model, source):
    """Distinguish finite-time sweep plateaus from linearly stable TCMT roots."""
    fine = json.loads((out/"soi_110_sweep_fine.json").read_text(encoding="utf-8"))
    branches = {}
    for name, powers in fixture["tmm_power_W"].items():
        effective = model.a + np.diag(model.nonlinear_rate(np.asarray(powers).ravel()))
        approximate = np.linalg.solve(effective, -(source @ model.drives))
        state = model.stationary(source, approximate)
        if state is None:
            continue
        records = local_branch(model, source, state, 1., -1., step=.001, count=280)
        matches = {"up": [], "down": []}
        for row in records:
            if row["status"] != "root":
                continue
            field = read_pair(row["Out2_sqrt_W"])
            for direction in matches:
                measured = fine[direction]
                point = int(round(row["power_mW"]/fine["power_step_mW"]))
                actual = measured[point]
                if actual["converged"] and abs(actual["power_mW"]-row["power_mW"]) < 1e-8:
                    if abs(read_pair(actual["Out2_sqrt_W"])-field) <= FIELD_DIFF:
                        matches[direction].append(row["power_mW"])
        transitions = []
        for a, b in zip(records[:-1], records[1:]):
            if a["status"] == b["status"] == "root" and (
                (a["max_real_eig_ps_inverse"] < 0) != (b["max_real_eig_ps_inverse"] < 0)
            ):
                transitions.append([a, b])
        branches[name] = {"matches_mW": matches, "stability_transitions": transitions, "roots": records}
        print(name, {key: len(values) for key, values in matches.items()},
              "crossings", [(row[0]["power_mW"], row[1]["power_mW"]) for row in transitions],
              "last", records[-1], flush=True)
    json_write(out/"soi_110_sweep_stability.json", {"step_mW": .001*model.condition.power_mw, "branches": branches})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=("workpoints", "sweeps", "delays", "extended", "stability", "all"), default="all")
    parser.add_argument("--deadline-epoch", type=float)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = list(json.loads(FIXTURES.read_text(encoding="utf-8")).items())
    if args.stage == "extended":
        tasks.reverse()
    for name, fixture in tasks:
        check_time(args.deadline_epoch)
        condition = Condition(**fixture["condition"])
        theta, source = fixture["theta_rad"], read_pair(fixture["source_sqrt_W_re_im"])
        model = TCMT(condition, theta)
        if args.stage == "stability":
            if name == "soi_110":
                stability_audit(args.out, fixture, model, source)
            continue
        print(name, asdict(condition), abs(model.eigenvalues).max(), flush=True)
        if args.stage in ("workpoints", "all"):
            rows = {"cold": cold_check(model, source), "steps": {}, "work_comparison": None,
                    "f0_hz": paper.F0, "tau_ps": model.tau, "readout_tolerance_sqrt_W": FIELD_DIFF}
            for step in (8., 4., 2.):
                protocol = Protocol(step_ps=step, maximum_hold_ps=24000.)
                terminal = model.march(source, protocol, record=True)
                rows["steps"][step] = {"protocol": asdict(protocol), **terminal_summary(terminal)}
                np.savetxt(args.out/f"{name}_work_{step:g}ps.csv", terminal.trace, delimiter=",",
                           header="t_ps,power_fraction,Out2_re_sqrtW,Out2_im_sqrtW,sum_Pcirc_W,max_Pcirc_W")
                print("work", name, step, terminal_summary(terminal), flush=True)
            rows["work_comparison"] = compare_workpoint(model, source, terminal, fixture)
            json_write(args.out/f"{name}_workpoints.json", rows)
        if args.stage in ("sweeps", "all"):
            for tag, increments, protocol in (
                ("base", 75, Protocol(ramp_ps=400., step_ps=8., minimum_hold_ps=800., maximum_hold_ps=9600.)),
                ("slow", 150, Protocol(ramp_ps=800., step_ps=4., minimum_hold_ps=2400., maximum_hold_ps=19200.)),
            ):
                rows = sweep(model, source, protocol, increments, fixture, deadline=args.deadline_epoch)
                json_write(args.out/f"{name}_sweep_{tag}.json", rows)
                print(tag, rows["paired_converged"], rows["paired_total"],
                      rows["resolved_direction_pairs"], rows["intervals"], flush=True)
        if args.stage in ("extended", "all"):
            protocol = Protocol(ramp_ps=1200., step_ps=4., minimum_hold_ps=3200., maximum_hold_ps=38400.)
            rows = sweep(model, source, protocol, 300, fixture, local_stability=True, deadline=args.deadline_epoch)
            json_write(args.out/f"{name}_sweep_fine.json", rows)
            print("fine", rows["paired_converged"], rows["paired_total"],
                  rows["resolved_direction_pairs"],
                  [{key: value for key, value in row.items() if not key.startswith("algebraic")}
                   for row in rows["intervals"]], flush=True)
        if args.stage in ("delays", "extended", "all"):
            rows = {"arm_delays_ps": [TAU_LOWER_PS, TAU_UPPER_PS], "runs": {}}
            for step in (.2, .1):
                hold = 36000. if args.stage == "extended" else 24000.
                protocol = Protocol(step_ps=step, maximum_hold_ps=hold)
                terminal = model.with_delays(source, protocol, deadline=args.deadline_epoch)
                rows["runs"][step] = {"protocol": asdict(protocol), **terminal_summary(terminal)}
                suffix = "_long" if args.stage == "extended" else ""
                np.savetxt(args.out/f"{name}_delay_{step:g}ps{suffix}.csv", terminal.trace, delimiter=",",
                           header="t_ps,power_fraction,Out2_re_sqrtW,Out2_im_sqrtW,sum_Pcirc_W,max_Pcirc_W")
                print("delay", name, step, terminal_summary(terminal), flush=True)
            json_write(args.out/f"{name}_delays{suffix}.json", rows)


if __name__ == "__main__":
    main()
