"""Zero-start TCMT verification of the frozen round-1 SOI example (79 mW, -3.5 GHz).

Stage "patterns": the clean S4.1 / parity patterns of XOR, XNOR and parity-3 for the
full, tree and linear meshes, marched from zero field with 8 and 4 ps steps.
Stage "heldout": the 512 frozen held-out samples (same sources, receiver noise,
theta and threshold as the static round-1 test) marched from zero field.

A sample is counted correct only if its time-domain terminal passes the convergence
checks of trainable_mesh_tcmt.Protocol and Re(E_Out2) + noise falls on the labelled
side of the frozen threshold. The static (transfer-matrix) scores are compared.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from runtime import limit_native_threads

limit_native_threads()
import numpy as np

from run_trainable_mesh_logic import ACYCLIC_MASK
from trainable_mesh_physics import Condition
from trainable_mesh_tcmt import Protocol, TCMT

RESULTS = Path(__file__).resolve().parents[2] / "trainable-mesh-results" / "fit-round-1"


def load(variant, task):
    meta = json.loads((RESULTS / "heldout_results.json").read_text(encoding="utf-8"))[f"{variant}/{task}"]
    test = np.load(RESULTS / f"test_{variant}_{task}.npz")
    condition = Condition(**meta["condition"])
    if variant == "linear":
        condition = condition.as_linear()
    patterns = np.array([[complex(*z) for z in row] for row in meta["reference_sources_sqrt_W_re_im"]])
    return meta, test, condition, patterns


def summarize(term, labels, threshold, noise, static_scores):
    score = term.output.real + noise.real
    predicted = (score >= threshold).astype(int)
    ok = term.converged & (predicted == labels)
    return {
        "n": int(len(labels)),
        "converged": int(term.converged.sum()),
        "correct_and_converged": int(ok.sum()),
        "max_abs_diff_vs_static_sqrtW": float(np.max(abs(score - static_scores))),
        "decision_flips_vs_static": int(np.sum(predicted != (static_scores >= threshold))),
        "max_state_drift": float(term.state_drift_relative.max()),
        "max_output_drift_sqrtW": float(term.output_drift.max()),
        "max_residual": float(term.scaled_residual.max()),
        "max_hold_ps": float(term.hold_ps.max()),
        "scores_sqrtW": score.tolist() if len(labels) <= 8 else None,
        "signed_margin_min_sqrtW": float(np.min((2*labels-1) * (score - threshold))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("patterns", "heldout", "sweep"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", default="full,tree,linear")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for variant in args.variants.split(","):
        mask = ACYCLIC_MASK if variant == "tree" else None
        for task in ("xor", "xnor", "parity3"):
            t0 = perf_counter()
            meta, test, condition, patterns = load(variant, task)
            model = TCMT(condition, np.asarray(meta["theta_rad"]), mask)
            threshold = float(meta["threshold_sqrt_W"])
            key = f"{variant}/{task}"
            if args.stage == "sweep":
                if variant != "full":
                    continue
                labels = np.asarray(meta["labels"])
                protocol = Protocol(ramp_ps=800., step_ps=4., minimum_hold_ps=2400., maximum_hold_ps=19200.)
                grid = np.linspace(0, 1.5, 151)
                visited = np.r_[grid, grid[-2::-1]]
                states, conv, outs = [], [], []
                initial, previous = None, 0.0
                for target in visited:
                    term = model.march(patterns, protocol, start=previous, finish=target, initial=initial)
                    states.append(term.state); conv.append(term.converged); outs.append(term.output)
                    previous, initial = target, term.state
                states, conv, outs = np.array(states), np.array(conv), np.array(outs)
                n = len(grid)
                up, down = states[:n], states[n-1:][::-1]
                cu, cd = conv[:n], conv[n-1:][::-1]
                scale = np.maximum(np.max(np.maximum(abs(up), abs(down)), axis=2), .01)
                delta = np.max(abs(up-down), axis=2) / scale
                both = cu & cd
                work = int(np.argmin(abs(grid-1.0)))
                eig = []
                for p in range(len(patterns)):
                    s = up[work, p]
                    x = np.r_[s.real, s.imag]
                    eig.append(float(np.max(np.linalg.eigvals(model.jacobian(s)).real)))
                rows[key] = {
                    "protocol": asdict(protocol), "power_grid_mW": (grid*condition.power_mw).tolist(),
                    "patterns_converged_both_directions": both.sum(0).tolist(), "grid_points": n,
                    "unsettled_power_mW": [sorted(set((grid[~both[:, p]]*condition.power_mw).round(3).tolist()))
                                           for p in range(len(patterns))],
                    "direction_separated_points_gt_2pct": ((delta > .02) & both).sum(0).tolist(),
                    "max_relative_state_difference_converged": float(np.max(np.where(both, delta, 0))),
                    "workpoint_max_real_eig_per_ps": eig,
                    "Out2_up_re_sqrtW": outs[:n].real.tolist(), "Out2_down_re_sqrtW": outs[n-1:][::-1].real.tolist(),
                    "threshold_sqrtW": threshold, "labels": labels.tolist(),
                }
            elif args.stage == "patterns":
                labels = np.asarray(meta["labels"])
                static = np.asarray(meta["design_scores_sqrt_W"])
                rows[key] = {"threshold_sqrtW": threshold, "static_scores_sqrtW": static.tolist(),
                             "linear_eigen_max_real_per_ps": float(model.eigenvalues.real.max())}
                for step in (8., 4.):
                    protocol = Protocol(step_ps=step, maximum_hold_ps=24000.)
                    term = model.march(patterns, protocol)
                    rows[key][f"{step:g}ps"] = {"protocol": asdict(protocol),
                                                **summarize(term, labels, threshold, np.zeros(len(labels)), static)}
            else:
                protocol = Protocol(step_ps=8., maximum_hold_ps=24000.)
                term = model.march(test["source"], protocol)
                rows[key] = {"threshold_sqrtW": threshold, "protocol": asdict(protocol),
                             "static_test_correct": int(meta["test_correct"]),
                             **summarize(term, test["labels"], threshold, test["iq_noise"], test["score"])}
                np.savez_compressed(args.out / f"soi_example_heldout_{variant}_{task}.npz",
                                    output=term.output, converged=term.converged,
                                    state_drift=term.state_drift_relative, output_drift=term.output_drift,
                                    residual=term.scaled_residual, hold_ps=term.hold_ps)
            rows[key]["seconds"] = perf_counter() - t0
            print(args.stage, key, {k: v for k, v in rows[key].items() if not isinstance(v, (list, dict))},
                  {k: {kk: vv for kk, vv in v.items() if kk in ("converged", "correct_and_converged", "decision_flips_vs_static", "max_abs_diff_vs_static_sqrtW")}
                   for k, v in rows[key].items() if isinstance(v, dict) and "converged" in v}, flush=True)
    (args.out / f"soi_example_{args.stage}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
