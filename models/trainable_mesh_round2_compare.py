"""Compare resolved nominal time-domain scores with transfer-matrix roots."""
from runtime import limit_native_threads

limit_native_threads()
import numpy as np

from run_trainable_mesh_logic import independent_state
from trainable_mesh_physics import ConvergenceError, Mesh, N
from trainable_mesh_tcmt import OUTPUT


TOL = 3e-5


def tmm_comparison(model, nominal, clean, threshold):
    factors = None if model.condition.linear else (model.spm, model.xpm)
    tmm = Mesh(model.condition, model.theta, model.mask, kerr_factors=factors)
    rows = []
    for i, source in enumerate(clean):
        if not nominal.converged[i]:
            rows.append({"code": i, "status": "tcmt_unresolved"})
            continue
        methods = {}
        for name, solver in (
            ("cold", lambda: independent_state(tmm, source, None)),
            ("near_tcmt", lambda: tmm.solve(source, abs(nominal.state[i].reshape(N, 2))**2)),
        ):
            try:
                state = solver()
                field, reference = state.outgoing[OUTPUT], nominal.output[i]
                dy = float(field.real-reference.real)
                methods[name] = {
                    "TMM_residual": state.residual,
                    "delta_Re_sqrt_W": dy, "complex_field_difference_sqrt_W": float(abs(field-reference)),
                    "absolute_readout_difference_gt_1_sigma": abs(dy) > TOL,
                    "decision_diff": bool((field.real >= threshold) != (reference.real >= threshold)),
                    "decision_diff_away_from_threshold_1_sigma": bool(
                        (field.real-threshold)*(reference.real-threshold) < 0
                        and min(abs(field.real-threshold), abs(reference.real-threshold)) > TOL),
                    "relative_circulating_power_difference": float(
                        np.max(abs(state.power - abs(nominal.state[i].reshape(N, 2))**2))
                        / max(np.max(state.power), np.max(abs(nominal.state[i])**2), 1e-12)),
                    "power_W": state.power.tolist(),
                }
            except ConvergenceError:
                methods[name] = None
        cold, near = methods["cold"], methods["near_tcmt"]
        tmm_branch_difference = None
        if cold is not None and near is not None:
            q, p = np.asarray(cold.pop("power_W")), np.asarray(near.pop("power_W"))
            tmm_branch_difference = float(np.max(abs(p-q))/max(np.max(p), np.max(q), 1e-12))
        for result in methods.values():
            if result is not None:
                result.pop("power_W", None)
        rows.append({"code": i, "status": "checked", **methods,
                     "TMM_cross_initialization_relative_power_difference": tmm_branch_difference})
    return rows
