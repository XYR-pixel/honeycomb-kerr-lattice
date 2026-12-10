"""Single-node observables, design map and network cross-term ablations for the OE manuscript.

Outputs data/reference/oe_single_node_and_ablations.json. Everything here uses the static
(instantaneous Kerr + TPA) model of Supplement Eqs. (S5)-(S15) and (S19); no thermal or
carrier terms. Run: python models/check_single_node_and_ablations.py
"""
import json
from pathlib import Path

from runtime import limit_native_threads

limit_native_threads()
import numpy as np
from scipy.optimize import root

import honeycomb_paper_model as hm

OUT = hm.ROOT / "data" / "reference" / "oe_single_node_and_ablations.json"
R_HEATER = 200.0
P_PI_W = 0.025


def arm_dispersion(detuning_hz):
    return detuning_hz * 2*np.pi * hm.N_G_MZI * hm.DL_MZI / hm.C0


class Node:
    """Single six-port ring driven on bus W through one AMZI (lossless AMZI, g = 1)."""

    def __init__(self, kappa=hm.KAPPA, alpha0=hm.ALPHA0_SI, n2=hm.N2_SI, beta=hm.BETA_TPA_SI,
                 aeff=hm.AEFF, ng=hm.NG, spm=1.0, xpm=2.0, tpa_cross=2.0):
        self.t = np.sqrt(1 - kappa**2)
        self.kappa = kappa
        self.loss = alpha0 * hm.LR
        self.trt = ng * hm.LR / hm.C0
        self.kerr = 2*np.pi*hm.LR*n2*hm.F0/hm.C0/aeff
        self.tpa = hm.LR*beta/(2*aeff)
        self.spm, self.xpm, self.tpa_cross = spm, xpm, tpa_cross
        rho = np.exp(-self.loss/2) * self.t**3
        self.fwhm_phase = 4*np.arcsin((1-rho)/(2*np.sqrt(rho)))
        self.fwhm_ghz = self.fwhm_phase / (2*np.pi*self.trt) * 1e-9

    def drives(self, power, theta, detuning_hz):
        """Launched CCW (+) and CW (-) powers in bus W, Eq. (S6)."""
        c = np.cos(theta + arm_dispersion(detuning_hz))
        return power * np.array([1 - c, 1 + c]) / 2

    def phases(self, circ, detuning_hz):
        p_kerr = self.spm*circ + self.xpm*circ[::-1]
        p_tpa = circ + self.tpa_cross*circ[::-1]
        phase = 2*np.pi*self.trt*detuning_hz + self.kerr*p_kerr
        att = np.exp(-self.loss/2 - self.tpa*p_tpa)
        return phase, att

    def fixed_point(self, circ, drive, detuning_hz):
        phase, att = self.phases(circ, detuning_hz)
        return self.kappa**2 * drive / abs(1 - att*self.t**3*np.exp(-1j*phase))**2

    def solve(self, power, theta, detuning_hz, guess=None, steps=1):
        """Continuation in power from zero (lower branch, like a slow zero-start ramp)."""
        circ = np.zeros(2) if guess is None else np.asarray(guess, float)
        for frac in np.linspace(0, 1, steps + 1)[1:] if guess is None else [1.0]:
            drive = self.drives(power*frac, theta, detuning_hz)
            sol = root(lambda x: self.fixed_point(x, drive, detuning_hz) - x, circ, tol=1e-14)
            circ = sol.x
        return circ

    def observables(self, power, theta, detuning_hz, circ=None, steps=20):
        circ = self.solve(power, theta, detuning_hz, steps=steps) if circ is None else circ
        phase, att = self.phases(circ, detuning_hz)
        den = 1 - att*self.t**3*np.exp(-1j*phase)
        thru = (self.t - att*self.t**2*np.exp(-1j*phase)) / den
        # Eq. (S15) with p_l = 1, p_u = exp(-i dphi_arm), g = 1.
        pu = np.exp(-1j*(theta + arm_dispersion(detuning_hz)))
        pl = 1.0
        e_ref = -1j/4 * (thru[0] + thru[1]) * (pu**2 - pl**2)
        e_outw = -1/4 * (thru[0]*(pu - pl)**2 + thru[1]*(pu + pl)**2)
        return {
            "circ_W_ccw_cw": circ.tolist(),
            "dphi_mrad": float((phase[0]-phase[1])*1e3),
            "dphi_over_fwhm": float((phase[0]-phase[1])/self.fwhm_phase),
            "complex_through_difference_abs": float(abs(thru[0]-thru[1])),
            "through_power_transmission_difference": float(abs(thru[0])**2 - abs(thru[1])**2),
            "through_power_transmission_ccw_cw": [float(abs(thru[0])**2), float(abs(thru[1])**2)],
            "P_ref_over_Pin": float(abs(e_ref)**2), "P_outW_over_Pin": float(abs(e_outw)**2),
        }


def single_node_summary():
    node = Node()
    det = -3.5e9
    theta_bal = 0.5*np.pi - arm_dispersion(det)
    nominal = node.observables(0.050, 0.25*np.pi, det)
    linear = Node(n2=0, beta=0).observables(0.050, 0.25*np.pi, det)
    balanced = node.observables(0.050, theta_bal, det)
    no_cross_kerr = Node(xpm=0.0).observables(0.050, 0.25*np.pi, det)
    sweep_theta = np.linspace(0, 2*np.pi, 181)
    theta_rows = [node.observables(0.050, th, det) for th in sweep_theta]
    theta_rows_lin = [Node(n2=0, beta=0).observables(0.050, th, det) for th in sweep_theta]
    # Common-mode shift: a resonance shift d_c is equivalent to a laser detuning change at fixed
    # AMZI split; the AMZI dispersion is held at the nominal -3.5 GHz value.
    shifts = np.linspace(-3.0, 3.0, 121)
    cm = []
    for s in shifts:
        drive_theta = 0.25*np.pi + arm_dispersion(det) - arm_dispersion(det + s*1e9)
        cm.append(node.observables(0.050, drive_theta, det + s*1e9)["dphi_mrad"])
    return {
        "condition": {"platform": "SOI", "power_mW": 50, "theta_over_pi": 0.25, "detuning_GHz": -3.5,
                      "model": "instantaneous Kerr+TPA, lossless AMZI (g=1), no thermal/carrier terms"},
        "cold_FWHM_GHz": node.fwhm_ghz, "cold_FWHM_phase_mrad": node.fwhm_phase*1e3,
        "theta_bal_over_pi": theta_bal/np.pi,
        "nominal": nominal, "linear_same_power": linear, "balanced": balanced,
        "no_cross_kerr": no_cross_kerr,
        "theta_sweep": {"theta_over_pi": (sweep_theta/np.pi).tolist(),
                        "dphi_mrad": [r["dphi_mrad"] for r in theta_rows],
                        "P_outW_over_Pin": [r["P_outW_over_Pin"] for r in theta_rows],
                        "P_ref_over_Pin": [r["P_ref_over_Pin"] for r in theta_rows],
                        "P_outW_over_Pin_linear": [r["P_outW_over_Pin"] for r in theta_rows_lin],
                        "P_ref_over_Pin_linear": [r["P_ref_over_Pin"] for r in theta_rows_lin]},
        "common_mode_shift": {"shift_GHz": shifts.tolist(), "dphi_mrad": cm},
    }


def design_map():
    kappas = np.geomspace(0.03, 0.20, 26)
    losses_db = np.geomspace(0.05, 5.0, 26)
    rows = np.full((len(losses_db), len(kappas)), np.nan)
    bistable = np.zeros_like(rows, dtype=bool)
    q_loaded = np.zeros_like(rows)
    for i, db in enumerate(losses_db):
        for j, k in enumerate(kappas):
            node = Node(kappa=k, alpha0=db*100*np.log(10)/10)
            det = -0.376 * node.fwhm_ghz * 1e9   # same relative detuning as -3.5 GHz / 9.30 GHz
            up = node.solve(0.050, 0.25*np.pi, det, steps=60)
            obs = node.observables(0.050, 0.25*np.pi, det, circ=up)
            # Downward continuation from a strongly driven state to detect a second branch.
            circ = node.solve(0.075, 0.25*np.pi, det, steps=90)
            for frac in np.linspace(1.5, 1.0, 40)[1:]:
                drive = node.drives(0.050*frac, 0.25*np.pi, det)
                circ = root(lambda x: node.fixed_point(x, drive, det) - x, circ, tol=1e-14).x
            bistable[i, j] = np.max(abs(circ-up)) > 0.01*max(np.max(up), 1e-9)
            rows[i, j] = obs["dphi_over_fwhm"]
            q_loaded[i, j] = 2*np.pi*hm.F0*node.trt/node.fwhm_phase
    return {"kappa": kappas.tolist(), "loss_dB_cm": losses_db.tolist(),
            "dphi_over_fwhm": rows.tolist(), "bistable_or_jump": bistable.tolist(),
            "loaded_Q": q_loaded.tolist(), "power_mW": 50, "theta_over_pi": 0.25,
            "detuning": "-0.376 x cold FWHM (nominal ratio)",
            "nominal_point": {"kappa": 0.10, "loss_dB_cm": 2.0},
            "low_coupling_point": {"kappa": 0.05, "loss_dB_cm": 0.1}}


def network_ablations():
    original = hm.ring_block_and_drives
    f = hm.F0 - 3.5e9
    cases = {"baseline (cross Kerr 2, cross TPA 2)": ((1., 2.), 2.),
             "cross Kerr off (cross TPA 2)": ((1., 0.), 2.),
             "cross TPA off (cross Kerr 2)": ((1., 2.), 0.),
             "both off": ((1., 0.), 0.)}
    out = {}
    for name, (kerr, tpa_cross) in cases.items():
        def patched(*args, kerr=kerr, tpa_cross=tpa_cross, **kw):
            kw["cross_factor"] = tpa_cross
            kw["kerr_factors"] = kerr
            return original(*args, **kw)
        hm.ring_block_and_drives = patched
        y, dphi = [], []
        for b, c in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            r = hm.solve_honeycomb(f, np.sqrt(.025)*np.array([1, b, c, .4]))
            x = r["outputs_5"][:4]
            y.append(np.r_[x.real, x.imag])
            dphi.append(float(np.max(abs(r["phi_p"]-r["phi_m"]))*1e3))
        y = np.array(y)
        out[name] = {"C_XOR": float(np.linalg.norm(y[0]+y[3]-y[1]-y[2])/np.linalg.norm(np.ptp(y, axis=0))),
                     "max_dphi_mrad_by_pattern_00_01_10_11": dphi}
    hm.ring_block_and_drives = original
    return {"power_mW": 79, "detuning_GHz": -3.5, "biases": "nominal Table S3",
            "readout": "C_XOR on the 8 real I/Q components of Output1-4 (diagnostic, readout-independent)",
            "cases": out}


def heater_power():
    nominal = float(np.sum(np.asarray(hm.BIAS_V)**2) / R_HEATER)
    res = Path(__file__).resolve().parents[2] / "trainable-mesh-results" / "fit-round-1" / "heldout_results.json"
    trained = {}
    if res.exists():
        meta = json.loads(res.read_text(encoding="utf-8"))
        for key in ("full/xor", "full/xnor", "full/parity3", "tree/xor"):
            th = np.mod(np.asarray(meta[key]["theta_rad"]), 2*np.pi)
            trained[key] = float(np.sum(P_PI_W*th/np.pi))
    return {"R_ohm": R_HEATER, "P_pi_mW": 25, "nominal_total_W": nominal, "trained_total_W": trained,
            "note": "theta in [0, 2pi) mapped to V = V_pi sqrt(theta/pi); upper bound 15 x 2 P_pi = 0.75 W"}


def main():
    result = {"single_node": single_node_summary(), "network_ablations": network_ablations(),
              "heater_power": heater_power(), "design_map": design_map()}
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    s = result["single_node"]
    print("FWHM", s["cold_FWHM_GHz"], "theta_bal/pi", s["theta_bal_over_pi"])
    for k in ("nominal", "linear_same_power", "balanced", "no_cross_kerr"):
        print(k, {kk: v for kk, v in s[k].items() if kk != "circ_W_ccw_cw"})
    print(json.dumps(result["network_ablations"]["cases"], indent=1))
    print(result["heater_power"])
    cm = s["common_mode_shift"]
    for sh in (-1.3, -0.32, 0, 0.32, 1.3):
        i = int(np.argmin(abs(np.asarray(cm["shift_GHz"])-sh)))
        print("cm shift", cm["shift_GHz"][i], cm["dphi_mrad"][i])
    print("design map bistable count", int(np.sum(result["design_map"]["bistable_or_jump"])))


if __name__ == "__main__":
    main()
