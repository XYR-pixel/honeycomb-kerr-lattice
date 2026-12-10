"""Exact cascaded 13-ring, 15-MZI honeycomb model implementing Paper Eqs. (1)-(14).

Every 6-port MRR (M1-M13) implements the exact 120-deg symmetric 3-bus bidirectional
Kerr + TPA transfer matrix with independent counter-propagating intracavity
intensities (I_r^+, I_r^-) and cross-coupling I_r^± + 2*I_r^∓.
Every AMZI edge (MZI_01-MZI_15) implements Paper Eq. (3) (M_AMZI^T = M_AMZI).
"""
import json
from itertools import permutations
from pathlib import Path

from runtime import limit_native_threads

limit_native_threads()

import numpy as np
from scipy.optimize import root as _scipy_root

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = ROOT / "build" / "legacy"

DESIGN = json.loads((DATA / "inputs" / "design.json").read_text(encoding="utf-8"))
MODE = json.loads((DATA / "inputs" / "mode_parameters.json").read_text(encoding="utf-8"))["records"][-1]

# Physical constants & real silicon waveguide parameters (matching Step 1 & mode_parameters.json)
C0 = 299792458.0
F0 = float(DESIGN["f0_hz"])                  # 192.68965665654775 THz (1555.8306 nm)
LAM0 = C0 / F0
R1 = 6.0e-6                                  # Ring radius 6 um
LR = 2.0 * np.pi * R1                        # 37.69911 um
NEFF0 = float(MODE["n_eff"])                 # 2.346209
NG = float(MODE["n_group"])                  # 4.338472
AEFF = float(MODE["tpa_area_m2"])            # 7.597914e-14 m^2
N2_SI = 4.5e-18                              # Silicon Kerr coefficient (m^2/W)
BETA_TPA_SI = 8.0e-12                        # Silicon TPA coefficient (m/W)
ALPHA0_SI = 46.0517                          # 2 dB/cm linear propagation loss (1/m)
KAPPA = 0.10                                 # Symmetric 3-bus coupling (loaded Q ~ 2.07e4)
T_CPL = float(np.sqrt(1.0 - KAPPA ** 2))

# AMZI parameters from design.json & thermo_optic
N_EFF_MZI = float(DESIGN["nominal_index"])
N_G_MZI = float(DESIGN["assumed_group_index"])
L4_MZI = float(DESIGN["straight_arm_um"]) * 1e-6
DL_MZI = float(DESIGN["delta_l_um"]) * 1e-6
TRIM_L = float(DESIGN["trim_length_um"]) * 1e-6
TRIM_N = float(DESIGN["trim_index"])
V_PI = float(np.sqrt(5.0))                   # R=200 ohm, P_pi=25 mW -> V_pi = 2.2361 V

# Three-cell topology of Fig. 1(d) and Fig. S3(a)
PORTS = ("In1", "Out1", "In2", "Out2", "In3", "Out3")
NODES = {
    1: (850, 350), 2: (600, 500), 3: (600, 800), 4: (850, 950),
    5: (1100, 800), 6: (1100, 500), 7: (350, 950), 8: (350, 1250),
    9: (600, 1400), 10: (850, 1250), 11: (1350, 950),
    12: (1350, 1250), 13: (1100, 1400),
}
EDGES = [
    (2, 1), (2, 3), (3, 4), (4, 5), (5, 6), (1, 6), (7, 3), (7, 8),
    (8, 9), (9, 10), (4, 10), (5, 11), (11, 12), (13, 12), (10, 13),
]
INPUT_NODES = (2, 7, 8, 9)
OUTPUT_NODES = (6, 11, 12, 13, 1)
PORT_NORMALS = np.array([[0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]])
N_NODES = len(NODES)
NPORT = 6 * N_NODES

# Default thermo-optic biases (V) across the 15 AMZIs (diverse asymmetric operating points)
BIAS_V = np.array([
    1.55, 1.42, 1.65, 1.24, 1.55, 1.70, 1.58, 1.72,
    1.35, 1.58, 1.48, 1.62, 1.38, 1.66, 1.48,
])


def _build_pair_map():
    neighbors = {n: {} for n in NODES}
    for i, (a, b) in enumerate(EDGES, 1):
        neighbors[a][f"MZI_{i:02d}"] = np.asarray(NODES[b]) - NODES[a]
        neighbors[b][f"MZI_{i:02d}"] = np.asarray(NODES[a]) - NODES[b]
    for i, n in enumerate(INPUT_NODES, 1):
        neighbors[n][f"Input_{i}"] = [-1, 0]
    for i, n in enumerate(OUTPUT_NODES, 1):
        neighbors[n][f"Output_{i}" if i < 5 else "Monitor"] = [1, 0] if i < 5 else [0, -1]
    mapping = {}
    for node, loads in neighbors.items():
        dirs = np.array(list(loads.values()), dtype=float)
        scores = (dirs / np.linalg.norm(dirs, axis=1, keepdims=True)) @ PORT_NORMALS.T
        best = max(permutations(range(3), len(loads)), key=lambda q: sum(scores[i, j] for i, j in enumerate(q)))
        mapping[node] = dict(zip(loads, best))
    return mapping


PAIRS = _build_pair_map()


def pins(node, connection):
    start = 2 * PAIRS[node][connection]
    return np.arange(start, start + 2) + 6 * (node - 1)


INPUTS = np.array([pins(n, f"Input_{i}")[0] for i, n in enumerate(INPUT_NODES, 1)])
INPUT_COMP = np.array([pins(n, f"Input_{i}")[1] for i, n in enumerate(INPUT_NODES, 1)])
OUTPUTS = np.array([pins(n, f"Output_{i}" if i < 5 else "Monitor")[1] for i, n in enumerate(OUTPUT_NODES, 1)])
OUTPUT_COMP = np.array([pins(n, f"Output_{i}" if i < 5 else "Monitor")[0] for i, n in enumerate(OUTPUT_NODES, 1)])
ALL_BOUNDARY = np.concatenate([INPUTS, INPUT_COMP, OUTPUTS, OUTPUT_COMP])  # All 18 open external ports


def amzi_arm_matrices_eq3(f_hz, voltage=BIAS_V, g=1.0):
    """Exact split of Paper Eq. (1) AMZI matrices into upper-arm and lower-arm contributions.

    M_AMZI = M_u + M_l identically at every frequency, where M_u carries the upper-arm
    path (length L4 + dL, group delay tau_u) and M_l carries the lower-arm path
    (length L4, group delay tau_l).
    """
    df = f_hz - F0
    beta_nom = 2.0 * np.pi / C0 * (F0 * N_EFF_MZI + N_G_MZI * df)
    beta_trim = 2.0 * np.pi / C0 * (F0 * TRIM_N + N_G_MZI * df)
    phi_l = beta_nom * L4_MZI
    theta = np.pi * (np.asarray(voltage, dtype=float) / V_PI) ** 2
    phi_u = beta_nom * (L4_MZI - TRIM_L + DL_MZI) + beta_trim * TRIM_L + theta
    p_u = np.exp(-1j * phi_u)
    p_l = np.exp(-1j * phi_l)

    mats_u = np.empty((len(EDGES), 2, 2), dtype=complex)
    mats_u[:, 0, 0] = 0.5 * g * p_u
    mats_u[:, 0, 1] = -0.5j * g * p_u
    mats_u[:, 1, 0] = -0.5j * g * p_u
    mats_u[:, 1, 1] = -0.5 * g * p_u

    mats_l = np.empty((len(EDGES), 2, 2), dtype=complex)
    mats_l[:, 0, 0] = -0.5 * g * p_l
    mats_l[:, 0, 1] = -0.5j * g * p_l
    mats_l[:, 1, 0] = -0.5j * g * p_l
    mats_l[:, 1, 1] = 0.5 * g * p_l
    return mats_u, mats_l


def amzi_matrix_eq3(f_hz, voltage=BIAS_V, g=1.0):
    """Exact Paper Eq. (1) AMZI 2x2 matrices for all 15 edges (e^{-i*omega*t} convention)."""
    mats_u, mats_l = amzi_arm_matrices_eq3(f_hz, voltage, g)
    return mats_u + mats_l


def coupling_map_split(f_hz, voltage=BIAS_V, g=1.0, edge_mask=None):
    """Build split 78x78 feedback matrices (fb_upper, fb_lower) for the 15 AMZIs.

    fb_upper + fb_lower == coupling_map(f_hz, voltage, g, edge_mask) identically.
    Optional edge_mask (iterable of 15 bools/floats) enables controlled topology ablations.
    """
    fb_u = np.zeros((NPORT, NPORT), dtype=complex)
    fb_l = np.zeros((NPORT, NPORT), dtype=complex)
    mats_u, mats_l = amzi_arm_matrices_eq3(f_hz, voltage, g)
    mask = np.ones(len(EDGES), dtype=float) if edge_mask is None else np.asarray(edge_mask, dtype=float)
    for i, (a, b) in enumerate(EDGES, 1):
        w = mask[i - 1]
        if w == 0.0:
            continue
        left = pins(a, f"MZI_{i:02d}")
        right = pins(b, f"MZI_{i:02d}")
        mu = w * mats_u[i - 1]
        ml = w * mats_l[i - 1]
        fb_u[np.ix_(right, left)] = mu
        fb_u[np.ix_(left, right)] = mu.T
        fb_l[np.ix_(right, left)] = ml
        fb_l[np.ix_(left, right)] = ml.T
    return fb_u, fb_l


def coupling_map(f_hz, voltage=BIAS_V, g=1.0, edge_mask=None):
    """Build 78x78 feedback matrix connecting the 15 AMZIs to the 13 MRRs."""
    fb_u, fb_l = coupling_map_split(f_hz, voltage, g, edge_mask=edge_mask)
    return fb_u + fb_l


def ring_block_and_drives(
    f_hz, i_plus, i_minus, n2=N2_SI, beta_tpa=BETA_TPA_SI, alpha0=ALPHA0_SI,
    kappa=KAPPA, cross_factor=2.0, *, ng=NG, kerr_factors=None,
):
    """Compute exact 6x6 S-matrices and CCW/CW intracavity drive operators for all 13 rings.

    Ports per ring: [In1, Out1, In2, Out2, In3, Out3] = [0, 1, 2, 3, 4, 5].
      - CCW (+) enters even ports (0, 2, 4) -> exits odd ports (1, 3, 5) cyclically 0->1->2->0.
      - CW  (-) enters odd ports  (1, 3, 5) -> exits even ports (0, 2, 4) cyclically 0->2->1->0.
    """
    t = float(np.sqrt(1.0 - kappa ** 2))
    lam = C0 / f_hz
    phi_lin = 2.0 * np.pi * LR * ng * (f_hz - F0) / C0
    kerr_pref = 2.0 * np.pi * LR * n2 / lam
    tpa_pref = 0.5 * LR * beta_tpa

    i_p = np.asarray(i_plus, dtype=float)
    i_m = np.asarray(i_minus, dtype=float)
    ieff_p = i_p + cross_factor * i_m
    ieff_m = i_m + cross_factor * i_p

    if kerr_factors is None:
        kerr_p, kerr_m = ieff_p, ieff_m
    else:
        spm, xpm = kerr_factors
        kerr_p = spm*i_p + xpm*i_m
        kerr_m = spm*i_m + xpm*i_p
    phi_p = phi_lin + kerr_pref * kerr_p
    phi_m = phi_lin + kerr_pref * kerr_m
    art_p = np.exp(-0.5 * LR * alpha0 - tpa_pref * ieff_p)
    art_m = np.exp(-0.5 * LR * alpha0 - tpa_pref * ieff_m)
    rho_p = art_p * (t ** 3)
    rho_m = art_m * (t ** 3)

    ep = np.exp(-1j * phi_p)
    em = np.exp(-1j * phi_m)
    ep1 = np.exp(-1j * phi_p / 3.0)
    em1 = np.exp(-1j * phi_m / 3.0)
    den_p = 1.0 - rho_p * ep
    den_m = 1.0 - rho_m * em

    # CCW (+) through, 1/3 drop, 2/3 drop (Eqs. 7-9)
    t0_p = (t - (rho_p / t) * ep) / den_p
    t1_p = -(kappa ** 2) * (art_p ** (1.0 / 3.0)) * ep1 / den_p
    t2_p = -(kappa ** 2) * t * (art_p ** (2.0 / 3.0)) * (ep1 ** 2) / den_p

    # CW (-) through, 1/3 drop, 2/3 drop
    t0_m = (t - (rho_m / t) * em) / den_m
    t1_m = -(kappa ** 2) * (art_m ** (1.0 / 3.0)) * em1 / den_m
    t2_m = -(kappa ** 2) * t * (art_m ** (2.0 / 3.0)) * (em1 ** 2) / den_m

    n_rings = len(i_p)
    S_blocks = np.zeros((n_rings, 6, 6), dtype=complex)
    # CCW block: rows [1, 3, 5] <- cols [0, 2, 4]
    # Cyclic 0 -> 1 -> 2 -> 0:
    # col 0 (bus0) -> row 1 (thru), row 3 (1/3), row 5 (2/3)
    # col 2 (bus1) -> row 3 (thru), row 5 (1/3), row 1 (2/3)
    # col 4 (bus2) -> row 5 (thru), row 1 (1/3), row 3 (2/3)
    S_blocks[:, 1, 0] = S_blocks[:, 3, 2] = S_blocks[:, 5, 4] = t0_p
    S_blocks[:, 3, 0] = S_blocks[:, 5, 2] = S_blocks[:, 1, 4] = t1_p
    S_blocks[:, 5, 0] = S_blocks[:, 1, 2] = S_blocks[:, 3, 4] = t2_p

    # CW block: rows [0, 2, 4] <- cols [1, 3, 5] (reverse cyclic 0 -> 2 -> 1 -> 0)
    # col 1 (bus0) -> row 0 (thru), row 4 (1/3), row 2 (2/3)
    # col 3 (bus1) -> row 2 (thru), row 0 (1/3), row 4 (2/3)
    # col 5 (bus2) -> row 4 (thru), row 2 (1/3), row 0 (2/3)
    S_blocks[:, 0, 1] = S_blocks[:, 2, 3] = S_blocks[:, 4, 5] = t0_m
    S_blocks[:, 4, 1] = S_blocks[:, 0, 3] = S_blocks[:, 2, 5] = t1_m
    S_blocks[:, 2, 1] = S_blocks[:, 4, 3] = S_blocks[:, 0, 5] = t2_m

    # Ring-averaged intracavity field drive matrices (3 segments per direction)
    # Segment k immediately after bus k for CCW (+):
    c0_p = (-1j * kappa) / den_p
    c1_p = c0_p * (art_p ** (1.0 / 3.0)) * ep1
    c2_p = c0_p * t * (art_p ** (2.0 / 3.0)) * (ep1 ** 2)
    D_p = np.zeros((n_rings, 3, 3), dtype=complex)  # maps [e0, e2, e4] -> [a_seg0+, a_seg1+, a_seg2+]
    D_p[:, 0, 0] = D_p[:, 1, 1] = D_p[:, 2, 2] = c0_p
    D_p[:, 1, 0] = D_p[:, 2, 1] = D_p[:, 0, 2] = c1_p
    D_p[:, 2, 0] = D_p[:, 0, 1] = D_p[:, 1, 2] = c2_p

    c0_m = (-1j * kappa) / den_m
    c1_m = c0_m * (art_m ** (1.0 / 3.0)) * em1
    c2_m = c0_m * t * (art_m ** (2.0 / 3.0)) * (em1 ** 2)
    D_m = np.zeros((n_rings, 3, 3), dtype=complex)  # maps [e1, e3, e5] -> [a_seg0-, a_seg1-, a_seg2-]
    D_m[:, 0, 0] = D_m[:, 1, 1] = D_m[:, 2, 2] = c0_m
    D_m[:, 2, 0] = D_m[:, 0, 1] = D_m[:, 1, 2] = c1_m
    D_m[:, 1, 0] = D_m[:, 2, 1] = D_m[:, 0, 2] = c2_m

    return S_blocks, D_p, D_m, phi_p, phi_m, art_p, art_m, t0_p, t0_m


def solve_honeycomb(
    f_hz,
    source_4,
    voltage=BIAS_V,
    n2=N2_SI,
    beta_tpa=BETA_TPA_SI,
    alpha0=ALPHA0_SI,
    kappa=KAPPA,
    g=1.0,
    max_iter=3000,
    tol=1e-11,
    damp=0.25,
    cross_factor=2.0,
    edge_mask=None,
    init_ip=None,
    init_im=None,
):
    """Self-consistent CW nonlinear solver for the full 13-ring, 15-MZI honeycomb network."""
    fb = coupling_map(f_hz, voltage, g, edge_mask=edge_mask)
    rhs = np.zeros(NPORT, dtype=complex)
    rhs[INPUTS] = np.asarray(source_4, dtype=complex)

    i_p = np.zeros(N_NODES, dtype=float) if init_ip is None else np.asarray(init_ip, dtype=float).copy()
    i_m = np.zeros(N_NODES, dtype=float) if init_im is None else np.asarray(init_im, dtype=float).copy()
    eye = np.eye(NPORT, dtype=complex)

    def _fixed_point_eval(ip_vec, im_vec):
        S_b, D_p, D_m, phi_p, phi_m, art_p, art_m, t0_p, t0_m = ring_block_and_drives(
            f_hz, ip_vec, im_vec, n2=n2, beta_tpa=beta_tpa, alpha0=alpha0, kappa=kappa, cross_factor=cross_factor
        )
        S_all = np.zeros((NPORT, NPORT), dtype=complex)
        for k in range(N_NODES):
            sl = slice(6 * k, 6 * k + 6)
            S_all[sl, sl] = S_b[k]
        inc = np.linalg.solve(eye - fb @ S_all, rhs)
        inc_3 = inc.reshape(N_NODES, 6)
        a_p = np.einsum("nij,nj->ni", D_p, inc_3[:, [0, 2, 4]])
        a_m = np.einsum("nij,nj->ni", D_m, inc_3[:, [1, 3, 5]])
        return np.mean(abs(a_p) ** 2, axis=1) / AEFF, np.mean(abs(a_m) ** 2, axis=1) / AEFF

    cur_damp = float(damp)
    prev_err = np.inf
    stall_count = 0
    err = 1.0
    iters = 0
    picard_cap = min(max_iter, 1000)
    for it in range(1, picard_cap + 1):
        iters = it
        new_ip, new_im = _fixed_point_eval(i_p, i_m)

        if n2 == 0.0 and beta_tpa == 0.0:
            i_p, i_m = new_ip, new_im
            err = 0.0
            break
        scale = max(float(np.max(new_ip)), float(np.max(new_im)), 1.0)
        err = float(max(np.max(abs(new_ip - i_p)), np.max(abs(new_im - i_m)))) / scale
        if err < tol:
            i_p, i_m = new_ip, new_im
            break
        if err >= 0.995 * prev_err:
            stall_count += 1
            if stall_count >= 15 and cur_damp > 0.02:
                cur_damp = max(0.02, cur_damp * 0.5)
                stall_count = 0
        else:
            stall_count = 0
        prev_err = err
        i_p = (1.0 - cur_damp) * i_p + cur_damp * new_ip
        i_m = (1.0 - cur_damp) * i_m + cur_damp * new_im
    else:
        # Smooth Levenberg-Marquardt fallback on u = sqrt(I / s0) for stiff Kerr-only points
        s0 = max(float(np.max(i_p)), float(np.max(i_m)), 1.0)
        u0 = np.sqrt(np.maximum(np.r_[i_p, i_m], 0.0) / s0)

        def _res_fn(u):
            ip_v = (u[:N_NODES] ** 2) * s0
            im_v = (u[N_NODES:] ** 2) * s0
            nip, nim = _fixed_point_eval(ip_v, im_v)
            return np.r_[nip - ip_v, nim - im_v] / s0

        sol = _scipy_root(_res_fn, u0, method="lm", tol=tol)
        ip_sol = (sol.x[:N_NODES] ** 2) * s0
        im_sol = (sol.x[N_NODES:] ** 2) * s0
        nip, nim = _fixed_point_eval(ip_sol, im_sol)
        scale = max(float(np.max(nip)), float(np.max(nim)), 1.0)
        err = float(max(np.max(abs(nip - ip_sol)), np.max(abs(nim - im_sol)))) / scale
        if err >= 1e-8:
            raise RuntimeError(f"Honeycomb solver did not converge (err={err:.3e})")
        i_p, i_m = nip, nim
        iters += int(getattr(sol, "nfev", 0))

    # Final evaluation at converged intensities
    S_blocks, D_p, D_m, phi_p, phi_m, art_p, art_m, t0_p, t0_m = ring_block_and_drives(
        f_hz, i_p, i_m, n2=n2, beta_tpa=beta_tpa, alpha0=alpha0, kappa=kappa, cross_factor=cross_factor
    )
    S_all = np.zeros((NPORT, NPORT), dtype=complex)
    for k in range(N_NODES):
        sl = slice(6 * k, 6 * k + 6)
        S_all[sl, sl] = S_blocks[k]
    incident = np.linalg.solve(eye - fb @ S_all, rhs)
    outgoing = S_all @ incident

    return {
        "outputs_5": outgoing[OUTPUTS],          # [Out1, Out2, Out3, Out4, Monitor]
        "output_comp_5": outgoing[OUTPUT_COMP],  # Complementary CW drop ports at Output_1..4, Monitor
        "refs_4": outgoing[INPUTS],              # Direct reflection back out Input_1..4 (via circulators)
        "back_4": outgoing[INPUT_COMP],          # Backward through ports at Input_1..4
        "boundary_18": outgoing[ALL_BOUNDARY],   # All 18 external boundary ports
        "S_blocks": S_blocks,
        "i_plus": i_p,
        "i_minus": i_m,
        "p_circ_plus": i_p * AEFF,
        "p_circ_minus": i_m * AEFF,
        "phi_p": phi_p,
        "phi_m": phi_m,
        "art_p": art_p,
        "art_m": art_m,
        "t0_p": t0_p,
        "t0_m": t0_m,
        "iterations": iters,
        "residual": err,
    }


if __name__ == "__main__":
    # Quick diagnostic check: lossless 18-port energy conservation + real-Si Kerr+TPA XOR test!
    df_test = -3.5e9
    f_test = F0 + df_test
    src = np.sqrt(0.025) * np.array([1.0, -1.0, -1.0, 0.4], dtype=complex)
    p_in_tot = float(np.sum(abs(src) ** 2))

    # 1. Lossless 18-port energy conservation check
    r_ll = solve_honeycomb(f_test, src, n2=N2_SI, beta_tpa=0.0, alpha0=0.0)
    ll_sum = float(np.sum(abs(r_ll["boundary_18"]) ** 2)) / p_in_tot
    print(f"[Lossless 18-port check] sum(P_18)/P_in = {ll_sum:.15f}, err = {abs(ll_sum - 1.0):.3e}")
    print(f"   max |Phi+ - Phi-| across 13 rings = {np.max(abs(r_ll['phi_p'] - r_ll['phi_m']))*1e3:.3f} mrad")

    # 2. Realistic Si Kerr+TPA check
    r_nl = solve_honeycomb(f_test, src)
    print(f"[Real Si Kerr+TPA, Pin={p_in_tot*1e3:.1f} mW, df={df_test/1e9:.1f} GHz] iters={r_nl['iterations']}")
    print("   Out1..4 + Monitor (mW):", np.round(abs(r_nl["outputs_5"]) ** 2 * 1e3, 4))
    print("   Ref1..4 (mW):          ", np.round(abs(r_nl["refs_4"]) ** 2 * 1e3, 4))
    print("   Total Out1..4 (mW):    ", round(float(np.sum(abs(r_nl["outputs_5"][:4]) ** 2) * 1e3), 4),
          f"({10*np.log10(np.sum(abs(r_nl['outputs_5'][:4])**2)/p_in_tot):.2f} dB)")
    print("   |Phi+ - Phi-| per ring (mrad):", np.round(abs(r_nl["phi_p"] - r_nl["phi_m"]) * 1e3, 3))

    # 3. Real Si Kerr+TPA XOR contrast check!
    patterns = np.array([[1, -1, -1, 0.4], [1, -1, 1, 0.4], [1, 1, -1, 0.4], [1, 1, 1, 0.4]], dtype=complex)
    for label, n2_v, b_v in [
        ("Linear", 0.0, 0.0),
        ("TPA only (real Si)", 0.0, BETA_TPA_SI),
        ("Kerr + TPA (real Si)", N2_SI, BETA_TPA_SI),
    ]:
        outs = np.array([solve_honeycomb(f_test, np.sqrt(0.025) * p, n2=n2_v, beta_tpa=b_v)["outputs_5"][:4] for p in patterns])
        feats = np.column_stack((outs.real, outs.imag))
        contrast = np.linalg.norm(feats[0] + feats[3] - feats[1] - feats[2])
        span = np.linalg.norm(np.ptp(feats, axis=0))
        print(f"   XOR [{label:22s}] contrast/span = {contrast/span:.5f}, contrast = {contrast:.3e} sqrt(W)")
