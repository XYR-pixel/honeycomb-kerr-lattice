"""Generate Figure 2 (fig2_unit.pdf / fig2_unit.png) for Optics Letters resubmission.

Single-column (86 mm) two-panel figure:
  (a) Directional phase splitting Delta_Phi vs AMZI phase theta at 50 mW,
      with and without cross-phase Kerr coupling (exact dispersive AMZI model).
  (b) Six-port normalized output powers vs theta: analytical model (lines) vs
      circuit simulation (symbols).

All text sizes >= 7 pt; colorblind-safe Okabe-Ito palette.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Data paths (read-only)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "build" / "figures"

STEP1_DIR = ROOT / "data" / "exports"
INPUTS = ROOT / "data" / "inputs"

# ---------------------------------------------------------------------------
# Typography & vector export (all fonts >= 7 pt at 86 mm print width)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
})

# Okabe-Ito colorblind-safe palette
OI_BLUE   = "#0072B2"
OI_SKY    = "#56B4E9"
OI_VERM   = "#D55E00"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_TEAL   = "#009E73"
OI_DARK   = "#1E293B"
OI_MUTED  = "#64748B"


def solve_unit_curve(thetas, cross_factor=2.0, pin_w=0.05, df_hz=-3.5e9):
    """Exact self-consistent dispersive AMZI-MRR single-unit solver
    (identical to build_and_verify_nonlinear_unit.py and run_r8_r2_r1_physics.py).
    """
    design = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    mode = json.loads(
        (INPUTS / "mode_parameters.json")
        .read_text(encoding="utf-8")
    )["records"][-1]

    c0 = 299792458.0
    f0 = float(design["f0_hz"])
    f_hz = f0 + df_hz
    lam = c0 / f_hz
    lr = 2.0 * np.pi * 6.0e-6
    ng = float(mode["n_group"])
    aeff = float(mode["tpa_area_m2"])
    n2 = 4.5e-18
    beta_tpa = 8.0e-12
    alpha0 = 46.0517
    kappa = 0.10
    t = float(np.sqrt(1.0 - kappa ** 2))

    n_eff_mzi = float(design["nominal_index"])
    n_g_mzi = float(design["assumed_group_index"])
    l4 = float(design["straight_arm_um"]) * 1e-6
    dl = float(design["delta_l_um"]) * 1e-6
    trim_l = float(design["trim_length_um"]) * 1e-6
    trim_n = float(design["trim_index"])

    beta_nom = 2.0 * np.pi / c0 * (f0 * n_eff_mzi + n_g_mzi * df_hz)
    beta_trim = 2.0 * np.pi / c0 * (f0 * trim_n + n_g_mzi * df_hz)
    phi_l = beta_nom * l4
    phi_u0 = beta_nom * (l4 - trim_l + dl) + beta_trim * trim_l

    phi_lin = 2.0 * np.pi * lr * ng * df_hz / c0
    kerr_pref = 2.0 * np.pi * lr * n2 / lam
    tpa_pref = 0.5 * lr * beta_tpa
    e_in = np.sqrt(pin_w)

    dphi_mrad = np.zeros_like(thetas, dtype=float)
    powers_norm = np.zeros((len(thetas), 6), dtype=float)

    for idx, th in enumerate(thetas):
        p_u = np.exp(-1j * (phi_u0 + th))
        p_l = np.exp(-1j * phi_l)
        a_w_p = 0.5 * (p_u - p_l) * e_in
        a_w_m = -0.5j * (p_u + p_l) * e_in

        ip, im = 0.0, 0.0
        for _ in range(1500):
            ieff_p = ip + cross_factor * im
            ieff_m = im + cross_factor * ip
            phi_p = phi_lin + kerr_pref * ieff_p
            phi_m = phi_lin + kerr_pref * ieff_m
            art_p = np.exp(-0.5 * lr * alpha0 - tpa_pref * ieff_p)
            art_m = np.exp(-0.5 * lr * alpha0 - tpa_pref * ieff_m)
            rho_p = art_p * (t ** 3)
            rho_m = art_m * (t ** 3)
            ar_p = (-1j * kappa / (1.0 - rho_p * np.exp(-1j * phi_p))) * a_w_p
            ar_m = (-1j * kappa / (1.0 - rho_m * np.exp(-1j * phi_m))) * a_w_m
            new_ip = abs(ar_p) ** 2 / aeff
            new_im = abs(ar_m) ** 2 / aeff
            if max(abs(new_ip - ip), abs(new_im - im)) / max(new_ip, new_im, 1.0) < 1e-13:
                ip, im = new_ip, new_im
                break
            ip = 0.7 * ip + 0.3 * new_ip
            im = 0.7 * im + 0.3 * new_im

        ieff_p = ip + cross_factor * im
        ieff_m = im + cross_factor * ip
        phi_p = phi_lin + kerr_pref * ieff_p
        phi_m = phi_lin + kerr_pref * ieff_m
        art_p = np.exp(-0.5 * lr * alpha0 - tpa_pref * ieff_p)
        art_m = np.exp(-0.5 * lr * alpha0 - tpa_pref * ieff_m)
        rho_p = art_p * (t ** 3)
        rho_m = art_m * (t ** 3)
        tww_p = (t - (rho_p / t) * np.exp(-1j * phi_p)) / (1.0 - rho_p * np.exp(-1j * phi_p))
        tww_m = (t - (rho_m / t) * np.exp(-1j * phi_m)) / (1.0 - rho_m * np.exp(-1j * phi_m))
        twd_p = -(kappa ** 2) * (art_p ** (1.0 / 3.0)) * np.exp(-1j * phi_p / 3.0) / (1.0 - rho_p * np.exp(-1j * phi_p))
        twu_p = -(kappa ** 2) * t * (art_p ** (2.0 / 3.0)) * np.exp(-2j * phi_p / 3.0) / (1.0 - rho_p * np.exp(-1j * phi_p))
        twu_m = -(kappa ** 2) * (art_m ** (1.0 / 3.0)) * np.exp(-1j * phi_m / 3.0) / (1.0 - rho_m * np.exp(-1j * phi_m))
        twd_m = -(kappa ** 2) * t * (art_m ** (2.0 / 3.0)) * np.exp(-2j * phi_m / 3.0) / (1.0 - rho_m * np.exp(-1j * phi_m))

        e_ref = -0.25j * (tww_p + tww_m) * (p_u ** 2 - p_l ** 2) * e_in
        e_outw = -0.25 * (tww_p * (p_u - p_l) ** 2 + tww_m * (p_u + p_l) ** 2) * e_in
        e_u_p = twu_p * a_w_p
        e_d_p = twd_p * a_w_p
        e_u_m = twu_m * a_w_m
        e_d_m = twd_m * a_w_m

        dphi_mrad[idx] = (phi_p - phi_m) * 1e3
        powers_norm[idx] = [abs(e) ** 2 / pin_w for e in (e_ref, e_outw, e_u_p, e_d_p, e_u_m, e_d_m)]

    # Exact balance angle where |p_u - p_l| = |p_u + p_l|
    beta_nom0 = 2.0 * np.pi / c0 * (f0 * n_eff_mzi)
    beta_trim0 = 2.0 * np.pi / c0 * (f0 * trim_n)
    dphi_f0 = (beta_nom0 * (l4 - trim_l + dl) + beta_trim0 * trim_l) - beta_nom0 * l4
    dphi_disp = (phi_u0 - phi_l) - dphi_f0
    theta_bal = 0.5 * np.pi - dphi_disp
    return dphi_mrad, powers_norm, theta_bal


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(STEP1_DIR / "nonlinear_unit_verification.npz")

    thetas_dense = np.linspace(0.0, 2.0 * np.pi, 361)
    th_pi = thetas_dense / np.pi
    dphi_cross, powers_dense, theta_bal = solve_unit_curve(thetas_dense, cross_factor=2.0)
    dphi_nocross, _, _ = solve_unit_curve(thetas_dense, cross_factor=0.0)

    # Sanity-check exact consistency with stored NPZ (at overlapping grid points)
    th_npz = d["thetas_dense"]
    dphi_npz = (d["th_phi_p"] - d["th_phi_m"]) * 1e3
    np.testing.assert_allclose(th_npz, thetas_dense[::2], rtol=0, atol=1e-12)
    check_diff = np.max(np.abs(dphi_cross[::2] - dphi_npz))
    idx_025 = np.argmin(np.abs(th_pi - 0.25))
    print(f"Check vs stored NPZ max |diff| = {check_diff:.3e} mrad")
    print(f"At theta=0.25*pi: with cross = {dphi_cross[idx_025]:+.2f} mrad, "
          f"no cross = {dphi_nocross[idx_025]:+.2f} mrad")
    print(f"Peak |DeltaPhi| = {np.max(np.abs(dphi_cross)):.2f} mrad")

    # Single-column Optics Letters width: 86 mm = 3.386 in
    fig_w = 86.0 / 25.4
    fig_h = 94.0 / 25.4
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(fig_w, fig_h), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.22], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # (a) Directional phase splitting vs theta at 50 mW
    # ------------------------------------------------------------------
    ax1.axhline(0.0, color="#94A3B8", lw=0.75, ls=":", zorder=1)
    for tb in (theta_bal / np.pi, (theta_bal + np.pi) / np.pi):
        ax1.axvline(tb, color="#94A3B8", lw=0.75, ls=":", zorder=1)

    ax1.plot(th_pi, dphi_cross, color=OI_VERM, lw=1.7, ls="-",
             label="With cross-phase", zorder=3)
    ax1.plot(th_pi, dphi_nocross, color=OI_BLUE, lw=1.45, ls="--",
             label="No cross-phase", zorder=3)

    # Subtle balance-point label
    ax1.text(theta_bal / np.pi + 0.04, 12.2, r"$\theta_{\mathrm{bal}}$",
             fontsize=7.2, color=OI_MUTED, va="top", ha="left")

    ax1.set_ylabel(r"$\Delta\Phi = \Phi_r^+ - \Phi_r^-$ (mrad)")
    ax1.set_xlim(0.0, 2.0)
    ax1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax1.set_ylim(-15.5, 21.0)
    ax1.set_yticks([-12, -6, 0, 6, 12])
    ax1.grid(axis="y", alpha=0.22, lw=0.5)
    ax1.set_title("(a) Directional phase splitting (50 mW)", loc="left", pad=4.0)
    ax1.legend(
        loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#E2E8F0",
        handlelength=1.5, columnspacing=0.9, borderpad=0.28, handletextpad=0.45,
    )

    # ------------------------------------------------------------------
    # (b) Six-port outputs vs theta: analytical model vs circuit simulation
    # ------------------------------------------------------------------
    th_ic = d["thetas_ic"] / np.pi
    ic_norm = d["ic_theta_norm"]
    step = 2  # clean 9-point sampling across [0, 2*pi] (every 0.25*pi)

    port_specs = [
        (0, r"$P_{\mathrm{ref}}$",  OI_VERM,   "-",  "o"),
        (1, r"$P_{\mathrm{outW}}$", OI_DARK,   "-",  "s"),
        (2, r"$P_{\mathrm{U}}^+$",  OI_BLUE,   "-",  "^"),
        (3, r"$P_{\mathrm{D}}^+$",  OI_SKY,    "--", "v"),
        (4, r"$P_{\mathrm{U}}^-$",  OI_ORANGE, "-",  "D"),
        (5, r"$P_{\mathrm{D}}^-$",  OI_PURPLE, "--", "p"),
    ]

    for k, lbl, col, ls, mk in port_specs:
        lw = 1.45 if k < 2 else 1.25
        ax2.plot(th_pi, powers_dense[:, k], color=col, lw=lw, ls=ls, label=lbl, zorder=3)
        ax2.plot(
            th_ic[::step], ic_norm[::step, k],
            marker=mk, linestyle="none", color=col,
            markersize=3.8, markerfacecolor="white", markeredgewidth=0.95,
            clip_on=False, zorder=5,
        )

    ax2.set_xlabel(r"AMZI thermo-optic phase $\theta / \pi$")
    ax2.set_ylabel(r"Normalized output $P_k / P_{\mathrm{in}}$")
    ax2.set_xlim(0.0, 2.0)
    ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_ylim(-0.015, 0.56)
    ax2.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax2.grid(alpha=0.22, lw=0.5)
    ax2.set_title("(b) Six-port outputs: model vs. circuit simulation", loc="left", pad=4.0)

    # Primary legend for 6 ports (compact 3x2 across top)
    leg_ports = ax2.legend(
        loc="upper center", ncol=3, frameon=True, framealpha=0.95,
        edgecolor="#E2E8F0", columnspacing=0.9, handlelength=1.45,
        handletextpad=0.4, borderpad=0.28, labelspacing=0.18,
    )
    ax2.add_artist(leg_ports)

    # Secondary compact key clarifying lines vs symbols ("circuit simulation")
    style_handles = [
        Line2D([0], [0], color=OI_DARK, lw=1.35, ls="-", label="Analytical model"),
        Line2D([0], [0], color=OI_DARK, lw=0, marker="o", ms=3.8,
               mfc="white", mew=0.95, label="Circuit simulation"),
    ]
    ax2.legend(
        handles=style_handles, loc="lower center", ncol=2,
        frameon=True, framealpha=0.95, edgecolor="#E2E8F0",
        columnspacing=0.9, handlelength=1.3, handletextpad=0.4,
        borderpad=0.24, bbox_to_anchor=(0.5, 0.555),
    )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.185, right=0.975, top=0.945, bottom=0.105)

    pdf_path = OUT_DIR / "fig2_unit.pdf"
    png_path = OUT_DIR / "fig2_unit.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_path, png_path)


if __name__ == "__main__":
    main()
