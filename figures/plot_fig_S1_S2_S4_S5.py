"""Plot Supplement Figures S1, S2, S4 and S5 from exported numerical arrays."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "exports"
OUT_DIR = ROOT / "build" / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE = "#1f5a96"
C_RED = "#c0392b"
C_GREEN = "#1e8449"
C_ORANGE = "#d97706"
C_PURPLE = "#7d3c98"
C_DARK = "#1f2937"
C_GRAY = "#6b7280"
C_TEAL = "#0e7490"


def make_fig_s1():
    """Fig. S1: Single-unit 6-port linear ONA sweep + 50 mW nonlinear 6-port bar comparison."""
    lin = np.load(DATA / "linear_6port_bias_sweep.npz")
    summary = json.loads((DATA / "step1_verification_summary.json").read_text(encoding="utf-8"))

    thetas_pi = lin["thetas"] / np.pi
    ic_p = np.abs(lin["ic_fields"]) ** 2
    ana_p = np.abs(lin["ana_fields"]) ** 2
    max_diff = float(np.max(np.abs(ic_p - ana_p)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    labels = [r"$\mathrm{In}_2$", r"$\mathrm{Out}_2$", r"$\mathrm{In}_3$",
              r"$\mathrm{Out}_3$", r"$E_{\mathrm{outW}}$", r"$E_{\mathrm{ref}}$"]
    colors = [C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_DARK, C_RED]
    for idx in range(6):
        ax1.plot(thetas_pi, ana_p[:, idx], color=colors[idx], lw=1.6, label=labels[idx])
        ax1.scatter(thetas_pi, ic_p[:, idx], s=22, facecolors="white", edgecolors=colors[idx],
                    linewidths=1.2, zorder=5)
    ax1.plot(thetas_pi, np.sum(ana_p, axis=1), "--", color=C_GRAY, lw=1.3, label=r"$\sum P_k / P_{\mathrm{in}}$")
    ax1.set_xlim(0.0, 2.0)
    ax1.set_ylim(-0.02, 0.58)
    ax1.set_xlabel(r"Thermo-optic phase shift $\theta / \pi$")
    ax1.set_ylabel("Normalized output power")
    ax1.set_title("(a) 6-port linear ONA verification (17 bias points)")
    ax1.grid(True, alpha=0.25, lw=0.6)
    ax1.legend(ncol=2, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#d1d5db")
    ax1.text(
        0.03, 0.94,
        f"Lines: analytic $M_{{\\mathrm{{AMZI}}}} \\star S_{{\\mathrm{{FDTD}}}}$\n"
        f"Circles: Circuit software ONA\nMax diff $= 6.87\\times 10^{{-5}}$",
        transform=ax1.transAxes, va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )

    # Top axis for heater voltage
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(0.0, 2.0)
    v_pi = summary["parameters"]["V_pi_V"]
    ticks_pi = [0.0, 0.5, 1.0, 1.5, 2.0]
    ax1_top.set_xticks(ticks_pi)
    ax1_top.set_xticklabels([f"{v_pi * np.sqrt(t):.2f} V" for t in ticks_pi], fontsize=7.5)
    ax1_top.set_xlabel("Heater bias voltage (V)", fontsize=8.0, labelpad=4)

    # Panel (b): 50 mW nonlinear 6-port comparison at theta = 0.25pi
    demo = summary["verification_metrics"]["demo_50mW_0p25pi"]
    p_ana = np.array(demo["analytic_powers_W"]) * 1e3
    p_ic = np.array(demo["lsf_native_powers_W"]) * 1e3
    port_names = [
        r"$P_{\mathrm{ref}}$", r"$P_{\mathrm{outW}}$",
        r"$P_{\mathrm{outU}}^{+}$", r"$P_{\mathrm{outD}}^{+}$",
        r"$P_{\mathrm{outU}}^{-}$", r"$P_{\mathrm{outD}}^{-}$"
    ]
    x = np.arange(6)
    w = 0.36
    b1 = ax2.bar(x - w / 2, p_ana, width=w, color=C_BLUE, label="Analytic Eqs. (1)–(10)")
    b2 = ax2.bar(x + w / 2, p_ic, width=w, color=C_RED, alpha=0.88, label="Circuit software (6 meters)")
    for xi, va, vi in zip(x, p_ana, p_ic):
        ax2.text(xi - w / 2, va + 0.28, f"{va:.2f}", ha="center", va="bottom", fontsize=6.8, color=C_BLUE)
        ax2.text(xi + w / 2, vi + 0.28, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.8, color=C_RED)
    ax2.set_xticks(x)
    ax2.set_xticklabels(port_names)
    ax2.set_ylim(0, 15.6)
    ax2.set_ylabel("Output power (mW)")
    ax2.set_title(r"(b) Nonlinear 6-port outputs (50 mW, $\theta = 0.25\pi$)")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#d1d5db")
    max_norm = summary["verification_metrics"]["lsf_demo_max_norm_error"]
    ax2.text(
        0.24, 0.74,
        f"$P_{{\\mathrm{{circ}}}}^{{+}} = 0.128$ W, $P_{{\\mathrm{{circ}}}}^{{-}} = 1.221$ W\n"
        f"$\\Phi_r^+ - \\Phi_r^- = +9.85$ mrad\n"
        f"$|T_{{WW}}^+ - T_{{WW}}^-| = 0.225$\n"
        f"Max diff $= {max_norm*1e3:.2f}\\times 10^{{-3}}\\,P_{{\\mathrm{{in}}}}$",
        transform=ax2.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff7ed", edgecolor="#fdba74")
    )

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "fig_S1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s4():
    """Fig. S4: Previously omitted panels from fig_honeycomb_network_verification.png."""
    d = np.load(DATA / "onn_and_network_sweeps.npz")
    ring_dphi = np.abs(d["ring_dphi_mrad"])
    ring_tww = d["ring_tww_diff"]
    bias_scales = d["bias_scales"]
    ll_err = d["ll_err"]
    ll_dphi = d["ll_max_dphi"] * 1e3  # convert rad to mrad

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65))

    # Panel (a): Spatial phase splitting across M1-M13
    x = np.arange(1, 14)
    in_set = {2, 7, 8, 9}
    out_set = {1, 6, 11, 12, 13}
    bar_colors = [C_BLUE if m in in_set else (C_GREEN if m in out_set else "#e07a5f") for m in x]
    ax1.bar(x, ring_dphi, width=0.62, color=bar_colors, alpha=0.9, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"M$_{{{m}}}$" for m in x], fontsize=7.6)
    ax1.set_ylabel(r"Phase splitting $|\Delta\Phi_m|$ (mrad)", color=C_DARK)
    ax1.set_xlabel("MRR vertex index")
    ax1.set_ylim(0, 14.0)
    ax1.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax1.set_title(r"(a) Spatial directional asymmetry at $P_{\mathrm{in}} = 79$ mW")

    ax1r = ax1.twinx()
    ax1r.plot(x, ring_tww, "-o", color=C_PURPLE, lw=1.6, ms=4.5, mfc="white", mew=1.3,
              label=r"$|\Delta T_{WW,m}|$", zorder=5)
    ax1r.set_ylabel(r"Through-port contrast $|\Delta T_{WW,m}|$", color=C_PURPLE)
    ax1r.tick_params(axis="y", colors=C_PURPLE)
    ax1r.set_ylim(0, 0.30)

    handles = [
        mpatches.Patch(facecolor=C_BLUE, label="Input vertices"),
        mpatches.Patch(facecolor="#e07a5f", label="Inner vertices"),
        mpatches.Patch(facecolor=C_GREEN, label="Out/Mon vertices"),
        mpl.lines.Line2D([0], [0], color=C_PURPLE, marker="o", mfc="white", label=r"$|\Delta T_{WW,m}|$"),
    ]
    ax1.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#d1d5db")

    # Panel (b): Lossless 18-boundary-port energy conservation vs global AMZI bias scale
    ax2.semilogy(bias_scales, np.maximum(ll_err, 1e-16), "-o", color=C_GREEN, ms=4.2, lw=1.5,
                 label="18-port residual")
    ax2.axhline(2.62e-14, color=C_GRAY, ls="--", lw=1.0, label=r"Max $= 2.62\times 10^{-14}$")
    ax2.set_ylim(1e-16, 1e-11)
    ax2.set_xlim(0.0, 1.5)
    ax2.set_xlabel("Global AMZI bias scaling factor")
    ax2.set_ylabel("Normalized power residual", color=C_GREEN)
    ax2.tick_params(axis="y", colors=C_GREEN)
    ax2.grid(True, which="both", alpha=0.22, lw=0.6)
    ax2.set_title(r"(b) Lossless 18-port conservation ($n_2 \neq 0$, $\alpha_0=\beta_{\mathrm{TPA}}=0$)")

    ax2r = ax2.twinx()
    ax2r.plot(bias_scales, ll_dphi, "-.s", color=C_RED, ms=3.8, lw=1.4, label=r"Peak $|\Delta\Phi|$")
    ax2r.set_ylabel(r"Peak $|\Delta\Phi|$ across 13 rings (mrad)", color=C_RED)
    ax2r.tick_params(axis="y", colors=C_RED)
    ax2r.set_ylim(0, 21.0)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#d1d5db", fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig_S4.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s5():
    """Fig. S5: Previously omitted ONN XOR panels + noise & power threshold sweeps."""
    d = np.load(DATA / "onn_and_network_sweeps.npz")
    s = json.loads((DATA / "onn_verification_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Real-Si nonlinear relative deviation on Output1 vs P_in
    pin_mw = d["pw_totals"] * 1e3
    lin_out1 = np.maximum(d["pw_lin"][:, 0], 1e-18)
    dev_tpa = np.abs(d["pw_tpa"][:, 0] - d["pw_lin"][:, 0]) / lin_out1 * 100.0
    dev_kt = np.abs(d["pw_kerr_tpa"][:, 0] - d["pw_lin"][:, 0]) / lin_out1 * 100.0
    dev_kerr = np.abs(d["pw_kerr"][:, 0] - d["pw_lin"][:, 0]) / lin_out1 * 100.0
    ax1.semilogy(pin_mw, dev_tpa, ":", color=C_BLUE, lw=1.9, label="TPA only")
    ax1.semilogy(pin_mw, dev_kt, "-", color=C_RED, lw=1.9, label="Kerr + TPA")
    ax1.semilogy(pin_mw, dev_kerr, "--", color=C_ORANGE, lw=1.6, label="Kerr only")
    ax1.set_xlim(0, 90)
    ax1.set_ylim(0.08, 250)
    ax1.set_xlabel(r"Total input power $P_{\mathrm{in}}$ (mW)")
    ax1.set_ylabel(r"$\mathrm{Output}_1$ nonlinear deviation (%)")
    ax1.set_title("(a) Nonlinear deviation on $\\mathrm{Output}_1$ vs. linear baseline")
    ax1.grid(True, which="both", alpha=0.22, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#d1d5db")

    # (b) 512 held-out XOR decision-score separation
    rng = np.random.default_rng(7)
    te_bits = d["te_bits"]
    sc_lin = d["scores_lin"]
    sc_kt = d["scores_kerr_tpa"]
    for b in range(4):
        idx = np.where(te_bits == b)[0]
        jit_l = rng.uniform(-0.12, 0.12, size=len(idx))
        jit_n = rng.uniform(-0.12, 0.12, size=len(idx))
        ax2.scatter(b - 0.16 + jit_l, sc_lin[idx], s=10, color=C_GRAY, alpha=0.45,
                    label="Linear lattice" if b == 0 else None)
        ax2.scatter(b + 0.16 + jit_n, sc_kt[idx], s=11, color=C_RED, alpha=0.75,
                    label="Kerr + TPA" if b == 0 else None)
    ax2.axhline(0.5, color=C_DARK, ls="--", lw=1.1, label="Decision threshold")
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["00 (0)", "01 (1)", "10 (1)", "11 (0)"])
    ax2.set_ylim(-0.15, 1.18)
    ax2.set_xlabel("Phase-coded input bits (target XOR)")
    ax2.set_ylabel("Linear I/Q readout score")
    ax2.set_title("(b) 512 held-out XOR readout scores ($P_{\\mathrm{in}} = 79$ mW)")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower center", ncol=3, frameon=True, framealpha=0.92, edgecolor="#d1d5db", fontsize=7.0)

    # (c) Coherent I/Q XOR accuracy vs readout noise sigma
    sig = np.array(s["noise_sweep"]["iq_noise_grid_sqrt_W"])
    acc_ns = s["noise_sweep"]["accuracy"]
    ax3.semilogx(sig, np.array(acc_ns["Linear"]) * 100, "--", color=C_GRAY, lw=1.5, label="Linear")
    ax3.semilogx(sig, np.array(acc_ns["TPA only"]) * 100, "-^", color=C_BLUE, ms=4.2, lw=1.6, label="TPA only")
    ax3.semilogx(sig, np.array(acc_ns["Kerr + TPA"]) * 100, "-o", color=C_RED, ms=4.2, lw=1.7, label="Kerr + TPA")
    ax3.semilogx(sig, np.array(acc_ns["Kerr only"]) * 100, "-s", color=C_ORANGE, ms=4.0, lw=1.6, label="Kerr only")
    ax3.axvline(9.96e-3, color=C_DARK, ls=":", lw=1.0)
    ax3.text(8.5e-3, 62, r"$\sigma = 9.96\times 10^{-3}$", rotation=90, va="bottom", ha="right", fontsize=7.2, color=C_DARK)
    ax3.set_ylim(45, 105)
    ax3.set_xlabel(r"Coherent I/Q noise $\sigma$ ($\sqrt{\mathrm{W}}$)")
    ax3.set_ylabel("Held-out XOR accuracy (%)")
    ax3.set_title("(c) Noise robustness of photonic XOR classification")
    ax3.grid(True, which="both", alpha=0.22, lw=0.6)
    ax3.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#d1d5db")

    # (d) Coherent I/Q XOR accuracy & contrast vs P_in at sigma = 1.5e-3 sqrt(W)
    pgrid = np.array(s["power_sweep"]["pin_grid_mW"])
    pacc = s["power_sweep"]["accuracy"]
    pcon = s["power_sweep"]["contrast"]
    ax4.plot(pgrid, np.array(pacc["TPA only"]) * 100, "-^", color=C_BLUE, ms=5, lw=1.6, label="TPA only (acc)")
    ax4.plot(pgrid, np.array(pacc["Kerr + TPA"]) * 100, "-o", color=C_RED, ms=5, lw=1.7, label="Kerr + TPA (acc)")
    ax4.plot(pgrid, np.array(pacc["Kerr only"]) * 100, "-s", color=C_ORANGE, ms=4.8, lw=1.6, label="Kerr only (acc)")
    ax4.set_ylim(45, 105)
    ax4.set_xlim(8, 82)
    ax4.set_xlabel(r"Total input power $P_{\mathrm{in}}$ (mW)")
    ax4.set_ylabel("Held-out XOR accuracy (%)")
    ax4.set_title(r"(d) Power scaling at $\sigma = 1.5\times 10^{-3}\,\sqrt{\mathrm{W}}$")
    ax4.grid(True, alpha=0.25, lw=0.6)

    ax4r = ax4.twinx()
    ax4r.plot(pgrid, pcon["TPA only"], ":^", color=C_BLUE, ms=4, lw=1.2, alpha=0.75, label="TPA only ($C_{\\mathrm{XOR}}$)")
    ax4r.plot(pgrid, pcon["Kerr + TPA"], ":o", color=C_RED, ms=4, lw=1.2, alpha=0.75, label="Kerr + TPA ($C_{\\mathrm{XOR}}$)")
    ax4r.plot(pgrid, pcon["Kerr only"], ":s", color=C_ORANGE, ms=4, lw=1.2, alpha=0.75, label="Kerr only ($C_{\\mathrm{XOR}}$)")
    ax4r.set_ylabel(r"Normalized contrast $C_{\mathrm{XOR}}$", color=C_GRAY)
    ax4r.tick_params(axis="y", colors=C_GRAY)
    ax4r.set_ylim(0, 0.72)

    h1, l1 = ax4.get_legend_handles_labels()
    ax4.legend(h1, l1, loc="center right", bbox_to_anchor=(0.99, 0.34), frameon=True, framealpha=0.94, edgecolor="#d1d5db", fontsize=7.1,
               title="Solid: acc., Dotted: $C_{\\mathrm{XOR}}$", title_fontsize=6.8)

    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    fig.savefig(OUT_DIR / "fig_S5.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_s2():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "lines.linewidth": 1.8,
    })
    d = np.load(DATA / "nonlinear_unit_verification.npz")
    dfs = d["dfs_ghz"]
    slin = d["spec_lin"]
    snl = d["spec_nl"]
    dphi = d["spec_dphi"] * 1e3  # mrad

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), layout="constrained")

    # (a) Linear vs Nonlinear spectrum at asymmetric bias theta=0.25*pi
    ax = axes[0]
    ax.plot(dfs, slin[:, 1], color="#1f2937", ls="--", lw=1.4, label=r"$P_{\mathrm{outW}}/P_{\mathrm{in}}$ (Linear, 0.1 mW)")
    ax.plot(dfs, snl[:, 1], color="#1f2937", lw=2.2, label=r"$P_{\mathrm{outW}}/P_{\mathrm{in}}$ (Nonlinear, 50 mW)")
    ax.plot(dfs, slin[:, 0], color="#d62728", ls="--", lw=1.4, label=r"$P_{\mathrm{ref}}/P_{\mathrm{in}}$ (Linear)")
    ax.plot(dfs, snl[:, 0], color="#d62728", lw=2.2, label=r"$P_{\mathrm{ref}}/P_{\mathrm{in}}$ (Nonlinear)")
    ax.plot(dfs, np.sum(slin[:, 2:], axis=1), color="#1f77b4", ls="--", lw=1.4, label=r"$\sum P_{\mathrm{drop}}/P_{\mathrm{in}}$ (Linear)")
    ax.plot(dfs, np.sum(snl[:, 2:], axis=1), color="#1f77b4", lw=2.2, label=r"$\sum P_{\mathrm{drop}}/P_{\mathrm{in}}$ (Nonlinear)")
    ax.axvline(-3.5, color="#8e44ad", ls=":", lw=1.3, label=r"Operating point $\Delta f = -3.5$ GHz")
    ax.set_xlabel(r"Frequency detuning $\Delta f = f - f_0$ (GHz)")
    ax.set_ylabel("Normalized output power")
    ax.set_title(r"(a) Kerr red-shift & TPA spectral distortion ($\theta = 0.25\pi$)")
    ax.set_xlim(-25, 20)
    ax.set_ylim(-0.02, 0.92)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=7.3, frameon=True, loc="upper right")

    # (b) Symmetry breaking spectrum Phi+ - Phi- vs detuning
    ax2 = axes[1]
    ax2.plot(dfs, dphi, color="#c0392b", lw=2.2, label=r"$\Phi_r^+ - \Phi_r^-$ (mrad)")
    ax2.axhline(0, color="#888888", ls=":", lw=0.9)
    ax2.axvline(-3.5, color="#8e44ad", ls=":", lw=1.3, label=r"Operating point $\Delta f = -3.5$ GHz")
    ax2.fill_between(dfs, 0, dphi, color="#c0392b", alpha=0.12)
    ax2.set_xlabel(r"Frequency detuning $\Delta f = f - f_0$ (GHz)")
    ax2.set_ylabel(r"Counter-propagating phase split $\Phi_r^+ - \Phi_r^-$ (mrad)")
    ax2.set_title(r"(b) Resonant CCW/CW phase split ($50$ mW, $\theta=0.25\pi$)")
    ax2.set_xlim(-25, 20)
    ax2.set_ylim(-0.4, 13.0)
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=True, loc="upper right")
    ax2.text(
        0.02, 0.96,
        "At $\\theta=0.25\\pi$: CW ($85.4\\%$) > CCW ($14.6\\%$)\n"
        "$\\Rightarrow I_r^+ + 2I_r^- > I_r^- + 2I_r^+ \\Rightarrow \\Phi_r^+ > \\Phi_r^-$\n"
        "Peak split sits on red-detuned flank ($n_2 > 0$).",
        transform=ax2.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
    )

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    out = OUT_DIR / "fig_S2.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print("Saved:", out)




if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig_s1()
    make_fig_s4()
    make_fig_s5()
    with mpl.rc_context():
        make_fig_s2()
