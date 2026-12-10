"""Generate Fig. S7: AMZI-bias reconfigurability across ONN/RC tasks and thermal switching dynamics."""
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "reference"
OUT = ROOT / "build" / "figures"
SUMMARY_JSON = DATA / "reconfigurability_summary.json"
RESULTS_JSON = DATA / "bias_results.json"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.2,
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


def main():
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    bias = data["bias_reconfigurability"]
    lin_gates = data["linear_lattice_6gates_IQ"]

    order = [
        ("Nominal\nbias", "Nominal bias"),
        ("Balanced\n50/50", "Balanced 50/50"),
        ("Central hex\n+0.35 V", "Central hex +0.35 V"),
        ("0.70x\nbias", "0.70x bias"),
        ("Zero bias\n(0 V)", "Zero bias (0 V)"),
    ]
    x = np.arange(len(order))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.6))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Multi-task Boolean logic switching (6 canonical gates: Linear vs Kerr+TPA)
    gates = ["XOR", "XNOR", "AND", "OR", "NAND", "NOR"]
    gx = np.arange(len(gates))
    lin_acc = [lin_gates[g] * 100.0 for g in gates]
    nl_acc = [bias["Nominal bias"]["gates_acc_low_noise"][g] * 100.0 for g in gates]
    w = 0.36
    ax1.bar(gx - w / 2, lin_acc, width=w, color=C_GRAY, alpha=0.85, label="Linear lattice (I/Q)")
    ax1.bar(gx + w / 2, nl_acc, width=w, color=C_RED, alpha=0.90, label="Kerr+TPA honeycomb (all 5 biases)")
    for xi, vl, vn in zip(gx, lin_acc, nl_acc):
        ax1.text(xi - w / 2, vl + 1.5, f"{vl:.0f}%", ha="center", va="bottom", fontsize=6.8, color=C_DARK)
        ax1.text(xi + w / 2, vn + 5.5, f"{vn:.0f}%", ha="center", va="bottom", fontsize=6.8, color=C_RED, fontweight="bold")
    ax1.set_xticks(gx)
    ax1.set_xticklabels(gates, fontweight="bold")
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Held-out accuracy (%)")
    ax1.set_title("(a) Static SOI Boolean gates (coherent I/Q)")
    ax1.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#d1d5db")

    # (b) ONN XOR contrast & forward transmission reconfigurability across AMZI bias states
    cxor_vals = [bias[k]["C_XOR"] for _, k in order]
    xor_hi = [bias[k]["gates_acc_high_noise_6p28e3"]["XOR"] * 100.0 for _, k in order]
    ax2.bar(x - 0.17, cxor_vals, width=0.34, color=C_ORANGE, alpha=0.88, label=r"Normalized contrast $C_{\mathrm{XOR}}$")
    for xi, vc in zip(x, cxor_vals):
        xoff = -0.24 if xi == 4 else -0.17
        ax2.text(xi + xoff, vc + 0.016, f"{vc:.3f}", ha="center", va="bottom", fontsize=6.8, color="#92400e", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in order], fontsize=7.3)
    ax2.set_ylim(0, 0.85)
    ax2.set_ylabel(r"Optical XOR contrast $C_{\mathrm{XOR}}$", color="#92400e")
    ax2.tick_params(axis="y", colors="#92400e")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax2.set_title("(b) Static SOI contrast and noise tolerance")

    ax2r = ax2.twinx()
    ax2r.plot(x + 0.17, xor_hi, "-o", color=C_BLUE, ms=5.0, lw=1.7, mfc="white", mew=1.4,
              label=r"XOR acc. ($\sigma = 6.28\times 10^{-3}\,\sqrt{\mathrm{W}}$)")
    offsets_y = [-1.8, -1.9, -1.8, -1.7, 1.4]
    for xi, vh, oy in zip(x, xor_hi, offsets_y):
        ax2r.text(xi + 0.17, vh + oy, f"{vh:.1f}%",
                  ha="center", va="center", fontsize=6.7, color=C_BLUE, fontweight="bold")
    ax2r.set_ylim(82, 106)
    ax2r.set_ylabel("High-noise XOR accuracy (%)", color=C_BLUE)
    ax2r.tick_params(axis="y", colors=C_BLUE)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.93, edgecolor="#d1d5db", fontsize=6.8)

    # (c) Selection uses only the designated selection seeds and the I/Q metric.
    selection = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["selection"]
    bar_width = 0.33
    for platform, offset, color in [("SOI", -bar_width / 2, C_RED),
                                    ("AlGaAsOI", bar_width / 2, C_TEAL)]:
        result = selection[platform]
        means = [result["candidates"][key]["mean"] for _, key in order]
        sds = [result["candidates"][key]["sample_SD"] for _, key in order]
        ax3.bar(x + offset, means, yerr=sds, width=bar_width, color=color, alpha=0.85,
                capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": C_DARK}, label=platform)
        selected = [key for _, key in order].index(result["selected_bias"])
        ax3.scatter([x[selected] + offset], [means[selected] + sds[selected] + 0.010],
                    marker="D", facecolor="white", edgecolor=color, zorder=4, s=26)
    ax3.set_xticks(x)
    ax3.set_xticklabels([label for label, _ in order])
    ax3.set_ylim(0, 0.218)
    ax3.set_ylabel("NARMA-10 I/Q NMSE")
    ax3.set_title("(c) AMZI bias selection (seeds 3026–3035)")
    ax3.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax3.legend(loc="upper left", ncol=2, frameon=True, fontsize=7)

    # (d) Thermo-optic reconfiguration step dynamics vs 40 Gbaud inference timescale
    t_us = np.linspace(0, 50, 500)
    t_step = 5.0
    tau_th = data["thermal_reconfig_params"]["tau_th_us"]
    theta_t = np.where(t_us < t_step, 0.0, np.pi * (1.0 - np.exp(-(t_us - t_step) / tau_th)))
    # Normalized AMZI CCW / CW split for 0 -> V_pi step (from 0/100 to 100/0)
    p_ccw = 0.5 * (1.0 - np.cos(theta_t))
    p_cw = 0.5 * (1.0 + np.cos(theta_t))
    t_50 = t_step + tau_th * np.log(2.0)

    ax4.plot(t_us, p_cw, "-", color=C_BLUE, lw=1.8, label=r"CW branch $|a_W^-|^2/P_{\mathrm{in}}$")
    ax4.plot(t_us, p_ccw, "-", color=C_RED, lw=1.8, label=r"CCW branch $|a_W^+|^2/P_{\mathrm{in}}$")
    ax4.axvline(t_step, color=C_GRAY, ls=":", lw=1.0)
    ax4.axvline(t_50, color=C_GREEN, ls="--", lw=1.1, label=r"50/50 crossing ($\tau_{\mathrm{th}}\ln 2 = 6.93\,\mu\mathrm{s}$)")
    ax4.axvspan(t_step, t_step + 3.0 * tau_th, color="#fef3c7", alpha=0.45, label=r"95% thermal settling ($3\tau_{\mathrm{th}} = 30\,\mu\mathrm{s}$)")
    ax4.set_xlim(0, 50)
    ax4.set_ylim(-0.04, 1.12)
    ax4.set_xlabel(r"Time ($\mu\mathrm{s}$)")
    ax4.set_ylabel("Normalized AMZI branch power")
    ax4.set_title(r"(d) Thermo-optic reconfiguration ($\tau_{\mathrm{th}} = 10\,\mu\mathrm{s}$)")
    ax4.grid(True, alpha=0.25, lw=0.6)
    ax4.legend(loc="center right", frameon=True, framealpha=0.94, edgecolor="#d1d5db", fontsize=6.7)
    ax4.text(
        0.03, 0.14,
        "Timescale separation:\n"
        r"$\bullet$ Reconfig: $\tau_{\mathrm{th}} = 10\,\mu\mathrm{s}$ ($f_{\mathrm{3dB}} \approx 15.9\,\mathrm{kHz}$)" + "\n"
        r"$\bullet$ Inference: $T_s = 25\,\mathrm{ps}$ ($40\,\mathrm{Gbaud}$ Kerr/TPA)",
        transform=ax4.transAxes, va="bottom", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )

    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    fig.savefig(OUT / "fig_S7.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
