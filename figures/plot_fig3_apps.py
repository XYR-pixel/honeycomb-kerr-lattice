"""Generate Figure 3 (fig3_apps.pdf / fig3_apps.png) for Optics Letters resubmission.

Double-column (178 mm) four-panel figure under linear coherent I/Q readout:
  (a) Static XOR contrast and accuracy: Linear, TPA only, Kerr only, Kerr+TPA,
      plus two controls (No cross-coupling, Cut loops).
  (b) Memory recall R^2(k) at 40 Gbaud vs 4 isolated rings (exact conservative TCMT).
  (c) Delayed-XOR accuracy at 40 Gbaud (d = 1, 2, 3).
  (d) NARMA-10 I/Q NMSE on test seeds 2026-2035 at preselected biases:
      SOI (Central hex +0.35 V) and AlGaAsOI (Zero bias), each paired with
      same-bias linear lattice and 30-lag input-only linear FIR (0.157).

All text sizes >= 7 pt; colorblind-safe Okabe-Ito palette.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Data paths (read-only)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "build" / "figures"

VERIF_DIR = ROOT / "data" / "exports"
REFERENCE = ROOT / "data" / "reference"

# Exact per-delay R^2(k) (k = 1..10) from conservative split-delay TCMT
# (run_r4_r6_r7_r9_rc_suite.py, seed 2026, noise_rel = 5e-4, SOI 60 mW encoding scale).
# Verified sums match revision_part2_rc_r1_r4_r6_r7_r9.json to < 1e-6:
#   Linear = 9.971377, Kerr+TPA = 9.959275, 4 isolated rings = 3.224409.
R2_CONSERVATIVE = {
    "delays": np.arange(1, 11),
    "SOI Linear": np.array([
        0.99993055, 0.99964015, 0.99917087, 0.99897128, 0.99899374,
        0.99867035, 0.99801340, 0.99474931, 0.99230720, 0.99093062,
    ]),
    "SOI Kerr+TPA": np.array([
        0.99979504, 0.99954621, 0.99927298, 0.99888943, 0.99889186,
        0.99770468, 0.99672521, 0.99301701, 0.99188937, 0.98354319,
    ]),
    "SOI Disconnected 4 rings": np.array([
        0.98910539, 0.80360947, 0.42620415, 0.30396608, 0.28078907,
        0.23939840, 0.13163274, 0.04347919, 0.00581847, 0.00040583,
    ]),
}

# ---------------------------------------------------------------------------
# Typography & vector export (all fonts >= 7 pt at 178 mm print width)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
})

# Colorblind-safe Okabe-Ito palette
OI_GRAY   = "#94A3B8"
OI_SLATE  = "#475569"
OI_DARK   = "#1E293B"
OI_SKY    = "#56B4E9"
OI_BLUE   = "#0072B2"
OI_ORANGE = "#E69F00"
OI_VERM   = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_TEAL   = "#009E73"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    onn_m = json.loads((VERIF_DIR / "onn_verification_summary.json").read_text(encoding="utf-8"))
    p2 = json.loads((REFERENCE / "revision_part2_rc_r1_r4_r6_r7_r9.json").read_text(encoding="utf-8"))
    bp = json.loads((REFERENCE / "bias_results.json").read_text(encoding="utf-8"))

    xb = onn_m["xor_benchmarks"]
    abl = onn_m["ablations_79mW"]
    mc_dx = p2["mc_dxor_summary"]

    # Double-column Optics Letters width: 178 mm = 7.008 in
    fig_w = 178.0 / 25.4
    fig_h = 114.0 / 25.4
    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    # ==================================================================
    # (a) Static XOR contrast (bars, left) and accuracy (symbols, right)
    # ==================================================================
    ax = axes[0, 0]
    cats = ["Linear", "TPA\nonly", "Kerr\nonly", "Kerr+\nTPA", "No\ncross", "Cut\nloops"]
    contrasts = [
        xb["Linear"]["normalized_field_xor_contrast"],
        xb["TPA only"]["normalized_field_xor_contrast"],
        xb["Kerr only"]["normalized_field_xor_contrast"],
        xb["Kerr + TPA"]["normalized_field_xor_contrast"],
        abl["No cross-coupling (cross=0, asym bias)"]["normalized_field_xor_contrast"],
        abl["Acyclic tree (cross=2, 3 loops cut)"]["normalized_field_xor_contrast"],
    ]
    accs = [
        xb["Linear"]["coherent_iq_accuracy"] * 100.0,
        xb["TPA only"]["coherent_iq_accuracy"] * 100.0,
        xb["Kerr only"]["coherent_iq_accuracy"] * 100.0,
        xb["Kerr + TPA"]["coherent_iq_accuracy"] * 100.0,
        abl["No cross-coupling (cross=0, asym bias)"]["coherent_iq_accuracy"] * 100.0,
        abl["Acyclic tree (cross=2, 3 loops cut)"]["coherent_iq_accuracy"] * 100.0,
    ]
    bar_colors = [OI_GRAY, OI_SKY, OI_ORANGE, OI_VERM, OI_BLUE, OI_PURPLE]

    x_a = np.arange(len(cats))
    ax.bar(x_a, contrasts, width=0.58, color=bar_colors, edgecolor=OI_DARK,
           linewidth=0.55, zorder=3)

    # Subtle vertical separator between 4 physics regimes and 2 controls
    ax.axvline(3.5, color="#CBD5E1", lw=0.9, ls="--", zorder=2)
    ax.text(4.5, 0.79, "Controls", fontsize=7.0, color=OI_SLATE,
            ha="center", va="top", style="italic")

    ax.set_xticks(x_a)
    ax.set_xticklabels(cats)
    ax.set_ylabel(r"XOR contrast $C_{\mathrm{XOR}}$")
    ax.set_ylim(0.0, 0.85)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.grid(axis="y", alpha=0.22, lw=0.5, zorder=1)
    ax.set_title("(a) Static photonic XOR logic (I/Q)", loc="left", pad=5.0)

    # Right axis: held-out accuracy as high-contrast diamond symbols
    ax_r = ax.twinx()
    ax_r.axhline(50.0, color=OI_SLATE, lw=0.8, ls=":", alpha=0.75, zorder=2)
    ax_r.plot(x_a, accs, linestyle="none", marker="D", markersize=4.8,
              markerfacecolor="white", markeredgecolor=OI_DARK, markeredgewidth=1.15,
              zorder=5)
    ax_r.set_ylabel("Accuracy (%)", color=OI_DARK, labelpad=4.0)
    ax_r.set_ylim(0.0, 122.0)
    ax_r.set_yticks([0, 50, 100])
    ax_r.spines["top"].set_visible(False)

    leg_a = [
        Patch(facecolor=OI_VERM, edgecolor=OI_DARK, lw=0.55, label=r"$C_{\mathrm{XOR}}$ (bars)"),
        Line2D([0], [0], color="none", marker="D", ms=4.8, mfc="white",
               mec=OI_DARK, mew=1.2, label="Accuracy"),
    ]
    ax.legend(handles=leg_a, loc="upper left", ncol=2, frameon=True,
              framealpha=0.94, edgecolor="#E2E8F0", columnspacing=0.8,
              handlelength=1.1, handletextpad=0.4, borderpad=0.28)

    # ==================================================================
    # (b) Memory recall R^2(k) at 40 Gbaud vs 4 isolated rings
    # ==================================================================
    ax = axes[0, 1]
    delays = R2_CONSERVATIVE["delays"]
    mc_lin = mc_dx["SOI Linear"]["MC_IQ"]
    mc_nl = mc_dx["SOI Kerr+TPA"]["MC_IQ"]
    mc_disc = mc_dx["SOI Disconnected 4 rings"]["MC_IQ"]

    # Check exact sum consistency with revision_part2 JSON
    assert abs(np.sum(R2_CONSERVATIVE["SOI Linear"]) - mc_lin) < 1e-4
    assert abs(np.sum(R2_CONSERVATIVE["SOI Kerr+TPA"]) - mc_nl) < 1e-4
    assert abs(np.sum(R2_CONSERVATIVE["SOI Disconnected 4 rings"]) - mc_disc) < 1e-4

    ax.fill_between(delays, 0.0, R2_CONSERVATIVE["SOI Kerr+TPA"],
                    color=OI_VERM, alpha=0.07, zorder=1)
    ax.plot(delays, R2_CONSERVATIVE["SOI Linear"], "s--", color=OI_SLATE,
            lw=1.35, ms=4.0, mfc="white", mew=1.0,
            label=f"Linear lattice (MC = {mc_lin:.2f})", zorder=3)
    ax.plot(delays, R2_CONSERVATIVE["SOI Kerr+TPA"], "o-", color=OI_VERM,
            lw=1.7, ms=4.2,
            label=f"Kerr+TPA lattice (MC = {mc_nl:.2f})", zorder=4)
    ax.plot(delays, R2_CONSERVATIVE["SOI Disconnected 4 rings"], "^-.", color=OI_BLUE,
            lw=1.5, ms=4.5,
            label=f"4 isolated rings (MC = {mc_disc:.2f})", zorder=3)

    ax.set_xlabel("Delay step $k$ (40 Gbaud)")
    ax.set_ylabel(r"Memory recall $R^2(k)$")
    ax.set_xlim(0.7, 10.3)
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_ylim(-0.04, 1.12)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.grid(alpha=0.22, lw=0.5)
    ax.set_title("(b) Fading temporal memory (I/Q)", loc="left", pad=5.0)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.60), frameon=True,
              framealpha=0.95, edgecolor="#E2E8F0", handlelength=1.7,
              borderpad=0.32, labelspacing=0.28)

    # ==================================================================
    # (c) Delayed-XOR accuracy (d = 1, 2, 3) at 40 Gbaud
    # ==================================================================
    ax = axes[1, 0]
    xd = np.arange(3)
    w = 0.19
    dxor_series = [
        (-1.5 * w, np.array(mc_dx["SOI Linear"]["dXOR_IQ"]) * 100.0, OI_GRAY, "Linear"),
        (-0.5 * w, np.array(mc_dx["SOI Kerr+TPA (cross=0)"]["dXOR_IQ"]) * 100.0, OI_BLUE, "No cross"),
        ( 0.5 * w, np.array(mc_dx["SOI Kerr only"]["dXOR_IQ"]) * 100.0, OI_ORANGE, "Kerr only"),
        ( 1.5 * w, np.array(mc_dx["SOI Kerr+TPA"]["dXOR_IQ"]) * 100.0, OI_VERM, "Kerr+TPA"),
    ]
    for offset, vals, col, lbl in dxor_series:
        ax.bar(xd + offset, vals, width=w, color=col, edgecolor=OI_DARK,
               linewidth=0.45, label=lbl, zorder=3)

    ax.axhline(50.0, color=OI_SLATE, lw=0.85, ls="--", alpha=0.8, zorder=2)
    ax.set_xticks(xd)
    ax.set_xticklabels([r"$d=1$ (25 ps)", r"$d=2$ (50 ps)", r"$d=3$ (75 ps)"])
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_ylim(0.0, 128.0)
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y", alpha=0.22, lw=0.5, zorder=1)
    ax.set_title(r"(c) Delayed-XOR ($u_n \oplus u_{n-d}$, 40 Gbaud)", loc="left", pad=5.0)
    ax.legend(loc="upper center", ncol=4, frameon=True, framealpha=0.95,
              edgecolor="#E2E8F0", columnspacing=0.75, handlelength=1.0,
              handletextpad=0.35, borderpad=0.26)

    # ==================================================================
    # (d) NARMA-10 I/Q NMSE on 10 test seeds (2026-2035) at preselected bias
    # ==================================================================
    ax = axes[1, 1]
    fir30_mean = bp["FIR30"]["mean"]
    soi_iq = bp["test"]["SOI"]["readouts"]["IQ"]
    alg_iq = bp["test"]["AlGaAsOI"]["readouts"]["IQ"]

    # Extract exact means, sample SDs, and per-seed points directly from results.json
    soi_nl_m, soi_nl_sd = soi_iq["NL"]["mean"], soi_iq["NL"]["sample_SD"]
    soi_lin_m, soi_lin_sd = soi_iq["matched_linear"]["mean"], soi_iq["matched_linear"]["sample_SD"]
    alg_nl_m, alg_nl_sd = alg_iq["NL"]["mean"], alg_iq["NL"]["sample_SD"]
    alg_lin_m, alg_lin_sd = alg_iq["matched_linear"]["mean"], alg_iq["matched_linear"]["sample_SD"]

    soi_nl_seeds = [r["NL"] for r in soi_iq["per_seed"]]
    soi_lin_seeds = [r["matched_linear"] for r in soi_iq["per_seed"]]
    alg_nl_seeds = [r["NL"] for r in alg_iq["per_seed"]]
    alg_lin_seeds = [r["matched_linear"] for r in alg_iq["per_seed"]]

    print(f"SOI (Central hex +0.35 V): NL = {soi_nl_m:.4f} +/- {soi_nl_sd:.4f}, "
          f"Linear = {soi_lin_m:.4f} +/- {soi_lin_sd:.4f}")
    print(f"AlGaAsOI (Zero bias):      NL = {alg_nl_m:.4f} +/- {alg_nl_sd:.4f}, "
          f"Linear = {alg_lin_m:.4f} +/- {alg_lin_sd:.4f}")
    print(f"FIR30 input baseline:      {fir30_mean:.4f}")

    xg = np.array([0.0, 1.0])
    bw = 0.30
    nl_means = [soi_nl_m, alg_nl_m]
    nl_sds   = [soi_nl_sd, alg_nl_sd]
    lin_means = [soi_lin_m, alg_lin_m]
    lin_sds   = [soi_lin_sd, alg_lin_sd]

    # Nonlinear bars (Vermilion) and same-bias linear lattice bars (Gray)
    ax.bar(xg - bw / 2 - 0.02, nl_means, width=bw, color=OI_VERM, alpha=0.88,
           edgecolor=OI_DARK, lw=0.55, label="Nonlinear lattice", zorder=3)
    ax.bar(xg + bw / 2 + 0.02, lin_means, width=bw, color=OI_GRAY, alpha=0.90,
           edgecolor=OI_DARK, lw=0.55, label="Same-bias linear", zorder=3)

    # Error bars (sample SD across 10 test seeds)
    err_kw = dict(fmt="none", ecolor=OI_DARK, elinewidth=1.0, capsize=2.8, capthick=0.9, zorder=5)
    ax.errorbar(xg - bw / 2 - 0.02, nl_means, yerr=nl_sds, **err_kw)
    ax.errorbar(xg + bw / 2 + 0.02, lin_means, yerr=lin_sds, **err_kw)

    # Overlay subtle individual test-seed dots (deterministic small horizontal jitter)
    jitter = np.linspace(-0.075, 0.075, 10)
    seed_sets = [
        (xg[0] - bw / 2 - 0.02, soi_nl_seeds),
        (xg[0] + bw / 2 + 0.02, soi_lin_seeds),
        (xg[1] - bw / 2 - 0.02, alg_nl_seeds),
        (xg[1] + bw / 2 + 0.02, alg_lin_seeds),
    ]
    for x_pos, vals in seed_sets:
        ax.scatter(x_pos + jitter, vals, s=9.5, facecolors="white",
                   edgecolors=OI_DARK, linewidths=0.65, alpha=0.72, zorder=6)

    # Horizontal 30-lag input-only linear FIR benchmark
    h_fir = ax.axhline(fir30_mean, color=OI_TEAL, lw=1.45, ls="--", zorder=4)

    ax.set_xticks(xg)
    ax.set_xticklabels(["SOI\n(Central hex +0.35 V)", "AlGaAsOI\n(Zero bias)"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("NARMA-10 NMSE (I/Q)")
    ax.set_ylim(0.0, 0.295)
    ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.grid(axis="y", alpha=0.22, lw=0.5, zorder=1)
    ax.set_title("(d) NARMA-10 I/Q NMSE (10 test seeds)", loc="left", pad=5.0)
    leg_d = [
        Patch(facecolor=OI_VERM, alpha=0.88, edgecolor=OI_DARK, lw=0.55, label="Nonlinear lattice"),
        Patch(facecolor=OI_GRAY, alpha=0.90, edgecolor=OI_DARK, lw=0.55, label="Same-bias linear"),
        Line2D([0], [0], color=OI_TEAL, lw=1.45, ls="--",
               label=f"30-lag input FIR ({fir30_mean:.3f})"),
    ]
    ax.legend(handles=leg_d, loc="upper center", ncol=2, frameon=True,
              framealpha=0.95, edgecolor="#E2E8F0", columnspacing=0.8,
              handlelength=1.35, handletextpad=0.4, borderpad=0.26, labelspacing=0.2)

    for ax_i in axes.ravel():
        ax_i.spines["top"].set_visible(False)
        if ax_i is not axes[0, 0]:
            ax_i.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.075, right=0.980, top=0.935, bottom=0.115,
                        wspace=0.40, hspace=0.40)

    pdf_path = OUT_DIR / "fig3_apps.pdf"
    png_path = OUT_DIR / "fig3_apps.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print("Saved:", pdf_path, png_path)


if __name__ == "__main__":
    main()
