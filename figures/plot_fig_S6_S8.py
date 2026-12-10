"""Plot the archived nominal Fig. S6 and the revised Fig. S8 from local JSON."""
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "reference"
OUT = ROOT / "build" / "figures"
P1 = json.loads((DATA / "revision_part1_r8_r2_r1.json").read_text(encoding="utf-8"))
P2 = json.loads((DATA / "revision_part2_rc_r1_r4_r6_r7_r9.json").read_text(encoding="utf-8"))
BIAS = json.loads((DATA / "bias_results.json").read_text(encoding="utf-8"))
PIN = json.loads((DATA / "pin_results.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.2,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 6.9,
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


def save_figure(fig, filename):
    fig.savefig(OUT / filename, dpi=300, bbox_inches="tight")


def make_updated_fig_s6():
    """Fig. S6: (a) Independent RK4 conservative TCMT vs transfer-matrix 9-port validation + lossless
    conservation residuals; (b) 10-seed NARMA-10 across architectures, readouts, and matched FIR/IIR baselines.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # (a) 9-port power comparison: Exact Transfer Matrix vs Independent RK4 ODE vs Circuit Software
    audit = P1["r8b_and_r2"]["table_s3_port_audit"]
    ports = [r["port"].replace("Output", "O").replace("Monitor", "Mon").replace("Ref", "R") for r in audit]
    tm_v = np.array([r["tm_mW"] for r in audit])
    rk4_v = np.array([r["rk4_tcmt_mW"] for r in audit])
    sim_v = np.array([r["circuit_sim_mW"] for r in audit])

    x = np.arange(len(ports))
    w = 0.27
    ax1.bar(x - w, tm_v, width=w, color=C_BLUE, alpha=0.90, label="Transfer matrix (TM)")
    ax1.bar(x, rk4_v, width=w, color=C_RED, alpha=0.88, label=r"Independent RK4 ODE ($\leq 2.1\%$)")
    ax1.bar(x + w, sim_v, width=w, color=C_GRAY, alpha=0.75, label="Circuit software (9 meters)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.01, 12.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ports, fontsize=7.3, fontweight="bold")
    ax1.set_ylabel("Port optical power at 79 mW (mW)")
    ax1.set_title("(a) Independent RK4 ODE vs. TM & circuit software")
    ax1.grid(True, axis="y", which="both", alpha=0.22, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#d1d5db", fontsize=6.7)
    ax1.text(
        0.03, 0.96,
        r"Conservative TCMT ($n_2 \neq 0$, lossless):" + "\n"
        r"$\Delta P/P_{\mathrm{in}} \leq 4.4\times 10^{-16}$ over $\pm 20\,\mathrm{GHz}$" + "\n"
        r"RK4 vs. TM: max $|\Delta E| = 4.89\times 10^{-4}\,\sqrt{\mathrm{W}}$",
        transform=ax1.transAxes, va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )

    # (b) 10-seed NARMA-10 NMSE comparison (Conservative TCMT + matched FIR/IIR baselines)
    narma = P2["narma10_10seed_summary"]
    cats = [
        ("Kerr+TPA\n(I/Q)", "SOI Kerr+TPA (I/Q)", C_RED),
        ("Kerr only\n(I/Q)", "SOI Kerr only (I/Q)", C_ORANGE),
        ("cross=0\n(I/Q)", "SOI Kerr+TPA (cross=0) (I/Q)", "#db2777"),
        ("Acyclic\n(I/Q)", "SOI Acyclic tree (I/Q)", C_PURPLE),
        ("Linear\n(I/Q)", "SOI Linear (I/Q)", C_GRAY),
        ("FIR\n(L=30)", "Linear FIR (L=30)", C_GREEN),
        ("Rand.\nIIR", "Random linear IIR (90-dim)", "#059669"),
        ("Kerr+TPA\n(Int.)", "SOI Kerr+TPA (Int)", "#b91c1c"),
        ("Linear\n(Int.)", "SOI Linear (Int)", "#4b5563"),
        ("FIR\n(L=10)", "Linear FIR (L=10)", C_TEAL),
        ("4 isol.\nrings", "SOI Disconnected 4 rings (I/Q)", C_BLUE),
    ]
    cx = np.arange(len(cats))
    means = [narma[k]["NMSE"] for _, k, _ in cats]
    stds = [narma[k]["NMSE_std"] for _, k, _ in cats]
    cols = [c for _, _, c in cats]

    ax2.bar(cx, means, yerr=stds, width=0.62, color=cols, alpha=0.84,
            capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": C_DARK}, zorder=3)
    rng = np.random.default_rng(11)
    for i, (_, k, _) in enumerate(cats):
        pts = narma[k]["all_seeds"]
        ax2.scatter(i + rng.uniform(-0.14, 0.14, size=len(pts)), pts, s=9,
                    color="white", edgecolors=C_DARK, linewidths=0.65, zorder=5)
        y_top = max(means[i] + stds[i], max(pts))
        ax2.text(i, y_top + 0.020, f"{means[i]:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax2.axhline(narma["Linear FIR (L=30)"]["NMSE"], color=C_GREEN, ls="--", lw=0.9, alpha=0.75)
    ax2.set_xticks(cx)
    ax2.set_xticklabels([lbl for lbl, _, _ in cats], fontsize=6.5)
    ax2.set_ylim(0, 0.88)
    ax2.set_ylabel("10-seed NARMA-10 NMSE")
    ax2.set_title("(b) Separate nominal benchmark (SOI NARMA-10)")
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)

    fig.tight_layout(w_pad=1.6)
    save_figure(fig, "fig_S6.png")
    plt.close(fig)
    print("Saved updated fig_S6.png")


def make_fig_s8():
    """Fig. S8: (a) R1 SOI p-i-n FCD+FCA & AlGaAsOI comparison; (b) R4 Receiver SNR & ADC sweep;
    (c) R6 Fabrication detuning & sidewall backscattering Monte Carlo; (d) R7 Hardware readout ablations.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) R1: SOI p-i-n (12.2 ps FCD+FCA) detuning sweep + AlGaAsOI pure-Kerr comparison
    sw = P1["r1_soi_and_algaas"]["soi_pin_12p2ps_detuning_sweep_79mW"]
    dfs = [-3.5, 0.0, 3.5, 7.0, 10.0]
    cx_sw = [sw[f"{d:+.1f}_GHz"]["C_XOR"] for d in dfs]
    dphi_sw = [sw[f"{d:+.1f}_GHz"]["max_dphi_mrad"] for d in dfs]

    ax1.plot(dfs, cx_sw, "-o", color=C_BLUE, lw=1.8, ms=5.5, label="SOI p-i-n cold sweep (79 mW, FCD/FCA)")
    ax1.axhline(P1["r1_soi_and_algaas"]["algaas_9p5mW"]["C_XOR"], color=C_RED, ls="--", lw=1.4,
                label=r"AlGaAsOI pure Kerr ($9.48\,\mathrm{mW}$)")
    ax1.axhline(P1["r1_soi_and_algaas"]["algaas_15p8mW"]["C_XOR"], color=C_ORANGE, ls="-.", lw=1.4,
                label=r"AlGaAsOI pure Kerr ($15.8\,\mathrm{mW}$)")
    pin = PIN
    ax1.scatter([pin["operating_condition"]["detuning_GHz"]], [pin["static_XOR"]["C_XOR"]],
                marker="D", s=38, color=C_DARK, edgecolor="white", linewidths=0.65, zorder=6,
                label="SOI p-i-n with thermal feedback")
    ax1.set_xlabel(r"Operating detuning $\Delta f$ (GHz)")
    ax1.set_ylabel(r"Normalized XOR contrast $C_{\mathrm{XOR}}$", color=C_BLUE)
    ax1.tick_params(axis="y", colors=C_BLUE)
    ax1.set_ylim(0, 1.18)
    ax1.set_xlim(-4.5, 11.0)
    ax1.grid(True, alpha=0.25, lw=0.6)
    ax1.set_title("(a) Cold detuning sweep and thermal operating point")

    ax1r = ax1.twinx()
    ax1r.plot(dfs, dphi_sw, ":s", color=C_PURPLE, lw=1.4, ms=4.5, mfc="white", mew=1.2,
              label=r"Cold sweep $|\Delta\Phi|$ (mrad)")
    ax1r.set_ylabel(r"Max $|\Delta\Phi_m|$ (mrad)", color=C_PURPLE)
    ax1r.tick_params(axis="y", colors=C_PURPLE)
    ax1r.set_ylim(0, 10.5)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.95, edgecolor="#d1d5db", fontsize=6.2)

    # (b) R4: Receiver SNR & ADC quantization sweep
    snr_d = P2["snr_and_adc_sweep"]
    snrs = [15, 20, 25, 30, 35, 45]
    nl_nm = [snr_d[f"SNR_{s}dB"]["SOI_KerrTPA"]["NARMA10_IQ"] for s in snrs]
    lin_nm = [snr_d[f"SNR_{s}dB"]["SOI_Linear"]["NARMA10_IQ"] for s in snrs]
    al_nm = [snr_d[f"SNR_{s}dB"]["AlGaAsOI_12mW"]["NARMA10_IQ"] for s in snrs]
    nl_mc = [snr_d[f"SNR_{s}dB"]["SOI_KerrTPA"]["MC_IQ"] for s in snrs]

    ax2.plot(snrs, nl_nm, "-o", color=C_RED, lw=1.8, ms=5.0, label="SOI Kerr+TPA (NARMA-10)")
    ax2.plot(snrs, lin_nm, "--s", color=C_GRAY, lw=1.6, ms=4.8, label="SOI Linear (NARMA-10)")
    ax2.plot(snrs, al_nm, "-.^", color=C_ORANGE, lw=1.6, ms=4.8, label="AlGaAsOI (12 mW encoding scale)")
    # Mark 8-bit and 6-bit ADC at 30 dB
    ax2.scatter([30], [snr_d["SNR_30dB_ADC8b"]["SOI_KerrTPA"]["NARMA10_IQ"]], s=55, marker="D",
                color=C_BLUE, zorder=6, label="30 dB + 8-bit ADC (0.276)")
    ax2.scatter([30], [snr_d["SNR_30dB_ADC6b"]["SOI_KerrTPA"]["NARMA10_IQ"]], s=55, marker="X",
                color=C_PURPLE, zorder=6, label="30 dB + 6-bit ADC (0.299)")
    ax2.set_xlabel("Receiver electrical SNR (dB)")
    ax2.set_ylabel("NARMA-10 NMSE (I/Q)", color=C_DARK)
    ax2.set_ylim(0.14, 0.72)
    ax2.set_xlim(13, 47)
    ax2.grid(True, alpha=0.25, lw=0.6)
    ax2.set_title("(b) Nominal receiver SNR and ADC sweep")

    ax2r = ax2.twinx()
    ax2r.plot(snrs, nl_mc, ":d", color=C_TEAL, lw=1.4, ms=4.5, label=r"SOI Kerr+TPA $\mathrm{MC}_{1\text{--}10}$")
    ax2r.set_ylabel(r"Memory capacity $\mathrm{MC}_{1\text{--}10}$", color=C_TEAL)
    ax2r.tick_params(axis="y", colors=C_TEAL)
    ax2r.set_ylim(4.5, 11.8)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#d1d5db", fontsize=5.8)

    # (c) R6: Monte Carlo fabrication detuning & sidewall backscattering robustness
    r6 = P2["fabrication_and_backscatter_R6"]
    sig_d = [0.0, 0.5, 1.0, 2.0]
    d1_det = [r6["rc_dxor_detuning_mc"][f"{s:.2f}_GHz"]["dXOR_mean_pct"][0] for s in sig_d]
    d2_det = [r6["rc_dxor_detuning_mc"][f"{s:.2f}_GHz"]["dXOR_mean_pct"][1] for s in sig_d]
    d3_det = [r6["rc_dxor_detuning_mc"][f"{s:.2f}_GHz"]["dXOR_mean_pct"][2] for s in sig_d]
    d3_det_sd = [r6["rc_dxor_detuning_mc"][f"{s:.2f}_GHz"]["dXOR_std_pct"][2] for s in sig_d]

    sig_b = [0.0, 0.2, 0.5, 1.0, 2.0]
    d1_bs = [r6["rc_dxor_backscatter_mc"][f"{s:.2f}_GHz_split"]["dXOR_mean_pct"][0] for s in sig_b]
    d2_bs = [r6["rc_dxor_backscatter_mc"][f"{s:.2f}_GHz_split"]["dXOR_mean_pct"][1] for s in sig_b]
    d3_bs = [r6["rc_dxor_backscatter_mc"][f"{s:.2f}_GHz_split"]["dXOR_mean_pct"][2] for s in sig_b]
    d3_bs_sd = [r6["rc_dxor_backscatter_mc"][f"{s:.2f}_GHz_split"]["dXOR_std_pct"][2] for s in sig_b]

    ax3.plot(sig_d, d1_det, "-o", color=C_BLUE, lw=1.6, ms=4.5, label=r"Detuning $\sigma_{\delta f}$: $d=1$")
    ax3.plot(sig_d, d2_det, "-s", color=C_TEAL, lw=1.5, ms=4.3, label=r"Detuning $\sigma_{\delta f}$: $d=2$")
    ax3.errorbar(sig_d, d3_det, yerr=d3_det_sd, fmt="-^", color=C_GREEN, lw=1.5, ms=4.5, capsize=2.5,
                 label=r"Detuning $\sigma_{\delta f}$: $d=3$")
    ax3.plot(sig_b, d1_bs, "--o", color=C_RED, lw=1.4, ms=4.2, mfc="white", label=r"Backscatter split: $d=1$")
    ax3.plot(sig_b, d2_bs, "--s", color=C_ORANGE, lw=1.4, ms=4.0, mfc="white", label=r"Backscatter split: $d=2$")
    ax3.errorbar(sig_b, d3_bs, yerr=d3_bs_sd, fmt="--^", color=C_PURPLE, lw=1.4, ms=4.2, mfc="white", capsize=2.5,
                 label=r"Backscatter split: $d=3$")
    ax3.set_xlabel(r"Disorder amplitude: $\sigma_{\delta f}$ or backscattering split (GHz)")
    ax3.set_ylabel("40 Gbaud delayed-XOR accuracy (%)")
    ax3.set_ylim(75, 103)
    ax3.set_xlim(-0.08, 2.12)
    ax3.grid(True, alpha=0.25, lw=0.6)
    ax3.set_title("(c) Nominal SOI disorder Monte Carlo")
    ax3.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.94, edgecolor="#d1d5db", fontsize=6.2)

    # (d) Compare the optical lattices at each selected bias, using the same test inputs.
    benchmark = BIAS
    fir = benchmark["FIR30"]
    platforms = ["SOI", "AlGaAsOI"]
    ticks = np.arange(len(platforms))
    width = 0.25
    for offset, key, label, color in [(-width, "NL", "Nonlinear", C_RED),
                                      (0, "matched_linear", "Same-bias linear", C_GRAY),
                                      (width, "fir", "FIR30", C_GREEN)]:
        values = [fir if key == "fir" else benchmark["test"][p]["readouts"]["IQ"][key]
                  for p in platforms]
        means = [v["mean"] for v in values]
        sds = [v["sample_SD"] for v in values]
        ax4.bar(ticks + offset, means, yerr=sds, width=width * 0.88, color=color,
                capsize=2.5, error_kw={"elinewidth": 0.9}, label=label, zorder=3)
        for tick, mean, sd in zip(ticks, means, sds):
            ax4.text(tick + offset, mean + sd + 0.006, f"{mean:.3f}",
                     ha="center", va="bottom", fontsize=6.8)
    ax4.set_xticks(ticks)
    ax4.set_xticklabels(["SOI\nCentral hex +0.35 V", "AlGaAsOI\nZero bias"])
    ax4.set_ylim(0, 0.25)
    ax4.set_ylabel("NARMA-10 I/Q NMSE")
    ax4.set_title("(d) Selected-bias test (seeds 2026–2035)")
    ax4.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax4.legend(loc="upper center", ncol=3, frameon=True, fontsize=6.7)

    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    save_figure(fig, "fig_S8.png")
    plt.close(fig)
    print("Saved fig_S8.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_updated_fig_s6()
    make_fig_s8()
