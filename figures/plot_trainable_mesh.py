"""Plot steady-state cascade and frozen-readout experiment outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PATTERNS = ("00", "01", "10", "11")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "^", "s", "D")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel_ring(fig, ax, nominal):
    ratio = np.array([
        1e-3 * np.abs(nominal[mode]["dPhi_mrad_M1_to_M13"])
        / nominal[mode]["cold_linewidth"]["phase_FWHM_rad"] for mode in PATTERNS
    ])
    image = ax.imshow(ratio, cmap="Blues", aspect="auto", vmin=0, vmax=max(.12, ratio.max()))
    row, col = np.where(ratio > .10)
    ax.scatter(col, row, s=12, marker="s", facecolors="none", edgecolors="#E69F00", lw=.85)
    ax.set_xticks(np.arange(13), [str(i) for i in range(1, 14)])
    ax.set_yticks(np.arange(4), PATTERNS)
    ax.set_xlabel("Ring number")
    ax.set_ylabel("Input pattern")
    fig.colorbar(image, ax=ax, label=r"$|\Delta\Phi|$/cold FWHM", pad=.02, shrink=.90)
    ax.set_title("a   SOI at nominal bias and power", loc="left")


def panel_count(ax, coarse, refined):
    series = [("Nominal SOI", coarse["SOI_nominal"]),
              ("SOI, best nominal bias", refined["SOI_refined_nominal"]),
              ("SOI, shared bias", refined["SOI_refined_shared_bias"]),
              ("AlGaAsOI, shared bias", refined["AlGaAsOI_refined_shared_bias"])]
    x = np.arange(4)
    offsets = np.linspace(-.28, .28, 4)
    for (label, data), offset, color, marker in zip(series, offsets, COLORS, MARKERS):
        values = [data["modes"][mode].get("count_gt_10pct", np.nan) for mode in PATTERNS]
        ax.scatter(x+offset, values, label=label, color=color, marker=marker, s=30)
    branch = refined["AlGaAsOI_refined_shared_bias"]
    for audit in branch["initialization_audit"]:
        mode = audit["mode"]
        chosen = branch["modes"][mode]["count_gt_10pct"]
        alternative = {run["count_gt_10pct"] for run in audit["runs"] if "count_gt_10pct" in run} - {chosen}
        if alternative:
            pos = PATTERNS.index(mode) + offsets[-1]
            ax.scatter([pos] * len(alternative), sorted(alternative), marker=MARKERS[-1],
                       facecolors="none", edgecolors=COLORS[-1], s=31, linewidths=.9)
    ax.axhline(6.5, color=".4", ls="--", lw=.8)
    ax.set_ylim(-.3, 13.4)
    ax.set_xticks(x, PATTERNS)
    ax.set_yticks([0, 3, 6, 7, 10, 13])
    ax.set_xlabel("Input pattern")
    ax.set_ylabel("Rings above 0.10 cold FWHM")
    ax.set_title("b   Nominal and shared-bias screening", loc="left")
    ax.legend(loc="lower center", ncol=2, frameon=False, handletextpad=.25, columnspacing=.6, fontsize=7)


def panel_slopes(ax, edges):
    columns = ("direct_edge_B_relocked", "clamp_A_relock_other_12")
    for mode, color, marker in zip(PATTERNS, COLORS, MARKERS):
        values = [[float(row[key]) for key in columns] for row in edges
                  if row["mode"] == mode and all(row[key] for key in columns)]
        ax.scatter(*np.asarray(values).T, label=mode, marker=marker, color=color, alpha=.75, s=19, lw=0)
    ax.plot([-.8, .8], [-.8, .8], lw=.85, ls="--", color=".5")
    ax.axhline(0, color=".8", lw=.5)
    ax.axvline(0, color=".8", lw=.5)
    for axis in (ax.set_xscale, ax.set_yscale):
        axis("symlog", linthresh=.01)
    ax.set(xlim=(-.83, .83), ylim=(-.83, .83),
           xlabel=r"Single-edge  $d\eta_B/d\eta_A$", ylabel=r"Full-network  $d\eta_B/d\eta_A$")
    ax.set_title("c   SOI directions at the nominal point", loc="left")
    ax.legend(loc="upper left", frameon=False, ncol=2, handletextpad=.25, columnspacing=.5, fontsize=7)


def panel_accuracy(fig, ax, results):
    variants = ("full", "linear", "fixed_random", "tree")
    tasks = ("xor", "xnor", "parity3", "circle")
    values = np.array([
        [results.get(f"{variant}/{task}", {}).get("test_correct_fraction", np.nan) * 100 for task in tasks]
        for variant in variants
    ])
    image = ax.imshow(values, cmap="cividis", aspect="auto", vmin=0, vmax=100)
    for (i, j), value in np.ndenumerate(values):
        label = f"{value:.1f}" if np.isfinite(value) else "—"
        ax.text(j, i, label, ha="center", va="center", color="white" if value < 53 else "#121212")
    ax.set_xticks(np.arange(4), ["XOR", "XNOR", "Parity-3", "Circle"])
    ax.set_yticks(np.arange(4), ["Full", "Linear", "Random bias", "Tree"])
    ax.set_xlabel("512 tests per Boolean task, 256 for circles")
    fig.colorbar(image, ax=ax, label="Held-out accuracy (%)", pad=.02, shrink=.90)
    ax.set_title("d   Nominal SOI, frozen Out2 projection", loc="left")


def plot(cascade, refined, logic, out):
    coarse_results = read(cascade / "cascade_conditions.json")
    refined_results = read(refined / "cascade_refined_conditions.json")
    logic_results = read(logic / "heldout_results.json")
    with (cascade / "edge_derivatives.csv").open(newline="", encoding="utf-8") as stream:
        edges = [row for row in csv.DictReader(stream) if row["condition"] == "SOI_nominal"
                 and float(row["requested_step_eta"]) == .00025]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    panel_ring(fig, axes[0, 0], coarse_results["SOI_nominal"]["modes"])
    panel_count(axes[0, 1], coarse_results, refined_results)
    panel_slopes(axes[1, 0], edges)
    panel_accuracy(fig, axes[1, 1], logic_results)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cascade", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--logic", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.cascade, args.refined, args.logic, args.out)
