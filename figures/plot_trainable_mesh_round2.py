"""Render the power-branch, Boolean coverage, and static-detuning comparisons."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


BLUE = "#17658a"
ORANGE = "#ac541e"
INK = "#202b31"
GREY = "#687982"
FAMILIES = ("full", "tree", "linear_full", "linear_tree", "fixed_random", "spm_only", "xpm_only")
DISPLAY = ("Full Kerr", "Tree Kerr", "Full linear", "Tree linear", "Fixed phases", "SPM only", "XPM only")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .65, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
        "svg.fonttype": "none", "legend.frameon": False, "legend.fontsize": 7,
    })


def save(fig, out, name):
    for extension in ("png", "pdf"):
        fig.savefig(out/f"{name}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def branches(source, out):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    for i, (key, platform, work) in enumerate((("algaas_00", "AlGaAsOI · 00", 10), ("soi_110", "SOI · 110", 79))):
        sweep_path = source/f"{key}_sweep_fine.json"
        if not sweep_path.exists():
            sweep_path = source/f"{key}_sweep_slow.json"
        sweep = read(sweep_path)
        ax, wave = axes[:, i]
        ax.set_title(platform, loc="left")
        ax.axvline(work, color=GREY, linestyle=":", lw=1)
        for direction, color in (("up", BLUE), ("down", ORANGE)):
            rows = sweep[direction]
            power = np.array([row["power_mW"] for row in rows])
            field = 1000*np.array([row["Out2_sqrt_W"][0] for row in rows])
            accepted = np.array([row["converged"] for row in rows])
            ax.plot(power, np.where(accepted, field, np.nan), color=color, lw=1.25)
            ax.scatter(power[~accepted], field[~accepted], s=9, marker="x", color=color, lw=.65, alpha=.8)
        ax.set_xlabel("Total incident power (mW)")
        ax.set_ylabel(r"Re($E_{\mathrm{Out2}}$) ($10^{-3}\,\sqrt{\mathrm{W}}$)")
        ax.set_xlim(left=0)
        ax.text(.02, .06,
                f'{sweep["paired_converged"]}/{sweep["paired_total"]} pairs pass terminal check',
                transform=ax.transAxes, fontsize=7, color=GREY,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
        for step, color, linestyle in ((8, GREY, ":"), (4, ORANGE, "--"), (2, BLUE, "-")):
            path = source/f"{key}_work_{step}ps.csv"
            trace = np.loadtxt(path, delimiter=",")
            wave.plot(trace[:, 0]/1000, trace[:, 2]*1000, color=color, linestyle=linestyle,
                      lw=1, label=f"{step} ps")
        delayed = source/f"{key}_delay_0.1ps_long.csv"
        if not delayed.exists():
            delayed = source/f"{key}_delay_0.1ps.csv"
        if delayed.exists():
            trace = np.loadtxt(delayed, delimiter=",")
            wave.plot(trace[:, 0]/1000, trace[:, 2]*1000, color=INK, lw=.7, alpha=.55,
                      label="Arm delays, 0.1 ps")
        wave.axvline(1.6, color=GREY, lw=.8, linestyle=":")
        wave.set_xlabel("Time from zero input (ns)")
        wave.set_ylabel(r"Re($E_{\mathrm{Out2}}$) ($10^{-3}\,\sqrt{\mathrm{W}}$)")
    axes[0, 0].legend(handles=[
        Line2D([], [], color=BLUE, lw=1.3, label="Up"), Line2D([], [], color=ORANGE, lw=1.3, label="Down"),
        Line2D([], [], color=GREY, marker="x", linestyle="", label="Unsettled terminal"),
    ], loc="upper left", ncols=2)
    axes[1, 0].legend(loc="best", ncols=2)
    save(fig, out, "tcmt_power_branches")


def coverage(source, out):
    summary = read(source/"coverage_summary.json")["groups"]
    manifest = read(source/"function_manifest.json")
    with (source/"coverage_by_function.csv").open(encoding="utf-8", newline="") as f:
        rows = {(row["bits"], row["family"], int(row["id"])): row for row in csv.DictReader(f)}
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), layout="constrained",
                             height_ratios=(7, 5))
    palette = ListedColormap(["#efefef", "#f7dcb7", "#a6bac6", "#23827c"])
    norm = BoundaryNorm(np.arange(-.5, 4.5), palette.N)
    for bits, ax, families in (("2", axes[0], FAMILIES), ("3", axes[1], FAMILIES[:5])):
        ids = [row["id"] for row in manifest[bits]]
        matrix = np.zeros((len(families), len(ids)))
        for j, family in enumerate(families):
            for k, index in enumerate(ids):
                row = rows[(bits, family, index)]
                if row["qualified"] == "True":
                    matrix[j, k] = 3
                elif row["test_n"] and int(row["test_unresolved"]) == int(row["train_unresolved"]) == 0:
                    matrix[j, k] = 2
                elif row["test_n"]:
                    matrix[j, k] = 1
        ax.imshow(matrix, cmap=palette, norm=norm, aspect="auto", interpolation="none")
        ax.set_title(f"{bits}-input Boolean functions", loc="left")
        ax.set_yticks(range(len(families)), [
            f'{name}  {summary[f"{bits}/{family}"]["qualified"]}/{len(ids)}'
            for name, family in zip(DISPLAY, families)])
        tick_size = 7 if bits == "2" else 6.
        labels = [f"{index}" + ("*" if not row["linearly_separable"] else "")
                  for index, row in zip(ids, manifest[bits])]
        ax.set_xticks(range(len(ids)), labels, fontsize=tick_size, rotation=0 if bits == "2" else 90)
        ax.set_xticks(np.arange(-.5, len(ids)), minor=True)
        ax.set_yticks(np.arange(-.5, len(families)), minor=True)
        ax.grid(which="minor", color="white", linewidth=.55)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Function ID  (* not a linear threshold function)")
    fig.legend(handles=[
        Patch(color=palette(3), label="Verified ≥95%"),
        Patch(color=palette(2), label="Resolved below 95%"),
        Patch(color=palette(1), label="Unresolved trajectories"),
        Patch(color=palette(0), label="No scored holdout"),
    ], loc="outside lower center", ncols=4)
    save(fig, out, "tcmt_boolean_coverage")


def detuning(source, out, family="full"):
    path = source/"detuning.json"
    if not path.exists():
        return
    data = read(path)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), layout="constrained",
                             sharex="row", sharey=True)
    keys = ("2", "3") if family == "full" else ("2_tree", "3_tree")
    if not any(key in data["tasks"] for key in keys):
        plt.close(fig)
        return
    for i, (key, name) in enumerate(zip(keys, ("XOR", "Three-input parity"))):
        if key not in data["tasks"]:
            axes[0, i].set_visible(False)
            axes[1, i].set_visible(False)
            continue
        task = data["tasks"][key]
        ax_common, ax_random = axes[:, i]
        ax_common.set_title(name + ("" if task["baseline_qualifies"] else " · baseline below criterion"),
                            loc="left")
        for ax in (ax_common, ax_random):
            ax.axhline(95, color=GREY, lw=.9, linestyle=":")
            ax.set_ylim(-2, 102)
            ax.set_ylabel("Held-out accuracy (%)")
        common = [row for key, row in task["rows"].items() if key == "zero" or key.startswith("common")]
        common.sort(key=lambda row: row["shift_GHz"][0])
        x = np.array([row["shift_GHz"][0] for row in common])
        y = 100*np.array([row["accuracy"] for row in common])
        resolved = np.array([row["unresolved"] == 0 for row in common])
        ax_common.plot(x, y, color=BLUE, lw=1)
        ax_common.scatter(x[resolved], y[resolved], color=BLUE, s=17)
        ax_common.scatter(x[~resolved], y[~resolved], color=BLUE, s=18, marker="x")
        ax_common.set_xlabel("Common resonance shift (GHz)")
        for key, row in task["rows"].items():
            if key == "zero" or key.startswith("independent"):
                offset = 0. if key == "zero" else (int(key.rsplit("_", 1)[1])-2)*.018
                ax_random.scatter(row["rms_GHz"] + offset, 100*row["accuracy"], color=ORANGE,
                                  marker="x" if row["unresolved"] else "o", s=18, alpha=.8)
        ax_random.set_xlabel("Independent resonance shift RMS (GHz)")
    fig.legend(handles=[Line2D([], [], color=GREY, marker="x", linestyle="", label="Includes unresolved trajectories")],
               loc="outside lower center")
    save(fig, out, f"tcmt_static_detuning_{family}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    branches(args.data, args.out)
    coverage(args.data, args.out)
    detuning(args.data, args.out)
    detuning(args.data, args.out, family="tree")


if __name__ == "__main__":
    main()
