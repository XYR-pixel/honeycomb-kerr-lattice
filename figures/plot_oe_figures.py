"""Figures 1-5 of the Optics Express manuscript (vector PDF + PNG preview).

Usage: python figures/plot_oe_figures.py --results ../trainable-mesh-results --out build/oe_figures
Each series is distinguished by line style, marker or hatch as well as colour.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
import honeycomb_paper_model as hm  # noqa: E402
from check_single_node_and_ablations import Node, arm_dispersion  # noqa: E402

BLUE, ORANGE, GREEN, PINK, GREY, INK, YELLOW = ("#0072B2", "#D55E00", "#009E73", "#CC79A7",
                                                "#6b6b6b", "#1b1b1b", "#E69F00")
PATTERNS = ("00", "01", "10", "11")
CUT = {(1, 6), (9, 10), (10, 13)}
CELLS = ((1, 2, 3, 4, 5, 6), (3, 7, 8, 9, 10, 4), (4, 10, 13, 12, 11, 5))
NONLINEAR_NOMINAL = {2, 3, 7, 8, 9}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "legend.frameon": False,
        "pdf.fonttype": 42, "lines.linewidth": 1.2, "hatch.linewidth": .6,
    })


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=250)
    plt.close(fig)


def label(ax, text, x=-0.02, y=1.02):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


# ----------------------------------------------------------------------------------- Fig. 1
def arc_arrow(ax, r, start, stop, style_kw, ccw=True):
    t = np.linspace(np.radians(start), np.radians(stop), 60)
    ax.plot(r*np.cos(t), r*np.sin(t), **style_kw)
    end = np.array([r*np.cos(t[-1]), r*np.sin(t[-1])])
    prev = np.array([r*np.cos(t[-4]), r*np.sin(t[-4])])
    ax.add_patch(FancyArrowPatch(prev, end, arrowstyle="-|>", mutation_scale=9,
                                 color=style_kw.get("color", INK), lw=0))


def fig1(out):
    fig = plt.figure(figsize=(7.0, 3.55))
    gs = fig.add_gridspec(2, 2, width_ratios=(1, 1.55), height_ratios=(1, 1), wspace=.05, hspace=.25)
    # (a) node
    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=2.2, color=INK))
    names = ("W", "U", "D")
    for ang, name in zip((180, 60, 300), names):
        a = np.radians(ang)
        c = 1.13*np.array([np.cos(a), np.sin(a)])
        d = np.array([-np.sin(a), np.cos(a)])
        p0, p1 = c - 1.25*d, c + 1.25*d
        ax.plot(*np.c_[p0, p1], color=INK, lw=1.6)
        ax.text(*(1.62*np.array([np.cos(a), np.sin(a)])), name, ha="center", va="center", fontsize=8,
                fontweight="bold")
        for p in (p0, p1):
            ax.plot(*p, "o", ms=3, color=INK)
    arc_arrow(ax, .80, 30, 150, {"color": ORANGE, "lw": 1.4, "ls": "-"})
    arc_arrow(ax, .80, 330, 210, {"color": BLUE, "lw": 1.4, "ls": "--"})
    ax.text(0, .22, "CCW (+)", ha="center", fontsize=6.2, color=ORANGE)
    ax.text(0, -.36, "CW (−)", ha="center", fontsize=6.2, color=BLUE)
    ax.set_xlim(-2.0, 2.0); ax.set_ylim(-1.85, 1.85)
    ax.text(0, -2.15, "Node: six-port microring (3 buses × 2 ends)", ha="center", fontsize=7)
    ax.set_ylim(-2.35, 1.85)
    label(ax, "(a)", .08, .93)
    # (b) edge
    ax = fig.add_subplot(gs[1, 0])
    ax.set_aspect("equal"); ax.axis("off")
    for x0, nm in ((0, "A"), (6.2, "B")):
        ax.add_patch(Circle((x0, 0), 1, fill=False, lw=2.0, color=INK))
        ax.text(x0, 0, nm, ha="center", va="center", fontsize=9, fontweight="bold")
    xa, xb = 1.13, 6.2-1.13
    ax.plot([xa, xa], [-1.3, 1.3], color=INK, lw=1.5)
    ax.plot([xb, xb], [-1.3, 1.3], color=INK, lw=1.5)
    # routing to AMZI
    ax.plot([xa, 2.1, 2.35], [1.3, 1.3, .45], color=INK, lw=1.2)
    ax.plot([xa, 2.1, 2.35], [-1.3, -1.3, -.45], color=INK, lw=1.2)
    ax.plot([3.85, 4.1, xb], [.45, 1.3, 1.3], color=INK, lw=1.2)
    ax.plot([3.85, 4.1, xb], [-.45, -1.3, -1.3], color=INK, lw=1.2)
    for xc in (2.35, 3.55):
        ax.add_patch(Rectangle((xc, -.45), .3, .9, fc="white", ec=INK, lw=1))
    ax.plot([2.65, 3.55], [.35, .35], color=INK, lw=1)
    ax.plot([2.65, 3.55], [-.35, -.35], color=INK, lw=1)
    ax.add_patch(Rectangle((2.85, .27), .5, .16, fc=YELLOW, ec=INK, lw=.6))
    ax.text(3.1, .62, r"$\theta$", ha="center", fontsize=8)
    ax.text(3.1, -1.0, "AMZI", ha="center", fontsize=7)
    ax.text(1.65, 1.5, "CW$_A$ out", fontsize=6, ha="center", color=BLUE)
    ax.text(1.65, -1.72, "CCW$_A$ out", fontsize=6, ha="center", color=ORANGE)
    ax.text(4.6, 1.5, r"$\eta_B$ split", fontsize=6, ha="center")
    ax.set_xlim(-1.2, 7.4); ax.set_ylim(-2.0, 2.0)
    ax.text(3.1, -2.45, "Edge: one AMZI joins a bus of A to a bus of B", ha="center", fontsize=7)
    ax.set_ylim(-2.7, 2.0)
    label(ax, "(b)", .08, .93)
    # (c) mesh
    ax = fig.add_subplot(gs[:, 1])
    ax.set_aspect("equal"); ax.axis("off")
    pos = {n: np.array([x/100., -y/100.]) for n, (x, y) in hm.NODES.items()}
    for k, cell in enumerate(CELLS, 1):
        pts = np.array([pos[n] for n in cell])
        ax.add_patch(Polygon(pts, closed=True, fc="#ececec", ec="none", zorder=0))
        c = pts.mean(0)
        ax.text(*c, f"cell {k}", ha="center", va="center", fontsize=6.5, color=GREY, style="italic")
    for i, (a, b) in enumerate(hm.EDGES, 1):
        pa, pb = pos[a], pos[b]
        cut = (a, b) in CUT or (b, a) in CUT
        ax.plot(*np.c_[pa, pb], color=INK, lw=1.0, ls=(0, (3, 2)) if cut else "-", zorder=1)
        m = (pa + pb)/2
        d = (pb - pa)/np.linalg.norm(pb - pa)
        ang = np.degrees(np.arctan2(d[1], d[0]))
        ax.add_patch(Rectangle(m - np.array([.28, .11]), .56, .22, angle=ang, rotation_point="center",
                               fc="white", ec=INK, lw=.8, zorder=2))
        nrm = np.array([-d[1], d[0]])
        ax.text(*(m + .36*nrm), f"{i}" + ("*" if cut else ""), ha="center", va="center", fontsize=5.8,
                zorder=3)
    for n, p in pos.items():
        ax.add_patch(Circle(p, .5, fc="white", ec=INK, lw=1.3, zorder=4,
                            hatch="////" if n in NONLINEAR_NOMINAL else None))
        ax.text(*p, f"M{n}", ha="center", va="center", fontsize=5.4, zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": .05})
    for i, n in enumerate(hm.INPUT_NODES, 1):
        p = pos[n]
        ax.annotate("", xy=p - [.45, 0], xytext=p - [1.35, 0], arrowprops={"arrowstyle": "-|>", "lw": 1})
        ax.text(*(p - [1.45, 0]), f"In{i}", ha="right", va="center", fontsize=6.5)
    for i, n in enumerate(hm.OUTPUT_NODES, 1):
        p = pos[n]
        if i < 5:
            ax.annotate("", xytext=p + [.45, 0], xy=p + [1.25, 0], arrowprops={"arrowstyle": "-|>", "lw": 1})
            ax.text(*(p + [1.35, 0]), f"Out{i}", ha="left", va="center", fontsize=6.5)
        else:
            ax.annotate("", xytext=p + [0, .45], xy=p + [0, 1.05], arrowprops={"arrowstyle": "-|>", "lw": 1})
            ax.text(*(p + [0, 1.15]), "Monitor", ha="center", va="bottom", fontsize=6.5)
    ax.set_xlim(1.4, 15.6); ax.set_ylim(-14.9, -1.9)
    ax.legend(handles=[
        Line2D([], [], color=INK, lw=1, marker="s", mfc="white", ms=5, label="edge = AMZI (number)"),
        Line2D([], [], color=INK, lw=1, ls=(0, (3, 2)), label="* loop-closing edge, cut in tree control"),
        Patch(fc="white", ec=INK, hatch="/////", label=r"$|\Delta\Phi|>0.1$ FWHM (nominal SOI)"),
    ], loc="upper center", bbox_to_anchor=(.5, 0.02), ncol=2, fontsize=6.0)
    ax.text(8.5, -1.35, "Mesh: 13 nodes, 15 edges, 3 cells; inputs left, coherent readout right",
            ha="center", fontsize=7)
    ax.set_ylim(-14.9, -1.1)
    label(ax, "(c)", .06, .86)
    save(fig, out, "fig1_architecture")


# ----------------------------------------------------------------------------------- Fig. 2
def fig2(out, single):
    fig = plt.figure(figsize=(7.0, 5.3))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 1.05), width_ratios=(1.25, 1, 1), hspace=.62, wspace=.45, bottom=.15, top=.95, left=.07, right=.97)
    # (a) principle
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-.3, 10.3); ax.set_ylim(-2.2, 7.9)
    ax.annotate("", xy=(1.0, 5.6), xytext=(-.2, 5.6), arrowprops={"arrowstyle": "-|>"})
    ax.text(-.2, 6.0, r"$E_{\mathrm{in}}$", fontsize=7)
    ax.add_patch(Rectangle((1.0, 4.4), 2.8, 1.8, fc="white", ec=INK))
    ax.add_patch(Rectangle((1.9, 5.55), 1.0, .3, fc=YELLOW, ec=INK, lw=.6))
    ax.text(2.4, 4.75, r"AMZI, $\theta$", ha="center", fontsize=6.5)
    bus_x = 5.6
    ax.plot([3.8, bus_x, bus_x], [5.9, 5.9, 4.9], color=INK, lw=1.1)
    ax.plot([3.8, 4.6, 4.6, bus_x], [4.7, 4.7, -.4, -.4], color=INK, lw=1.1)
    ax.plot([bus_x, bus_x], [4.9, -.4], color=INK, lw=1.4)
    ax.add_patch(Circle((7.55, 2.25), 1.75, fill=False, lw=1.8, color=INK))
    arc_arrow_xy(ax, (7.55, 2.25), 1.35, 120, 330, BLUE, "-", 2.2)
    arc_arrow_xy(ax, (7.55, 2.25), .95, 300, 100, ORANGE, "--", .9)
    ax.text(7.55, 4.35, "CW 86% (solid)", fontsize=6.3, color=BLUE, ha="center")
    ax.text(8.2, -.15, "CCW 14% (dashed)", fontsize=6.3, color=ORANGE, ha="center", va="top")
    ax.text(5.0, -1.6, r"$\Phi^\pm\propto I^\pm+2I^\mp\ \Rightarrow\ \Delta\Phi\propto-(I^+-I^-)$",
            fontsize=7, ha="center")
    ax.text(5.0, 7.4, r"Principle: $\theta=0.25\pi$, 50 mW", fontsize=7, ha="center")
    label(ax, "(a)", .08, .98)
    # (b) dphi vs theta
    ax = fig.add_subplot(gs[0, 1])
    th = np.asarray(single["theta_sweep"]["theta_over_pi"])
    node_nx = Node(xpm=0.0)
    nx = [node_nx.observables(.05, t*np.pi, -3.5e9)["dphi_mrad"] for t in th]
    ax.plot(th, single["theta_sweep"]["dphi_mrad"], color=ORANGE, ls="-", marker="o", ms=3, markevery=15,
            label="SPM + XPM (factor 2)")
    ax.plot(th, nx, color=BLUE, ls="--", marker="^", ms=3, markevery=15, label="XPM removed")
    ax.axhline(0, color=".8", lw=.6)
    ax.axvline(single["theta_bal_over_pi"], color=GREY, ls=":", lw=.9)
    ax.text(single["theta_bal_over_pi"]+.04, -14.5, r"$\theta_{\mathrm{bal}}$", fontsize=7)
    ax.plot([.25], [single["nominal"]["dphi_mrad"]], "k*", ms=6)
    ax.set(xlabel=r"AMZI phase $\theta/\pi$", ylabel=r"$\Delta\Phi=\Phi^+-\Phi^-$ (mrad)", xlim=(0, 2),
           ylim=(-16, 19))
    ax.legend(loc="upper right", fontsize=6)
    label(ax, "(b)", -.18)
    # (c) measurable powers
    ax = fig.add_subplot(gs[0, 2])
    ts = single["theta_sweep"]
    ax.plot(th, ts["P_outW_over_Pin"], color=GREEN, ls="-", marker="o", ms=3, markevery=15,
            label=r"$P_{\mathrm{outW}}$, 50 mW")
    ax.plot(th, ts["P_outW_over_Pin_linear"], color=GREEN, ls=":", lw=1, label=r"$P_{\mathrm{outW}}$, linear")
    ax.plot(th, ts["P_ref_over_Pin"], color=PINK, ls="-", marker="s", ms=3, markevery=15,
            label=r"$P_{\mathrm{ref}}$, 50 mW")
    ax.plot(th, ts["P_ref_over_Pin_linear"], color=PINK, ls=":", lw=1, label=r"$P_{\mathrm{ref}}$, linear")
    ax.axvline(single["theta_bal_over_pi"], color=GREY, ls=":", lw=.9)
    ax.set(xlabel=r"AMZI phase $\theta/\pi$", ylabel=r"Port power / $P_{\mathrm{in}}$", xlim=(0, 2),
           ylim=(0, .55))
    ax.legend(loc="upper center", ncol=2, fontsize=5.6, columnspacing=.5, handlelength=1.6)
    label(ax, "(c)", -.18)
    # (d) common-mode shift
    ax = fig.add_subplot(gs[1, 0])
    cm = single["common_mode_shift"]
    s = np.asarray(cm["shift_GHz"]); d = np.asarray(cm["dphi_mrad"])
    ax.plot(s, d, color=INK, marker="o", ms=2.5, markevery=10)
    ax.axvspan(-.32, .32, color="#dddddd", lw=0)
    ax.text(0, 8.72, "±0.32 GHz", ha="center", fontsize=6)
    ax.set(xlabel="Common resonance shift (GHz)", ylabel=r"$\Delta\Phi$ (mrad)", ylim=(8.6, 10.0))
    ax.set_title("Single node, fixed AMZI split", fontsize=7)
    label(ax, "(d)", -.18)
    # (e) design map
    ax = fig.add_subplot(gs[1, 1:])
    dm = single_map = DESIGN
    k = np.asarray(dm["kappa"]); l = np.asarray(dm["loss_dB_cm"]); z = np.asarray(dm["dphi_over_fwhm"])
    mesh = ax.pcolormesh(k, l, z, cmap="cividis", shading="gouraud", norm=matplotlib.colors.LogNorm(
        vmin=max(z.min(), 1e-2), vmax=z.max()))
    ax.contour(k, l, z, levels=[.1, .3, 1], colors="white", linewidths=.9,
               linestyles=["--", "-", "-."])
    for lev, ls in ((.1, "--"), (.3, "-"), (1, "-.")):
        j = int(np.argmin(abs(z[-4] - lev)))
        ax.text(k[j]*1.03, l[-4], f"{lev:g}", color="white", fontsize=6.5, fontweight="bold")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.plot([.10], [2.0], "o", mfc="white", mec=INK, ms=6, label="nominal (κ=0.10, 2 dB/cm)")
    ax.plot([.05], [.1], "s", mfc="white", mec=INK, ms=6, label="low coupling (κ=0.05, 0.1 dB/cm)")
    ax.set(xlabel=r"Bus field coupling $\kappa$", ylabel="Propagation loss (dB/cm)")
    fig.colorbar(mesh, ax=ax, label=r"$|\Delta\Phi|$ / cold FWHM (50 mW)", pad=.02)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=6)
    label(ax, "(e)", -.08)
    save(fig, out, "fig2_single_node")


def arc_arrow_xy(ax, c, r, start, stop, color, ls, lw):
    if stop < start:
        stop += 360
    t = np.radians(np.linspace(start, stop, 60))
    x, y = c[0] + r*np.cos(t), c[1] + r*np.sin(t)
    ax.plot(x, y, color=color, ls=ls, lw=lw)
    ax.add_patch(FancyArrowPatch((x[-4], y[-4]), (x[-1], y[-1]), arrowstyle="-|>", mutation_scale=8,
                                 color=color, lw=0))


DESIGN = None


# ----------------------------------------------------------------------------------- Fig. 3
def fig3(out, results):
    coarse = read(results / "cascade_conditions.json")
    refined = read(results / "refined" / "cascade_refined_conditions.json")
    with (results / "edge_derivatives.csv").open(newline="", encoding="utf-8") as f:
        nominal_edges = [r for r in csv.DictReader(f) if r["condition"] == "SOI_nominal"
                         and float(r["requested_step_eta"]) == .00025]
    with (results / "refined" / "refined_edge_derivatives.csv").open(newline="", encoding="utf-8") as f:
        low_edges = [r for r in csv.DictReader(f) if r["condition"] == "SOI_refined_shared_bias"
                     and float(r["requested_step_eta"]) == .00025]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), layout="constrained")
    ax = axes[0, 0]
    nom = coarse["SOI_nominal"]["modes"]
    ratio = np.array([1e-3*np.abs(nom[m]["dPhi_mrad_M1_to_M13"]) / nom[m]["cold_linewidth"]["phase_FWHM_rad"]
                      for m in PATTERNS])
    im = ax.imshow(ratio, cmap="cividis", aspect="auto", vmin=0)
    r, c = np.where(ratio > .10)
    ax.scatter(c, r, s=40, marker="s", facecolors="none", edgecolors="white", lw=1.1)
    ax.set_xticks(np.arange(13), [str(i) for i in range(1, 14)])
    ax.set_yticks(np.arange(4), PATTERNS)
    ax.set(xlabel="Ring M#", ylabel="Input pattern")
    fig.colorbar(im, ax=ax, label=r"$|\Delta\Phi|$ / cold FWHM", pad=.01)
    ax.set_title("Nominal SOI, 79 mW (□: above 0.1)", fontsize=7.5)
    label(ax, "(a)", -.08)
    ax = axes[0, 1]
    series = [("Nominal SOI (κ=0.10, 2 dB/cm)", coarse["SOI_nominal"], BLUE, "o", True),
              ("SOI κ=0.05, 0.1 dB/cm, nominal θ", refined["SOI_refined_nominal"], ORANGE, "^", True),
              ("SOI κ=0.05, 0.1 dB/cm, shared θ", refined["SOI_refined_shared_bias"], GREEN, "s", True),
              ("AlGaAsOI 10 mW, shared θ", refined["AlGaAsOI_refined_shared_bias"], PINK, "D", True)]
    x = np.arange(4)
    for (name, data, color, marker, _), off in zip(series, np.linspace(-.27, .27, 4)):
        vals = [data["modes"][m].get("count_gt_10pct", np.nan) for m in PATTERNS]
        ax.scatter(x+off, vals, color=color, marker=marker, s=26, label=name)
    branch = refined["AlGaAsOI_refined_shared_bias"]
    for audit in branch["initialization_audit"]:
        chosen = branch["modes"][audit["mode"]]["count_gt_10pct"]
        alt = {run["count_gt_10pct"] for run in audit["runs"] if "count_gt_10pct" in run} - {chosen}
        for a in alt:
            ax.scatter(PATTERNS.index(audit["mode"]) + .27, a, marker="D", facecolors="none",
                       edgecolors=PINK, s=26)
    ax.axhline(6.5, color=GREY, ls="--", lw=.8)
    ax.text(3.45, 6.75, "majority", fontsize=6, ha="right", color=GREY)
    ax.set(xticks=x, xticklabels=PATTERNS, xlabel="Input pattern", ylabel="Rings above 0.1 FWHM",
           ylim=(0, 14))
    ax.legend(loc="upper left", fontsize=5.8, handletextpad=.2)
    ax.text(.99, .02, "open ◇: alternative root", transform=ax.transAxes, fontsize=5.8, ha="right")
    label(ax, "(b)", -.08)
    ax = axes[1, 0]
    cols = ("direct_edge_B_relocked", "clamp_A_relock_other_12")
    for m, color, marker in zip(PATTERNS, (BLUE, ORANGE, GREEN, PINK), ("o", "^", "s", "D")):
        v = np.array([[float(r[k]) for k in cols] for r in nominal_edges if r["mode"] == m and all(r[k] for k in cols)])
        ax.scatter(*v.T, marker=marker, color=color, s=14, alpha=.8, lw=0, label=m)
    ax.plot([-.8, .8], [-.8, .8], ls="--", color=GREY, lw=.8)
    ax.set_xscale("symlog", linthresh=.01); ax.set_yscale("symlog", linthresh=.01)
    ax.set(xlim=(-.85, .85), ylim=(-.85, .85), xlabel=r"Local response $d\eta_B/d\eta_A$",
           ylabel=r"Closed-network $d\eta_B/d\eta_A$")
    ax.legend(loc="upper left", ncol=2, fontsize=6, title="pattern", title_fontsize=6)
    ax.set_title("Nominal SOI: 30 directed edges × 4 patterns", fontsize=7.5)
    label(ax, "(c)", -.08)
    ax = axes[1, 1]
    for rows, color, ls, name in ((nominal_edges, BLUE, "-", "nominal SOI"),
                                  (low_edges, GREEN, "--", "SOI κ=0.05, shared θ")):
        for col, lw, suffix in (("direct_edge_B_relocked", 1.4, "local"), ("clamp_A_relock_other_12", .8, "closed")):
            v = np.sort(np.abs([float(r[col]) for r in rows if r[col]]))
            ax.step(v, np.arange(1, len(v)+1)/len(v), where="post", color=color, ls=ls, lw=lw,
                    label=f"{name}, {suffix} (median {np.median(v):.3f})")
    ax.set_xscale("log")
    ax.set(xlabel=r"$|d\eta_B/d\eta_A|$ per edge", ylabel="Cumulative fraction", xlim=(1e-7, 10))
    ax.axvline(1, color=GREY, lw=.7, ls=":")
    ax.legend(loc="upper left", fontsize=5.4, handlelength=1.8)
    label(ax, "(d)", -.08)
    save(fig, out, "fig3_cascade")


# ----------------------------------------------------------------------------------- Fig. 4
def fig4(out, results):
    r2 = results / "round-2"
    example = read(results / "round-3-soi-example" / "soi_example_sweep.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), layout="constrained")
    ax = axes[0, 0]
    xor = example["full/xor"]
    p = np.asarray(xor["power_grid_mW"])
    up, dn = np.asarray(xor["Out2_up_re_sqrtW"])*1e3, np.asarray(xor["Out2_down_re_sqrtW"])*1e3
    for j, (m, marker) in enumerate(zip(PATTERNS, ("o", "^", "s", "D"))):
        ax.plot(p, up[:, j], color=BLUE, lw=1.1, marker=marker, ms=3, markevery=25)
        ax.plot(p, dn[:, j], color=ORANGE, lw=1.1, ls="--")
        ax.text(p[-1]+1, up[-1, j], m, fontsize=6, va="center")
    ax.axvline(79, color=GREY, ls=":", lw=.9)
    ax.set(xlabel="Total input power (mW)", ylabel=r"Re$(E_{\mathrm{Out2}})$ ($10^{-3}\sqrt{\mathrm{W}}$)",
           xlim=(0, 128))
    ax.legend(handles=[Line2D([], [], color=BLUE, label="up sweep"),
                       Line2D([], [], color=ORANGE, ls="--", label="down sweep")], loc="lower left")
    ax.set_title("  Nominal SOI XOR example: all points settle, no hysteresis", fontsize=7)
    label(ax, "(a)", -.08)
    for ax, key, title, work in ((axes[0, 1], "soi_110", "SOI κ=0.05, pattern 110", 79),
                                 (axes[1, 0], "algaas_00", "AlGaAsOI κ=0.05, pattern 00", 10)):
        sw = read(r2 / f"{key}_sweep_fine.json")
        for direction, color, ls in (("up", BLUE, "-"), ("down", ORANGE, "--")):
            rows = sw[direction]
            pw = np.array([r["power_mW"] for r in rows]); y = 1e3*np.array([r["Out2_sqrt_W"][0] for r in rows])
            ok = np.array([r["converged"] for r in rows])
            ax.plot(pw, np.where(ok, y, np.nan), color=color, ls=ls, lw=1.2)
            ax.scatter(pw[~ok], y[~ok], marker="x", s=9, color=color, lw=.6)
        ax.axvline(work, color=GREY, ls=":", lw=.9)
        if key == "soi_110":
            ax.axvspan(60.4, 63.6, fc="none", ec=GREY, hatch="////", lw=0)
            ax.annotate("bistable 60.4–63.6 mW;\nHopf at 63.6 mW (up branch)", xy=(63.6, -2.0),
                        xytext=(80, 6.2), fontsize=6, arrowprops={"arrowstyle": "->", "lw": .6})
        else:
            ax.axvspan(.45, 3.1, fc="none", ec=GREY, hatch="\\\\\\\\", lw=0)
            ax.text(3.3, 3.2, "self-pulsing band\n0.45–3.1 mW", fontsize=6)
            ax.text(11, -2.5, "up = down for 3.1–15 mW\n(no hysteresis)", fontsize=6)
        ax.set(xlabel="Total input power (mW)", ylabel=r"Re$(E_{\mathrm{Out2}})$ ($10^{-3}\sqrt{\mathrm{W}}$)")
        ax.set_title(title + " (× = not settled)", fontsize=7)
    label(axes[0, 1], "(b)", -.08); label(axes[1, 0], "(c)", -.08)
    ax = axes[1, 1]
    for key, color, ls, name in (("algaas_00", BLUE, "-", "AlGaAsOI 00, 10 mW (settles)"),
                                 ("soi_110", ORANGE, "--", "SOI 110, 79 mW, κ=0.05 (oscillates)")):
        tr = np.loadtxt(r2 / f"{key}_work_2ps.csv", delimiter=",")
        ax.plot(tr[:, 0]/1e3, tr[:, 2]*1e3, color=color, ls=ls, lw=.9, label=name)
    ax.axvline(1.6, color=GREY, ls=":", lw=.8)
    ax.set(xlabel="Time from zero input (ns)", ylabel=r"Re$(E_{\mathrm{Out2}})$ ($10^{-3}\sqrt{\mathrm{W}}$)")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("Zero-start power ramp (1.6 ns), 2 ps step", fontsize=7)
    label(ax, "(d)", -.08)
    save(fig, out, "fig4_stability")


# ----------------------------------------------------------------------------------- Fig. 5
def fig5(out, results):
    meta = read(results / "fit-round-1" / "heldout_results.json")
    tcmt = read(results / "round-3-soi-example" / "soi_example_heldout.json")
    patt = read(results / "round-3-soi-example" / "soi_example_patterns.json")
    cov = read(results / "round-2" / "coverage_summary.json")["groups"]
    det = read(results / "round-2" / "detuning.json")["tasks"]
    fig = plt.figure(figsize=(7.0, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=(1.25, 1, 1))
    ax = fig.add_subplot(gs[0, :])
    xpos = 0
    ticks, names = [], []
    for task, title in (("xor", "XOR"), ("xnor", "XNOR"), ("parity3", "3-bit parity")):
        m = meta[f"full/{task}"]
        scores = np.asarray(patt[f"full/{task}"]["8ps"]["scores_sqrtW"])*1e3
        thr = m["threshold_sqrt_W"]*1e3
        labs = m["labels"]
        n = len(scores)
        xs = xpos + np.arange(n)
        for x, s, lab, pn in zip(xs, scores, labs, m["pattern_names"]):
            ax.bar(x, s, width=.75, color=ORANGE if lab else "white", ec=INK, lw=.7,
                   hatch=None if lab else "////")
            ticks.append(x); names.append(pn)
        ax.plot([xs[0]-.45, xs[-1]+.45], [thr, thr], color=INK, ls="--", lw=.9)
        ax.text(xs.mean(), 50, title, ha="center", fontsize=7.5, fontweight="bold")
        xpos += n + 1.2
    ax.axhline(0, color=INK, lw=.5)
    ax.set_xticks(ticks, names, fontsize=6.5)
    ax.set(ylabel=r"Re$(E_{\mathrm{Out2}})$ ($10^{-3}\sqrt{\mathrm{W}}$)", ylim=(-10, 70))
    ax.legend(handles=[Patch(fc=ORANGE, ec=INK, label="label 1"),
                       Patch(fc="white", ec=INK, hatch="////", label="label 0"),
                       Line2D([], [], color=INK, ls="--", label="trained threshold")],
              loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.0))
    ax.set_title("SOI, 79 mW, one fixed readout; only the 15 AMZI phases and one threshold change "
                 "between tasks (zero-start TCMT)", fontsize=7)
    label(ax, "(a)", -.03)
    # (b) accuracy table
    ax = fig.add_subplot(gs[1, 0])
    rows = [("Full Kerr", "full"), ("Tree Kerr", "tree"), ("Linear", "linear"), ("Fixed random θ", "fixed_random")]
    tasks = ("xor", "xnor", "parity3")
    ax.axis("off")
    cell = [[f"{(tcmt.get(f'{v}/{t}', {}).get('correct_and_converged') if f'{v}/{t}' in tcmt else meta[f'{v}/{t}']['test_correct'])}/512"
             for t in tasks] for _, v in rows]
    tab = ax.table(cellText=cell, rowLabels=[r[0] for r in rows], colLabels=["XOR", "XNOR", "Parity-3"],
                   loc="center", cellLoc="center")
    tab.auto_set_font_size(False); tab.set_fontsize(6.8); tab.scale(1, 1.35)
    ax.set_title("Held-out accuracy, SOI 79 mW\n(random θ: static model only)", fontsize=7)
    label(ax, "(b)", .02, .98)
    # (c) coverage
    ax = fig.add_subplot(gs[1, 1])
    fams = (("full", "Full Kerr", ORANGE, None), ("tree", "Tree Kerr", GREEN, "...."),
            ("linear_full", "Full linear", "white", "////"), ("linear_tree", "Tree linear", "white", "\\\\\\\\"),
            ("spm_only", "SPM only", BLUE, "xx"), ("xpm_only", "XPM only", PINK, "--"))
    w = .13
    for i, (f, name, color, hatch) in enumerate(fams):
        vals = [cov[f"2/{f}"]["qualified"]/16*100, cov[f"3/{f}"]["qualified"]/40*100 if f in ("full", "tree", "linear_full", "linear_tree") else np.nan]
        bars = ax.bar(np.arange(2) + (i-2.5)*w, vals, w, color=color, ec=INK, lw=.6, hatch=hatch, label=name)
        for b, v, d in zip(bars, vals, (16, 40)):
            if np.isfinite(v):
                ax.text(b.get_x()+w/2, v+1.5, f"{round(v*d/100)}", ha="center", fontsize=5, rotation=90)
    ax.set_xticks([0, 1], ["2-input (/16)", "3-input (/40)"])
    ax.set(ylabel="Functions verified ≥95% (%)", ylim=(0, 150))
    ax.legend(fontsize=5.2, ncol=2, loc="upper center", handlelength=1.2, columnspacing=.5)
    ax.set_title("AlGaAsOI, 10 mW,\nzero-start TCMT", fontsize=7)
    label(ax, "(c)", -.12)
    # (d) detuning
    ax = fig.add_subplot(gs[1, 2])
    for key, name, color, marker, ls in (("2_tree", "tree XOR", GREEN, "o", "-"), ("2", "full XOR", ORANGE, "^", "--"),
                                         ("3_tree", "tree parity", BLUE, "s", ":")):
        rows_ = [r for k, r in det[key]["rows"].items() if k == "zero" or k.startswith("common")]
        rows_.sort(key=lambda r: r["shift_GHz"][0])
        x = np.array([r["shift_GHz"][0] for r in rows_]); y = np.array([100*r["accuracy"] for r in rows_])
        un = np.array([r["unresolved"] > 0 for r in rows_])
        ax.plot(x, y, color=color, ls=ls, lw=.9)
        ax.scatter(x[~un], y[~un], color=color, marker=marker, s=16, label=name)
        ax.scatter(x[un], y[un], color=color, marker="x", s=18)
    ax.axhline(95, color=GREY, ls=":", lw=.8)
    ax.set(xlabel="Common shift (GHz)", ylabel="Held-out accuracy (%)", ylim=(-3, 105))
    ax.legend(fontsize=5.8, loc="lower left")
    ax.set_title("AlGaAsOI, frozen θ\n(× = some samples unsettled)", fontsize=7)
    label(ax, "(d)", -.12)
    save(fig, out, "fig5_computing_example")


def main():
    global DESIGN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT.parent / "trainable-mesh-results")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "oe_figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    ref = read(ROOT / "data" / "reference" / "oe_single_node_and_ablations.json")
    DESIGN = ref["design_map"]
    fig1(args.out)
    fig2(args.out, ref["single_node"])
    fig3(args.out, args.results)
    fig4(args.out, args.results)
    fig5(args.out, args.results)


if __name__ == "__main__":
    main()
