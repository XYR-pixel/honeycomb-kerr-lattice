"""Assemble the supplied artwork for Figure 1 and Supplement Figure S3."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ARTWORK = ROOT / "data" / "artwork"
OUT = ROOT / "build" / "figures"


def draw_panel(fig, source, x, width, bottom, label=None, border=False):
    pixels = plt.imread(ARTWORK / (source + ".png"))
    ratio = (pixels.shape[0] / pixels.shape[1]) * (fig.get_figwidth() / fig.get_figheight())
    top = bottom + width * ratio
    ax = fig.add_axes((x, bottom, width, top - bottom))
    ax.imshow(pixels, interpolation="none")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(border)
        spine.set_color("0.8")
    if label:
        fig.text(x, top + 0.012, label, fontsize=8, weight="bold", va="bottom")


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved build/figures/{name}.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9, 4.3))
    draw_panel(fig, "architecture_panels_abc", 0.015, 0.60, 0.04)
    draw_panel(fig, "three_cell_topology", 0.63, 0.36, 0.04, "(d)")
    save(fig, "fig1_architecture")

    fig = plt.figure(figsize=(10.5, 4.6))
    draw_panel(fig, "three_cell_topology", 0.015, 0.47, 0.07,
               "(a) Three-cell honeycomb topology (13 MRRs, 15 AMZIs)")
    draw_panel(fig, "circuit_schematic", 0.51, 0.47, 0.07,
               "(b) Photonic circuit co-simulation schematic", border=True)
    save(fig, "fig_S3")


if __name__ == "__main__":
    main()
