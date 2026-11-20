"""Overlay the generated values on Figures 12 and 24 of the article PDF.

For each figure: left, the figure as published; right, the same figure with
  - every dot that replay.py reproduces circled in red,
  - the generated value drawn as a black + at the dot's own x position and the y position of the
    generated value (converted with the same axis calibration as extract_figure_points.py),
  - dots that are not reproduced circled in grey (none, when everything matches),
  - each reproduced group labelled with its stream positions and constants.
Writes overlays/figure_12_overlay.png, overlays/figure_24_overlay.png and one close-up of each
(overlays/figure_12_zoom_ph_month1.png, overlays/figure_24_zoom_ph_g1.png).
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""

import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41598-025-30196-x.pdf"
DOTS = HERE / "Scientific-Reports-2025-PMC12774903-10.1038--s41598-025-30196-x-residual-and-beeswarm-dots.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
RED = "#d62728"
PAGE = {"Figure 12": 18, "Figure 24": 29}
CROP = {"Figure 12": (92, 40, 562, 414), "Figure 24": (60, 30, 562, 342)}   # x0, y0, x1, y1 in pt
SIGMA = {"pH": 5, "TDS": 7, "EC": 9, "Na+": 6}
TOP12 = {"pH": 140, "TDS": 140, "EC": 240, "Na+": 190}
MEAN24 = {"pH": [6.32, 6.28, 6.31, 6.32], "TDS": [2467.85, 2271.80, 2141.56, 1963.78],
          "EC": [4.31, 3.58, 3.39, 2.93], "Na+": [120, 110, 100, 90]}
SD24 = {"pH": [0.09, 0.12, 0.11, 0.15], "TDS": [129.74, 129.30, 116.52, 211.67],
        "EC": [0.85, 0.51, 0.25, 0.29], "Na+": [15, 12, 10, 11]}
PANEL_ORDER = ["pH", "TDS", "EC", "Na+"]
TITLE = {"Figure 12": "NumPy np.random.seed(42): normal, randint, uniform",
         "Figure 24": "NumPy np.random.seed(42); normal(Table 9 mean, SD)"}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    """Every plotted dot with its generated counterpart and the y position (pt) of that generated value."""
    cmp_ = {(r["figure"], r["panel"], r["group"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    ticks = {}
    for r in csv.DictReader(open(HERE / "axes.csv")):
        if r["kind"] in ("tick", "grid line"):
            ticks.setdefault((r["figure"], r["panel"]), []).append((float(r["y_pt"]), float(r["label"])))
    slope = {k: np.polyfit(*zip(*v), 1)[0] for k, v in ticks.items()}      # value per pt
    dots = []
    for r in csv.DictReader(open(DOTS)):
        c = cmp_.get((r["figure"], r["panel"], r["group"], r["dot"]))
        d = {"figure": r["figure"], "panel": r["panel"], "group": r["group"], "x": float(r["x_pt"]), "y": float(r["y_pt"]),
             "ok": c is not None and abs(float(c["diff"])) <= 0.01 * abs(slope[(r["figure"], r["panel"])]),
             "diff": float(c["diff"]) if c else None, "y_gen": None}
        if c is not None:
            d["y_gen"] = d["y"] + (float(c["generated"]) - float(c["published"])) / slope[(r["figure"], r["panel"])]
            d["pos"] = int(c["stream_position"])
        dots.append(d)
    return dots


def labels(fig, dots, ax):
    """One small label per reproduced group, placed above its panel (Figure 12) or station (Figure 24)."""
    rows = [d for d in dots if d["figure"] == fig and d["ok"]]
    if fig == "Figure 12":
        for i, p in enumerate(PANEL_ORDER):
            pos = [d["pos"] for d in rows if d["panel"] == p]
            xs = [d["x"] for d in rows if d["panel"] == p]
            ys = [d["y"] for d in rows if d["panel"] == p]
            txt = f"{p}: draws {min(pos)}-{max(pos)}\nsd {SIGMA[p]}, top {TOP12[p]}"
            ax.annotate(txt, (min(xs) - 8, min(ys) - 14), ha="left", va="bottom", fontsize=5, color=RED,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.95))
    else:
        for p in PANEL_ORDER:
            for g in range(4):
                sel = [d for d in rows if d["panel"] == p and d["group"] == f"G{g + 1}"]
                if not sel:
                    continue
                m, s = MEAN24[p][g], SD24[p][g]
                txt = f"{p} G{g + 1}: z {min(d['pos'] for d in sel)}-{max(d['pos'] for d in sel)}\n{m:g} + {s:g} z"
                top = min(d["y"] for d in rows if d["panel"] == p)
                ax.annotate(txt, (np.mean([d["x"] for d in sel]), top - 4), ha="center", va="bottom", fontsize=4.6,
                            color=RED, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=RED, lw=0.35, alpha=0.95))


def overlay(doc, dots, fig):
    f = [d for d in dots if d["figure"] == fig]
    n_ok = sum(d["ok"] for d in f)
    page = doc[PAGE[fig] - 1]
    clip = fitz.Rect(*CROP[fig])
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    w_in = 7.5 * clip.width / max(clip.width, clip.height) + 0.4
    h_in = 7.5 * clip.height / max(clip.width, clip.height) + 0.9
    fg, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=200)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title(f"{fig} as published", fontsize=11)
    axes[1].set_title(f"{fig}: {n_ok} of {len(f)} dots reproduced by {TITLE[fig]}", fontsize=8.5)
    ok = [d for d in f if d["ok"]]
    bad = [d for d in f if not d["ok"]]
    size = 14 if fig == "Figure 12" else 5
    ax = axes[1]
    ax.scatter([d["x"] for d in bad], [d["y"] for d in bad], s=size * 1.3, facecolors="none", edgecolors="0.55", linewidths=0.5)
    ax.scatter([d["x"] for d in ok], [d["y"] for d in ok], s=size, facecolors="none", edgecolors=RED, linewidths=0.35)
    ax.scatter([d["x"] for d in ok], [d["y_gen"] for d in ok], s=size * 0.5, marker="+", color="black", linewidths=0.3)
    labels(fig, dots, ax)
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced")]
    fg.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    worst = max(abs(d["diff"]) for d in ok)
    unit = {"Figure 12": "axis units (residual)", "Figure 24": "axis units of each panel"}[fig]
    fg.text(0.5, 0.045, f"largest |published - generated| in this figure: {worst:.4f} {unit}", ha="center", fontsize=7.5, color="0.3")
    fg.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)
    fg.savefig(OUT / f"figure_{fig.split()[1]}_overlay.png")
    plt.close(fg)


def zoom(doc, dots, fig, panel, group, rect, name, title):
    sel = [d for d in dots if d["figure"] == fig and d["panel"] == panel and d["group"] == group and d["ok"]]
    page = doc[PAGE[fig] - 1]
    zc = fitz.Rect(*rect)
    img = render(page, zc)
    inside = [d for d in sel if zc.x0 <= d["x"] <= zc.x1 and zc.y0 <= d["y"] <= zc.y1]
    fz, axz = plt.subplots(figsize=(4.2, 4.2 * zc.height / zc.width + 0.6), dpi=250)
    axz.imshow(img, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter([d["x"] for d in inside], [d["y"] for d in inside], s=60, facecolors="none", edgecolors=RED, linewidths=0.5)
    axz.scatter([d["x"] for d in inside], [d["y_gen"] for d in inside], s=30, marker="+", color="black", linewidths=0.5)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title(title + f"\n{len(inside)} dots in view; red ring = published dot, black + = generated value", fontsize=6.5)
    fz.tight_layout()
    fz.savefig(OUT / name)
    plt.close(fz)


def main():
    OUT.mkdir(exist_ok=True)
    dots = load()
    doc = fitz.open(PDF)
    for fig in ("Figure 12", "Figure 24"):
        overlay(doc, dots, fig)
    # close-ups: one Figure 12 column (pH, month 1) and the upper part of the pH G1 swarm of Figure 24
    c = [d for d in dots if d["figure"] == "Figure 12" and d["panel"] == "pH" and d["group"] == "month 1"]
    x0 = np.mean([d["x"] for d in c])
    zoom(doc, dots, "Figure 12", "pH", "month 1", (x0 - 9, 62, x0 + 9, 128), "figure_12_zoom_ph_month1.png",
         "Figure 12, pH month 1, upper 50 dots (median + 10 up to 140)")
    g = [d for d in dots if d["figure"] == "Figure 24" and d["panel"] == "pH" and d["group"] == "G1"]
    ymin = min(d["y"] for d in g)
    xg = np.mean([d["x"] for d in g])
    zoom(doc, dots, "Figure 24", "pH", "G1", (xg - 16, ymin - 3, xg + 16, ymin + 30), "figure_24_zoom_ph_g1.png",
         "Figure 24, pH G1 swarm, top 30 pt (6.32 + 0.09 z)")
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
