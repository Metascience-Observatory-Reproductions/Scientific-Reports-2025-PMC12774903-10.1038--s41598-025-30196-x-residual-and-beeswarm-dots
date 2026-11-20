"""Regenerate the dots of Figures 12 and 24 with NumPy only and compare them with the PDF.

One program, one seed: np.random.seed(42), then in this order
  1. 9,600 standard normal draws (48 box-plot samples of 200; the first 2,000 are also Figure 24's z)
  2. 48 integers (the lowest outlier of each box of Figure 12, panel by panel)
  3. 4,800 uniform draws (the outlier dots of Figure 12: 50 below and 50 above each box)

Needs: the published values `<name>.csv` and `axes.csv` (written by extract_figure_points.py).
Writes compare.csv (published, generated, diff per dot; diff = published - generated).
Exits non-zero unless every plotted dot is reproduced to within TOL_PT points of the page
(0.01 pt, about 1/200 of a dot's width; the PDF stores positions to about 0.001 pt).
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Scientific-Reports-2025-PMC12774903-10.1038--s41598-025-30196-x-residual-and-beeswarm-dots.csv"
AXES = HERE / "axes.csv"
TOL_PT = 0.01
PANELS = ["pH", "TDS", "EC", "Na+"]

# Figure 12: sd of each box's 200 normal values, upper end of the upper outliers
SIGMA = {"pH": 5, "TDS": 7, "EC": 9, "Na+": 6}
UPPER = {"pH": 140, "TDS": 140, "EC": 240, "Na+": 190}
# Figure 24: mean and sd of stations G1-G4 (normal(mean, sd, 500) each; the same z for all four panels).
# These are the Mean and SD rows of Table 9 of the paper, as printed.
MEAN24 = {"pH": [6.32, 6.28, 6.31, 6.32], "TDS": [2467.85, 2271.80, 2141.56, 1963.78],
          "EC": [4.31, 3.58, 3.39, 2.93], "Na+": [120, 110, 100, 90]}
SD24 = {"pH": [0.09, 0.12, 0.11, 0.15], "TDS": [129.74, 129.30, 116.52, 211.67],
        "EC": [0.85, 0.51, 0.25, 0.29], "Na+": [15, 12, 10, 11]}


def stream():
    rs = np.random.RandomState(42)
    z = rs.standard_normal(9600)
    low = np.concatenate([rs.randint(-140, -95, 12), rs.randint(-140, -95, 12),
                          rs.randint(-225, -165, 12), rs.randint(-185, -135, 12)])
    u = rs.random_sample(4800)
    return z, low, u


def generate_fig12(z, low, u):
    """(panel, month) -> 100 values: 50 uniform(low, median - 10), then 50 uniform(median + 10, top)."""
    out = {}
    for k in range(48):
        p = PANELS[k // 12]
        med = np.median(SIGMA[p] * z[200 * k:200 * k + 200])
        v = u[100 * k:100 * k + 100]
        lower = low[k] + (med - 10 - low[k]) * v[:50]
        upper = (med + 10) + (UPPER[p] - (med + 10)) * v[50:]
        out[(p, k % 12 + 1)] = (np.concatenate([lower, upper]), 12216 + 100 * k + np.arange(100))
    return out


def generate_fig24(z, p):
    """All 2,000 draws of a panel: station g = mean + sd * z[500 g: 500 g + 500]; returns values and z index."""
    v = np.concatenate([MEAN24[p][g] + SD24[p][g] * z[500 * g:500 * g + 500] for g in range(4)])
    return v, np.arange(2000)


def calibration():
    """Per (figure, panel): |value per pt| from the tick marks, and the plot-area limits (values)."""
    ticks, lim = {}, {}
    for r in csv.DictReader(open(AXES)):
        key = (r["figure"], r["panel"])
        if r["kind"] in ("tick", "grid line"):
            ticks.setdefault(key, []).append((float(r["y_pt"]), float(r["label"])))
        else:
            lim.setdefault(key, []).append(float(r["label"]))
    slope = {k: abs(np.polyfit(*zip(*v), 1)[0]) for k, v in ticks.items()}
    return slope, {k: (min(v), max(v)) for k, v in lim.items()}


def main():
    pub = list(csv.DictReader(open(POINTS)))
    slope, lim = calibration()
    z, low, u = stream()
    rows, n12, n24, bad = [], 0, 0, 0
    worst = {"Figure 12": 0.0, "Figure 24": 0.0}

    def add(r, gen, draw, group=None):
        nonlocal bad
        s = slope[(r["figure"], r["panel"])]
        pv = float(r["value"])
        d = pv - gen
        ok = abs(d) <= TOL_PT * s
        bad += not ok
        worst[r["figure"]] = max(worst[r["figure"]], abs(d) / s)
        rows.append({"figure": r["figure"], "panel": r["panel"], "group": group or r["group"], "dot": r["dot"],
                     "stream_position": draw, "published": repr(pv), "generated": repr(float(gen)),
                     "diff": "0" if d == 0 else f"{d:.2e}"})
        return ok

    # Figure 12: every dot, matched by its month and its place inside the month's 100 dots
    g12 = generate_fig12(z, low, u)
    for r in (r for r in pub if r["figure"] == "Figure 12"):
        month = int(r["group"].split()[1])
        vals, pos = g12[(r["panel"], month)]
        k = int(r["dot"]) - 1
        n12 += add(r, vals[k], int(pos[k]))
    # Figure 24: the dots are the 2,000 draws of a panel in order, minus the draws that fall outside
    # the plot area (they are not drawn)
    not_drawn = {}
    for p in PANELS:
        v, idx = generate_fig24(z, p)
        lo, hi = lim[("Figure 24", p)]
        inside = (v >= lo) & (v <= hi)
        not_drawn[p] = [int(i) for i in idx[~inside]]
        dots = sorted((r for r in pub if r["figure"] == "Figure 24" and r["panel"] == p), key=lambda r: int(r["draw_order"]))
        if len(dots) != int(inside.sum()):
            print(f"Figure 24 {p}: {len(dots)} dots drawn but {int(inside.sum())} generated values lie inside the plot area")
            bad += abs(len(dots) - int(inside.sum()))
            continue
        for r, gv, i in zip(dots, v[inside], idx[inside]):
            station = f"G{int(i) // 500 + 1}"
            ok = add(r, gv, int(i), group=station)
            if station != r["group"]:
                print(f"Figure 24 {p}: dot at draw {int(i)} sits in the x position of {r['group']}, not {station}")
                bad += 1
                ok = False
            n24 += ok
    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Figure 12: {n12} of {sum(r['figure'] == 'Figure 12' for r in pub)} dots reproduced; "
          f"largest |published - generated| {worst['Figure 12']:.4f} pt")
    print(f"Figure 24: {n24} of {sum(r['figure'] == 'Figure 24' for r in pub)} dots reproduced; "
          f"largest |published - generated| {worst['Figure 24']:.4f} pt")
    print("Figure 24 draws not drawn (outside the plot area):", {p: v for p, v in not_drawn.items()})
    total = len(pub)
    print(f"{n12 + n24} of {total} plotted dots reproduced within {TOL_PT} pt "
          f"(Figure 12: {n12}, Figure 24: {n24})")
    sys.exit(1 if bad or n12 + n24 != total else 0)


if __name__ == "__main__":
    main()
