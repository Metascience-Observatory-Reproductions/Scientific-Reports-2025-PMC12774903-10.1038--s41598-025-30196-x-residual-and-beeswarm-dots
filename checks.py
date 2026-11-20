"""Consistency checks on the values plotted in Figures 12 and 24 and on what the paper says about them.

Reads the published values (the CSV written by extract_figure_points.py), compare.csv (written by
replay.py) and fig12_boxes.csv; uses replay.py's stream() only to rebuild the generated numbers.
Run:  python checks.py
"""

import csv
from pathlib import Path

import numpy as np

from replay import MEAN24, PANELS, SD24, SIGMA, UPPER, generate_fig24, stream

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Scientific-Reports-2025-PMC12774903-10.1038--s41598-025-30196-x-residual-and-beeswarm-dots.csv"

# Table 9 of the paper (Characteristic statistics for selected WQI parameters across groups), as printed.
# Rows Mean, Median, Maximum, Minimum, SD; columns per station G1..G4.
TABLE9 = {
    "pH": {"Mean": [6.32, 6.28, 6.31, 6.32], "Median": [6.35, 6.30, 6.35, 6.37], "Maximum": [6.49, 6.48, 6.47, 6.62],
           "Minimum": [6.10, 6.02, 6.02, 6.10], "SD": [0.09, 0.12, 0.11, 0.15]},
    "TDS": {"Mean": [2467.85, 2271.80, 2141.56, 1963.78], "Median": [2445.20, 2238.60, 2110.75, 2005.00],
            "Maximum": [2753, 2531, 2412, 2294], "Minimum": [2210, 2050, 1891, 1375],
            "SD": [129.74, 129.30, 116.52, 211.67]},
    "EC": {"Mean": [4.31, 3.58, 3.39, 2.93], "Median": [4.08, 3.28, 3.28, 3.11], "Maximum": [5.89, 4.92, 3.89, 3.25],
           "Minimum": [3.21, 3.04, 3.03, 2.04], "SD": [0.85, 0.51, 0.25, 0.29]},
    "Na+": {"Mean": [120, 110, 100, 90], "Median": [118, 108, 98, 88], "Maximum": [150, 130, 120, 110],
            "Minimum": [95, 95, 85, 70], "SD": [15, 12, 10, 11]},
}


def section(n, title):
    print(f"\n[{n}] {title}")


def main():
    z, low, u = stream()
    pub = list(csv.DictReader(open(POINTS)))
    cmp_ = list(csv.DictReader(open(HERE / "compare.csv")))

    section(1, "Figure 24 constants are the Mean and SD rows of Table 9")
    same = all(MEAN24[p] == TABLE9[p]["Mean"] and SD24[p] == TABLE9[p]["SD"] for p in PANELS)
    print(f"  mean and sd used by replay.py equal Table 9's printed Mean and SD in all 16 station x parameter cells: {same}")

    section(2, "Table 9 Median, Maximum, Minimum vs the 500 generated values of each station")
    print("  parameter station | Table 9 median max min | generated (500 draws) median max min | plotted (drawn dots) max min")
    drawn = {}
    for r in pub:
        if r["figure"] == "Figure 24":
            drawn.setdefault((r["panel"], r["group"]), []).append(float(r["value"]))
    n_inside = 0
    for p in PANELS:
        v, _ = generate_fig24(z, p)
        for g in range(4):
            s = v[500 * g:500 * g + 500]
            t = TABLE9[p]
            d = drawn[(p, f"G{g + 1}")]
            inside = t["Minimum"][g] <= s.min() and s.max() <= t["Maximum"][g]
            n_inside += inside
            print(f"  {p:4s} G{g + 1} | {t['Median'][g]:>8g} {t['Maximum'][g]:>8g} {t['Minimum'][g]:>8g} | "
                  f"{np.median(s):>9.4g} {s.max():>9.4g} {s.min():>9.4g} | {max(d):>9.4g} {min(d):>9.4g}")
    print(f"  stations whose generated range lies inside Table 9's [Minimum, Maximum]: {n_inside} of 16")

    section(3, "What the text says about ranges, against the plotted and generated values")
    allpH = np.concatenate([generate_fig24(z, 'pH')[0]])
    pH_drawn = [float(r["value"]) for r in pub if r["figure"] == "Figure 24" and r["panel"] == "pH"]
    print(f"  text: 'pH levels ranged from 6.05 to 6.80'; generated pH draws (all 2000): {allpH.min():.2f} to {allpH.max():.2f}; "
          f"drawn pH dots: {min(pH_drawn):.2f} to {max(pH_drawn):.2f}")
    print("  text: 'Average values ranged from 6.27-6.36 for pH, 1902-2503 mg/L for TDS, 3.41-7.52 for EC, and 38.72-52.18 mg/L for Na'")
    for p in PANELS:
        m = TABLE9[p]["Mean"]
        d = [np.mean(drawn[(p, f"G{g + 1}")]) for g in range(4)]
        print(f"  {p:4s} Table 9 means {min(m):g}-{max(m):g}; plotted station means {min(d):.4g}-{max(d):.4g}")

    section(4, "The same 2,000 normal draws are used in all four Figure 24 panels")
    # published values only: for one station, the dot of draw i in one panel against the dot of draw i in another
    byidx = {}
    for r in cmp_:
        if r["figure"] == "Figure 24":
            byidx.setdefault((int(r["stream_position"]), r["panel"]), float(r["published"]))
    print("  Pearson r of the published values of the same draw index in two panels, within a station "
          "(pH vs TDS / EC / Na+, EC vs Na+):")
    for g in range(4):
        out = []
        for a_, b_ in (("pH", "TDS"), ("pH", "EC"), ("pH", "Na+"), ("EC", "Na+")):
            ks = [k for k in range(500 * g, 500 * g + 500) if (k, a_) in byidx and (k, b_) in byidx]
            out.append(f"{a_}/{b_} {np.corrcoef([byidx[(k, a_)] for k in ks], [byidx[(k, b_)] for k in ks])[0, 1]:.6f}")
        print(f"  G{g + 1}: " + ", ".join(out))
    print(f"  draws plotted in all four panels: {sum(all((k, p) in byidx for p in PANELS) for k in range(2000))} of 2000")

    section(5, "Number of plotted values against the sampling described in the Methods")
    n12 = sum(r["figure"] == "Figure 12" for r in pub)
    n24 = {p: sum(len(v) for (pp, g), v in drawn.items() if pp == p) for p in PANELS}
    print(f"  Methods: 'Routine water sampling was conducted monthly at each station from 2019-2020' (about 24 visits per station)")
    print(f"  Figure 24: {n24} dots per parameter, 500 draws per station and parameter; Figure 12: {n12} outlier dots, "
          f"100 in every one of 48 monthly boxes (2020)")

    section(6, "Figure 12: size of the residuals against the size of the measured values")
    for p in PANELS:
        r = [float(x["value"]) for x in pub if x["figure"] == "Figure 12" and x["panel"] == p]
        print(f"  {p:4s} plotted residual outliers {min(r):.1f} to {max(r):.1f}; Table 9 measured range over the four stations "
              f"{min(TABLE9[p]['Minimum']):g} to {max(TABLE9[p]['Maximum']):g}")

    section(7, "Figure 12: drawn box edges against 5, 7, 9, 6 x the quartiles of the 200 normal draws of each box")
    boxes = list(csv.DictReader(open(HERE / "fig12_boxes.csv")))
    err, n = 0.0, 0
    for b in boxes:
        k = PANELS.index(b["panel"]) * 12 + int(b["month"]) - 1
        bulk = SIGMA[b["panel"]] * z[200 * k:200 * k + 200]
        q1, q3 = np.percentile(bulk, [25, 75])
        err = max(err, abs(float(b["q1"]) - q1), abs(float(b["q3"]) - q3))
        n += 1
    print(f"  {n} of 48 boxes could be read from the PDF; largest |drawn - computed| over their Q1 and Q3: {err:.4f} axis units")
    print("  (the other 11 box outlines are merged with their whiskers in the PDF and were not parsed)")

    section(8, "Figure 12: what the box medians would be, and what the text says about December")
    med = {}
    for k in range(48):
        p = PANELS[k // 12]
        med[(p, k % 12 + 1)] = np.median(SIGMA[p] * z[200 * k:200 * k + 200])
    print("  text: 'median values of [..] for pH, 1.5 mg/L for TDS, 1.8 S/cm for EC, and 0.05 mg/L for Na' (December)")
    print("  median of each December box: " + ", ".join(f"{p} {med[(p, 12)]:.2f}" for p in PANELS))
    print("  largest |median| of the 48 boxes: " + ", ".join(
        f"{p} {max(abs(med[(p, m)]) for m in range(1, 13)):.2f} (month {max(range(1, 13), key=lambda m: abs(med[(p, m)]))})"
        for p in PANELS))

    section(9, "Figure 12: layout of every column of dots")
    cols = {(r["panel"], r["group"]) for r in cmp_ if r["figure"] == "Figure 12"}
    print(f"  {len(cols)} columns, each 100 dots: 50 uniform between the lowest outlier and (box median - 10), "
          f"50 uniform between (box median + 10) and {UPPER['pH']} / {UPPER['TDS']} / {UPPER['EC']} / {UPPER['Na+']} (pH / TDS / EC / Na+)")
    print(f"  lowest-outlier integers: pH {low[:12].min()}..{low[:12].max()}, TDS {low[12:24].min()}..{low[12:24].max()}, "
          f"EC {low[24:36].min()}..{low[24:36].max()}, Na+ {low[36:].min()}..{low[36:].max()}")

    section(10, "How tightly the integer ranges are pinned down by the stream")
    z0, low0, u0 = stream()
    base = dict(pH=-95, TDS=-95, EC=-165, Na=-135)

    def chain(**hi):
        h = {**base, **hi}
        rs = np.random.RandomState(42)
        rs.standard_normal(9600)
        got = np.concatenate([rs.randint(-140, h["pH"], 12), rs.randint(-140, h["TDS"], 12),
                              rs.randint(-225, h["EC"], 12), rs.randint(-185, h["Na"], 12)])
        return np.array_equal(got, low0) and np.array_equal(rs.random_sample(4800), u0)

    for name, rng in (("pH", range(-110, -80)), ("TDS", range(-110, -80)), ("EC", range(-180, -150)), ("Na", range(-150, -120))):
        okv = [h for h in rng if chain(**{name: h})]
        print(f"  upper bound of the {name} randint: integers and the 4,800 uniform draws after them are reproduced "
              f"for {min(okv)} to {max(okv)} (replay.py uses {base[name]})")


if __name__ == "__main__":
    main()
