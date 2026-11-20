"""Read the plotted dots of Figures 12 and 24 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1038--s41598-025-30196-x.pdf (open access, not redistributed with this repository).
Writes

  Scientific-Reports-2025-PMC12774903-10.1038--s41598-025-30196-x-residual-and-beeswarm-dots.csv
      one row per plotted dot: figure, panel, group (month of Fig. 12, station of Fig. 24), dot
      number inside the group, draw order, PDF x and y (pt) and the value read off the y axis
  fig12_boxes.csv   the 48 boxes of Figure 12 (Q1 and Q3 edges of the drawn box, as axis values)
  axes.csv          per panel: the tick or grid-line positions (pt) with their labels, and the
                    plot-area limits (pt) of the Figure 24 panels

How it works (page 18 = Figure 12, page 29 = Figure 24):
  * Fig. 12 outlier dots are filled circles of 1.8 pt (page 18); the y axis is calibrated from the
    short tick marks left of each panel (a 1.49 pt line). The tick labels are drawn as outlines,
    not text, so their values are typed in below (read off the figure: pH and TDS 150 ... -150,
    EC and Na+ 200 ... -200).
  * Fig. 24 dots are filled circles of 1.0 pt (page 29); the y axis is calibrated from the grey
    grid lines (a thin filled rectangle across the panel). Grid-line labels are typed in below.
  * value = a + b * y_pt, fitted by least squares over the ticks; the largest residual is printed.
  * Dots are kept in the order the PDF draws them, which is the order of the plotted data.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
DOI = "10.1038--s41598-025-30196-x"
PDF = HERE / "sources" / f"{DOI}.pdf"
OUT = HERE / "Scientific-Reports-2025-PMC12774903-10.1038--s41598-025-30196-x-residual-and-beeswarm-dots.csv"
BOXES = HERE / "fig12_boxes.csv"
AXES = HERE / "axes.csv"

PANELS12 = ["pH", "TDS", "EC", "Na+"]
TICKS12 = {"pH": [150 - 50 * i for i in range(7)], "TDS": [150 - 50 * i for i in range(7)],
           "EC": [200 - 100 * i for i in range(5)], "Na+": [200 - 100 * i for i in range(5)]}
TICKS24 = {"pH": [6.6 - 0.2 * i for i in range(4)], "TDS": [2800 - 200 * i for i in range(8)],
           "EC": [7 - i for i in range(6)], "Na+": [160 - 20 * i for i in range(6)]}


def drawings(page):
    """Non-clip drawings of a page, in drawing order."""
    return [d for d in page.get_drawings(extended=True) if d.get("type") not in ("clip", "group")]


def calibrate(ys, vals):
    b, a = np.polyfit(ys, vals, 1)
    return a, b, float(np.abs(a + b * np.asarray(ys) - np.asarray(vals)).max())


def figure12(doc, rows, boxes, axes_rows):
    page = doc[17]
    dr = drawings(page)
    dots = []
    for n, d in enumerate(dr):
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "f" and ops.startswith("lccccccc") and abs(r.width - 1.8) < 0.15 and abs(r.height - 1.8) < 0.15:
            dots.append((n, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    # tick marks: horizontal 1.49 pt strokes; left panels x0 = 113.3, right panels x0 = 356.7
    ticks = {}
    for d in dr:
        r = d["rect"]
        if d["type"] == "fs" and [i[0] for i in d["items"]] == ["l"] and r.height == 0 and abs(r.width - 1.492) < 0.01:
            ticks.setdefault(round(r.x0, 1), []).append(r.y0)
    left, right = sorted(ticks)
    cal = {}
    for name, key, sl in (("pH", left, slice(0, 7)), ("EC", left, slice(7, 12)),
                          ("TDS", right, slice(0, 7)), ("Na+", right, slice(7, 12))):
        ys = sorted(ticks[key])[sl]
        assert len(ys) == len(TICKS12[name]), (name, len(ys))
        a, b, res = calibrate(ys, TICKS12[name])
        cal[name] = (a, b, ys[0], ys[-1])
        print(f"Figure 12 {name}: {len(ys)} ticks, value = {a:.5f} + {b:.6f} * y, largest tick residual {res:.5f}")
        for y, lab in zip(ys, TICKS12[name]):
            axes_rows.append({"figure": "Figure 12", "panel": name, "kind": "tick", "y_pt": f"{y:.3f}", "label": f"{lab:g}"})
    # columns: consecutive dots with the same x; panel from x (left/right) and y (upper/lower)
    cols, cur = [], [dots[0]]
    for d in dots[1:]:
        if abs(d[1] - cur[-1][1]) < 0.05:
            cur.append(d)
        else:
            cols.append(cur)
            cur = [d]
    cols.append(cur)
    assert len(cols) == 48 and all(len(c) == 100 for c in cols), (len(cols), {len(c) for c in cols})
    mid = (cal["pH"][3] + cal["EC"][2]) / 2          # between the upper and the lower panel row
    xs = sorted({round(c[0][1], 1) for c in cols})
    split = (min(xs) + max(xs)) / 2
    month = {}
    for c in cols:
        p = ("pH" if c[0][1] < split else "TDS") if np.mean([d[2] for d in c]) < mid else ("EC" if c[0][1] < split else "Na+")
        month[p] = month.get(p, 0) + 1
        a, b, _, _ = cal[p]
        for k, (n, x, y) in enumerate(c, 1):
            rows.append({"figure": "Figure 12", "panel": p, "group": f"month {month[p]}", "dot": k, "draw_order": n,
                         "x_pt": f"{x:.3f}", "y_pt": f"{y:.4f}", "value": f"{a + b * y:.5f}"})
    # boxes: the first item of a stroked path is the box rectangle (6.53 pt wide, black outline);
    # its top edge is Q3 and its bottom edge Q1 (the path also holds the whiskers and caps)
    for d in dr:
        if d["type"] in ("s", "fs") and d["items"][0][0] == "re":
            r = d["items"][0][1]
            if abs(r.width - 6.53) < 0.05 and 55 < r.y0 < 390:
                x = (r.x0 + r.x1) / 2
                p = ("pH" if x < split else "TDS") if r.y0 < mid else ("EC" if x < split else "Na+")
                a, b, _, _ = cal[p]
                m = 1 + sorted({round(c[0][1], 2) for c in cols if (c[0][1] < split) == (x < split)}).index(
                    min({round(c[0][1], 2) for c in cols if (c[0][1] < split) == (x < split)}, key=lambda v: abs(v - x)))
                boxes.append({"panel": p, "month": m, "x_pt": f"{x:.3f}", "q3_y_pt": f"{r.y0:.4f}", "q1_y_pt": f"{r.y1:.4f}",
                              "q3": f"{a + b * r.y0:.5f}", "q1": f"{a + b * r.y1:.5f}"})
    boxes.sort(key=lambda t: (PANELS12.index(t["panel"]), t["month"]))
    print(f"Figure 12: {len(dots)} dots in {len(cols)} columns of 100; {len(boxes)} boxes")


def figure24(doc, rows, axes_rows):
    page = doc[28]
    dr = drawings(page)
    dots = []
    for n, d in enumerate(dr):
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "f" and ops == "cccccccc" and abs(r.width - 1) < 0.1 and abs(r.height - 1) < 0.1:
            dots.append((n, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    # grid lines (grey 0.8 thin rectangles across a panel) and plot areas (white 239 x 143 pt rectangles)
    grid, areas = [], []
    for d in dr:
        r, f = d["rect"], d.get("fill")
        if d["type"] == "f" and f and abs(f[0] - 0.8) < 0.01 and r.width > 150 and r.height < 0.5:
            grid.append((r.x1, (r.y0 + r.y1) / 2))
        if d["type"] == "f" and f and f == (1.0, 1.0, 1.0) and 200 < r.width < 220 and 110 < r.height < 120:
            areas.append(r)
    runs, cur = [], [dots[0]]
    for d in dots[1:]:
        if d[0] - cur[-1][0] == 1:
            cur.append(d)
        else:
            runs.append(cur)
            cur = [d]
    runs.append(cur)
    assert len(runs) == 4, len(runs)
    # panels in drawing order: pH (upper left), TDS (upper right), EC (lower left), Na+ (lower right)
    for p, run, right, lower in zip(PANELS12, runs, (0, 1, 0, 1), (0, 0, 1, 1)):
        gl = sorted(y for x1, y in grid if (x1 > 330) == bool(right) and (y > 195) == bool(lower))
        vals = TICKS24[p]
        assert len(gl) == len(vals), (p, len(gl))
        a, b, res = calibrate(gl, vals)
        area = [r for r in areas if (r.x0 > 330) == bool(right) and (r.y0 > 195) == bool(lower)][0]
        print(f"Figure 24 {p}: {len(gl)} grid lines, value = {a:.5f} + {b:.6f} * y, largest residual {res:.5f}; "
              f"{len(run)} dots; plot area y {area.y0:.3f} to {area.y1:.3f} pt")
        for y, lab in zip(gl, vals):
            axes_rows.append({"figure": "Figure 24", "panel": p, "kind": "grid line", "y_pt": f"{y:.3f}", "label": f"{lab:g}"})
        axes_rows.append({"figure": "Figure 24", "panel": p, "kind": "plot area top", "y_pt": f"{area.y0:.3f}", "label": f"{a + b * area.y0:.5f}"})
        axes_rows.append({"figure": "Figure 24", "panel": p, "kind": "plot area bottom", "y_pt": f"{area.y1:.3f}", "label": f"{a + b * area.y1:.5f}"})
        # station = nearest of four x centres (1-D k-means started from the quartiles of x)
        x = np.array([d[1] for d in run])
        cen = np.quantile(x, [0.125, 0.375, 0.625, 0.875])
        for _ in range(50):
            lab = np.argmin(np.abs(x[:, None] - cen[None]), axis=1)
            cen = np.array([x[lab == k].mean() for k in range(4)])
        order = np.argsort(cen)
        rank = {int(k): i for i, k in enumerate(order)}
        count = {}
        for (n, xx, y), l in zip(run, lab):
            g = f"G{rank[int(l)] + 1}"
            count[g] = count.get(g, 0) + 1
            rows.append({"figure": "Figure 24", "panel": p, "group": g, "dot": count[g], "draw_order": n,
                         "x_pt": f"{xx:.3f}", "y_pt": f"{y:.4f}", "value": f"{a + b * y:.5f}"})


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    rows, boxes, axes_rows = [], [], []
    figure12(doc, rows, boxes, axes_rows)
    figure24(doc, rows, axes_rows)
    for path, data in ((OUT, rows), (BOXES, boxes), (AXES, axes_rows)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"wrote {OUT.name} ({len(rows)} dots), {BOXES.name} ({len(boxes)} boxes), {AXES.name}")


if __name__ == "__main__":
    main()
