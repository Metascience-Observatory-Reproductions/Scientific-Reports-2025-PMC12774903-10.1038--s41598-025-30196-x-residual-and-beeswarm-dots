# Reproducing data in "Evaluating physics informed neural networks for water contamination risk prediction and environmental sustainability" with a random number generator

**Summary**

- All 12,788 dots plotted in two figures of the paper (Figure 12: 4,800 outlier dots of 48 monthly box plots; Figure 24: 7,988 dots of four beeswarm panels) equal the output of one NumPy program, `np.random.seed(42)`, to within 0.0011 pt on the page (0.01 pt tolerance).
- The recipe is a single continuous stream: 9,600 standard normal draws, four runs of `randint`, then 4,800 uniform draws. The same first 2,000 normal draws appear in all four panels of Figure 24, scaled by the station means and SDs printed in Table 9 of the paper.
- The paper presents Figure 12 as "Monthly model estimation errors" and Figure 24 as "the distribution of water quality parameters"; it does not say that any plotted value was generated or simulated.
- Supporting observation: Table 9's printed Mean and SD (16 cells) are exactly the constants of the Figure 24 recipe, while the same table's Median, Maximum and Minimum do not match the 500 generated values of any station.

## Paper

Saima Rashid, Husnain Abbas, Ilyas Ali, Aasma Khalid, Fekadu Tesgera Agama, M. Saif Aldien, "Evaluating physics informed neural networks for water contamination risk prediction and environmental sustainability", *Scientific Reports* 16, article 603 (Europe PMC metadata: 2025; the PDF footer reads 2026). DOI: [10.1038/s41598-025-30196-x](https://doi.org/10.1038/s41598-025-30196-x). Europe PMC: [PMC12774903](https://europepmc.org/article/PMC/PMC12774903).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table or Dataset

The values are the plotted dots of two vector figures in the article PDF (page 18 and page 29). No source data file accompanies the paper; the data availability statement reads "The data sets used and/or analyzed during the current study available from the corresponding author on reasonable request." `extract_figure_points.py` reads every dot from the PDF and converts it to axis units with the tick marks or grid lines.

- **Figure 12**, caption: "Monthly model estimation errors for pH, TSD, EC and Na" (then the superscript plus and "in 2020"). Four panels (pH, TDS, EC, Na+) of 12 monthly box plots, y axis "Residual". The Results say: "Monthly bias boxplots (observed minus predicted values) revealed median values near zero for all four pollutants, demonstrating accurate daily predictions." Every box carries exactly 100 outlier dots.
- **Figure 24**, caption: "Beeswarm plots showing the distribution of water quality parameters" for the four stations G1-G4; the Results add "Beeswarm plots (Fig. 24) visually illustrate the distribution and density of individual measurements for each parameter across the four stations". Each panel plots about 2,000 dots, 500 per station.
- **Methods**: "Routine water sampling was conducted monthly at each station from 2019-2020." and "Each parameter was measured in duplicate, and the mean value was calculated as the final result."
- **Table 9** ("Characteristic statistics for selected WQI parameters across groups") lists Mean, Median, Maximum, Minimum and SD per station and parameter.

## Finding

The program below (Python, NumPy) generates every plotted value:

```python
import numpy as np

np.random.seed(42)
z = np.random.standard_normal(9600)        # 48 box samples of 200; z[:2000] is also Figure 24's z
low = np.concatenate([np.random.randint(-140, -95, 12), np.random.randint(-140, -95, 12),
                      np.random.randint(-225, -165, 12), np.random.randint(-185, -135, 12)])
u = np.random.random_sample(4800)          # the outlier dots of Figure 12

panels = ["pH", "TDS", "EC", "Na+"]

# Figure 12: 12 monthly boxes per panel, 100 outlier dots each (50 below, then 50 above the box)
sigma = {"pH": 5, "TDS": 7, "EC": 9, "Na+": 6}
top = {"pH": 140, "TDS": 140, "EC": 240, "Na+": 190}
fig12 = {}
for k in range(48):
    p = panels[k // 12]
    median = np.median(sigma[p] * z[200 * k:200 * k + 200])
    v = u[100 * k:100 * k + 100]
    below = low[k] + (median - 10 - low[k]) * v[:50]            # uniform(low, median - 10)
    above = (median + 10) + (top[p] - median - 10) * v[50:]     # uniform(median + 10, top)
    fig12[(p, k % 12 + 1)] = np.concatenate([below, above])

# Figure 24: station means and SDs are the Mean and SD rows of Table 9; the same z for every panel
mean = {"pH": [6.32, 6.28, 6.31, 6.32], "TDS": [2467.85, 2271.80, 2141.56, 1963.78],
        "EC": [4.31, 3.58, 3.39, 2.93], "Na+": [120, 110, 100, 90]}
sd = {"pH": [0.09, 0.12, 0.11, 0.15], "TDS": [129.74, 129.30, 116.52, 211.67],
      "EC": [0.85, 0.51, 0.25, 0.29], "Na+": [15, 12, 10, 11]}
limits = {"pH": (5.8, 6.7), "TDS": (1200, 2800), "EC": (2, 7), "Na+": (50, 160)}   # values outside are not drawn
fig24 = {}
for p in panels:
    for g in range(4):
        v = mean[p][g] + sd[p][g] * z[500 * g:500 * g + 500]
        fig24[(p, g + 1)] = v[(v >= limits[p][0]) & (v <= limits[p][1])]

print(sum(len(v) for v in fig12.values()), sum(len(v) for v in fig24.values()))
```

- **Figure 12.** Each box has 200 normal values with SD 5 (pH), 7 (TDS), 9 (EC) or 6 (Na+), drawn in order from the 9,600. The box median of those 200 values fixes the inner ends of its two dot runs: 50 dots uniform between a random integer (the lowest outlier) and median - 10, then 50 dots uniform between median + 10 and a top of 140, 140, 240 or 190. The uniform draws are consecutive: stream positions 12216-17015 in the screen's counting. The drawn box edges (Q1, Q3) also equal the quartiles of those 200 values (check 6).
- **Figure 24.** Station g uses `z[500g:500g+500]` with the Table 9 mean and SD of that station and parameter; the same z is reused in every panel. Draws that fall outside a panel's axis range are not drawn (12 draws in total, listed by `replay.py`).
- The paper does not say that the values were simulated or randomly generated.
- Run `python replay.py`; it ends with `12788 of 12788 plotted dots reproduced within 0.01 pt (Figure 12: 4800, Figure 24: 7988)`.

## Published vs generated values

Values in axis units (residual units for Figure 12; pH, mg/L, EC and mg/L for Figure 24), first and last dots of some groups; all 12,788 rows are in `compare.csv`. "Published" is read off the PDF; the difference is below the PDF's coordinate precision.

<table>
<tr><th>Figure</th><th>Panel</th><th>Group</th><th>Dot</th><th>Stream position</th><th>Published</th><th>Generated</th><th>Published &minus; generated</th></tr>
<tr><td>Figure 12</td><td>pH</td><td>month 1</td><td>1</td><td>12216</td><td>-103.53</td><td>-103.53</td><td>-9.29e-04</td></tr>
<tr><td>Figure 12</td><td>pH</td><td>month 1</td><td>2</td><td>12217</td><td>-40.29</td><td>-40.29</td><td>3.55e-04</td></tr>
<tr><td>Figure 12</td><td>pH</td><td>month 1</td><td>3</td><td>12218</td><td>-52.32</td><td>-52.32</td><td>-6.43e-04</td></tr>
<tr><td>Figure 12</td><td>pH</td><td>month 1</td><td>50</td><td>12265</td><td>-97.56</td><td>-97.56</td><td>-6.45e-04</td></tr>
<tr><td>Figure 12</td><td>pH</td><td>month 1</td><td>51</td><td>12266</td><td>31.90</td><td>31.90</td><td>4.10e-04</td></tr>
<tr><td>Figure 12</td><td>pH</td><td>month 1</td><td>100</td><td>12315</td><td>11.59</td><td>11.59</td><td>4.28e-04</td></tr>
<tr><td>Figure 12</td><td>Na+</td><td>month 12</td><td>1</td><td>16916</td><td>-24.41</td><td>-24.41</td><td>-1.38e-03</td></tr>
<tr><td>Figure 12</td><td>Na+</td><td>month 12</td><td>51</td><td>16966</td><td>50.18</td><td>50.19</td><td>-1.28e-03</td></tr>
<tr><td>Figure 12</td><td>Na+</td><td>month 12</td><td>100</td><td>17015</td><td>130.67</td><td>130.67</td><td>-6.97e-04</td></tr>
<tr><td>Figure 24</td><td>pH</td><td>G1</td><td>1</td><td>0</td><td>6.36</td><td>6.36</td><td>5.73e-06</td></tr>
<tr><td>Figure 24</td><td>pH</td><td>G1</td><td>2</td><td>1</td><td>6.31</td><td>6.31</td><td>3.79e-06</td></tr>
<tr><td>Figure 24</td><td>pH</td><td>G1</td><td>3</td><td>2</td><td>6.38</td><td>6.38</td><td>-1.97e-06</td></tr>
<tr><td>Figure 24</td><td>pH</td><td>G1</td><td>500</td><td>499</td><td>6.20</td><td>6.20</td><td>1.98e-06</td></tr>
<tr><td>Figure 24</td><td>TDS</td><td>G4</td><td>1</td><td>1500</td><td>2128.54</td><td>2128.54</td><td>2.56e-03</td></tr>
<tr><td>Figure 24</td><td>TDS</td><td>G4</td><td>2</td><td>1501</td><td>1847.11</td><td>1847.11</td><td>2.41e-03</td></tr>
<tr><td>Figure 24</td><td>TDS</td><td>G4</td><td>500</td><td>1999</td><td>1806.11</td><td>1806.11</td><td>2.14e-03</td></tr>
<tr><td>Figure 24</td><td>Na+</td><td>G4</td><td>1</td><td>1500</td><td>98.56</td><td>98.56</td><td>1.08e-04</td></tr>
<tr><td>Figure 24</td><td>Na+</td><td>G4</td><td>2</td><td>1501</td><td>83.94</td><td>83.94</td><td>3.73e-04</td></tr>
<tr><td>Figure 24</td><td>Na+</td><td>G4</td><td>496</td><td>1995</td><td>101.77</td><td>101.77</td><td>2.57e-04</td></tr>
<tr><td>Figure 24</td><td>Na+</td><td>G4</td><td>497</td><td>1996</td><td>89.71</td><td>89.71</td><td>3.04e-04</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value; grey ring: not reproduced (none).

![Figure 12: 4800 of 4800 points reproduced](overlays/figure_12_overlay.png)

Figure 12 of Rashid et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure 24: 7988 of 7988 points reproduced](overlays/figure_24_overlay.png)

Figure 24 of Rashid et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure 12, pH month 1 close-up](overlays/figure_12_zoom_ph_month1.png)

![Figure 24, pH G1 close-up](overlays/figure_24_zoom_ph_g1.png)

## Supporting observations (`python checks.py`)

1. The mean and SD used for Figure 24 equal Table 9's printed Mean and SD in all 16 station-by-parameter cells, including the non-round TDS values (2467.85, 129.74; 2271.80, 129.30; 2141.56, 116.52; 1963.78, 211.67).
2. Table 9's Median, Maximum and Minimum do not match the generated values: for 0 of 16 stations does the range of the 500 generated values lie inside Table 9's [Minimum, Maximum] (pH G1: Table 9 6.10-6.49, generated 6.03-6.67).
3. The text says "Across all seasons, pH levels ranged from 6.05 to 6.80". The 2,000 generated pH draws span 5.88 to 6.80 (the 6.80 is a draw outside the plot area, so not drawn); the drawn pH dots span 5.88 to 6.67. The text also says "Average values ranged from 6.27–6.36 for pH, 1902–2503 mg/L for TDS, 3.41–7.52" for EC and 38.72-52.18 for Na; Table 9's means are 6.28-6.32, 1963.78-2467.85, 2.93-4.31 and 90-120.
4. Within a station, the published values of the same draw index in two panels have Pearson r = 1.000000 (pH, TDS, EC, Na+ in all pairs checked); 1,992 of the 2,000 draws appear in all four panels.
5. Figure 24 plots 500 values per station and parameter, against monthly sampling over 2019-2020 in the Methods. Figure 12 residual outliers span -137 to 140 (pH); Table 9's pH values span 6.02 to 6.62.
6. For 37 of the 48 boxes (the others could not be parsed) the drawn Q1 and Q3 equal 5, 7, 9 or 6 times the quartiles of that box's 200 normal draws, to 0.003 axis units.
7. The text gives December median biases of 1.5 (TDS), 1.8 (EC) and 0.05 (Na); the median of the 200 draws behind each December box is 0.06, 0.30 and -0.22, and no box median in the generated data exceeds 1.01 in absolute value.
8. The integer upper bounds are not unique (check 10): pH -99 to -92, TDS -95 to -92, EC -170 to -161 give identical integers; Na+ must be -135.

## Not explained

- Where the program comes from: the 9,600 normal draws, the integers and the uniform draws follow each other with nothing in between, but any code around them is not visible.
- The blue bars of Figure 12, the whiskers, the box medians and the violin shapes of Figure 24 were not tested against any generator. 11 of the 48 box outlines were not parsed.
- The replay kit's "1 of 1991" exact count is a tolerance artefact: PDF dot positions have no printed digits and the kit's 1e-8 tolerance is far below the PDF's precision (about 0.001 pt).

## Open checks

- Whether the authors have measured data that agree with the Figure 24 values; the data are "available from the corresponding author on reasonable request" and were not requested.
- Whether other figures of the paper (violin, Taylor and scatter plots) use the 7,600 normal draws not used by Figure 24.

## Technical notes

- The screen counts uniform draws after one 32-bit word (`numpy_legacy:uniform:w1`): the 9,600 normal draws take 24,364 words, the four `randint` runs 69 more (24,433 in all, an odd number), and `random_sample` then starts at word 24,433. Its stream position 12216 is the first of these 4,800 uniform draws. The screen's normal draws for Figure 24 are `numpy_legacy:normal:even` at position 0.
- `replay.py` compares in axis units with a tolerance of 0.01 pt; the largest difference is 0.0011 pt.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `180.98839881033996 + -44.524176618572675 * np.random.random_sample(12266)` | — | 12216–12265 | 0 of 50 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.988901731082 + -61.59984657657083 * np.random.random_sample(12316)` | — | 12266–12315 | 0 of 48 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `197.09664061310573 + -60.82889612335748 * np.random.random_sample(12366)` | — | 12316–12365 | 0 of 50 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.7921048959686 + -61.403090709774446 * np.random.random_sample(12416)` | — | 12366–12415 | 0 of 50 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `189.51654222916167 + -52.878411438786586 * np.random.random_sample(12466)` | — | 12416–12465 | 0 of 49 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `127.16266776349465 + -61.77369128350512 * np.random.random_sample(12516)` | — | 12466–12515 | 1 of 48 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `198.0441585268239 + -61.64253158392465 * np.random.random_sample(12566)` | — | 12516–12565 | 0 of 49 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.92600463293392 + -61.53698853835986 * np.random.random_sample(12616)` | — | 12566–12615 | 0 of 49 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `184.7786126352674 + -48.63339545639294 * np.random.random_sample(12666)` | — | 12616–12665 | 0 of 49 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.66960584189023 + -61.280537770868634 * np.random.random_sample(12716)` | — | 12666–12715 | 0 of 49 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `187.62130663990453 + -51.63537897124737 * np.random.random_sample(12766)` | — | 12716–12765 | 0 of 50 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.51046115189452 + -61.12153408080741 * np.random.random_sample(12816)` | — | 12766–12815 | 0 of 49 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `182.8834810940333 + -46.42536830730921 * np.random.random_sample(12866)` | — | 12816–12865 | 0 of 50 |
| F1B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.98230868355544 + -61.593260438778714 * np.random.random_sample(12916)` | — | 12866–12915 | 0 of 49 |
| F1B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `179.09350718026332 + -42.82042546109345 * np.random.random_sample(12966)` | — | 12916–12965 | 0 of 49 |
| F1B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.79748180879473 + -61.40849741479614 * np.random.random_sample(13016)` | — | 12966–13015 | 0 of 49 |
| F1B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `187.6212848698113 + -51.33920734738119 * np.random.random_sample(13066)` | — | 13016–13065 | 0 of 49 |
| F1B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.80655003762725 + -61.41746407958522 * np.random.random_sample(13116)` | — | 13066–13115 | 0 of 48 |
| F1B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `196.14922997698346 + -59.655781265383204 * np.random.random_sample(13166)` | — | 13116–13165 | 0 of 49 |
| F1B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `127.01805005775755 + -61.629091871534904 * np.random.random_sample(13216)` | — | 13166–13215 | 0 of 49 |
| F1B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `195.20155225652005 + -58.62696077551463 * np.random.random_sample(13266)` | — | 13216–13265 | 0 of 49 |
| F1B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `127.09864707784773 + -61.709741331360846 * np.random.random_sample(13316)` | — | 13266–13315 | 0 of 48 |
| F1B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `195.67533735522304 + -59.24616352129903 * np.random.random_sample(13366)` | — | 13316–13365 | 0 of 48 |
| F1B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.95363182411808 + -61.56464384692224 * np.random.random_sample(13416)` | — | 13366–13415 | 0 of 49 |
| F1B25 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `188.09516628268474 + -51.74568214789913 * np.random.random_sample(13466)` | — | 13416–13465 | 0 of 49 |
| F1B26 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.8738635574259 + -61.4848175367358 * np.random.random_sample(13516)` | — | 13466–13515 | 0 of 49 |
| F1B27 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `192.35906411034634 + -56.17967040479213 * np.random.random_sample(13566)` | — | 13516–13565 | 0 of 48 |
| F1B28 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.70400009124288 + -61.31501959846339 * np.random.random_sample(13616)` | — | 13566–13615 | 0 of 48 |
| F1B29 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `192.8328252094404 + -56.16908548748033 * np.random.random_sample(13666)` | — | 13616–13665 | 0 of 50 |
| F1B30 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `127.1881923087492 + -61.79922477639604 * np.random.random_sample(13716)` | — | 13666–13715 | 0 of 49 |
| F1B31 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `196.62308251204453 + -59.77046550026262 * np.random.random_sample(13766)` | — | 13716–13765 | 0 of 49 |
| F1B32 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `127.37719699313442 + -61.98820689569918 * np.random.random_sample(13816)` | — | 13766–13815 | 0 of 48 |
| F1B33 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `194.7277693280361 + -58.74944287304907 * np.random.random_sample(13866)` | — | 13816–13865 | 0 of 49 |
| F1B34 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.50259798704509 + -61.113582337063434 * np.random.random_sample(13916)` | — | 13866–13915 | 0 of 50 |
| F1B35 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `180.98866549589314 + -44.64043306565517 * np.random.random_sample(13966)` | — | 13916–13965 | 0 of 49 |
| F1B36 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.87265014553601 + -61.48362397731885 * np.random.random_sample(14016)` | — | 13966–14015 | 0 of 48 |
| F1B37 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `183.83153581271694 + -47.390450387130116 * np.random.random_sample(14066)` | — | 14016–14065 | 0 of 49 |
| F1B38 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `126.96576858823511 + -61.576823270616266 * np.random.random_sample(14116)` | — | 14066–14115 | 0 of 49 |
| F1B39 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `180.98854587282815 + -44.3295712226929 * np.random.random_sample(14166)` | — | 14116–14165 | 0 of 48 |
| F1B40 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `127.18366927579714 + -61.79463522714949 * np.random.random_sample(14216)` | — | 14166–14215 | 0 of 48 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 29], y 'p29-fam6' | `np.random.seed(42)`, then `104.4046073287033 + -11.747249910077624 * np.random.standard_normal(209)` | — | 192–208 | 0 of 16 |
| F2B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 29], y 'p29-fam6' | `np.random.seed(42)`, then `104.41889910748215 + -8.397662993573816 * np.random.standard_normal(1322)` | — | 1311–1321 | 0 of 10 |
| F2B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12774903.1/PMC12774903.1.pdf [page 29], y 'p29-fam6' | `np.random.seed(42)`, then `117.23155747677083 + -15.255210704199683 * np.random.standard_normal(1557)` | — | 1546–1556 | 0 of 9 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `replay.py` | regenerates every plotted dot with NumPy, compares, writes `compare.csv`, exits non-zero on a mismatch |
| `checks.py` | supporting observations 1-10 |
| `extract_figure_points.py` | reads the dots, boxes and axis calibration from the article PDF (`sources/`, not committed) |
| `make_overlays.py`, `overlays/` | figure overlays and close-ups |
| `Scientific-Reports-2025-PMC12774903-10.1038--s41598-025-30196-x-residual-and-beeswarm-dots.csv` | the plotted dots read from the PDF (page coordinates and axis values) |
| `fig12_boxes.csv`, `axes.csv` | box edges of Figure 12 and the axis calibration |
| `compare.csv` | published, generated and difference for each dot |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python extract_figure_points.py   # needs sources/10.1038--s41598-025-30196-x.pdf
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding section). "This research was funded by Taif University, Saudi Arabia, Project No. (TU-DSPP-2025-64)."
