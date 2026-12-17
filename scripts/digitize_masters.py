"""Digitize Figure 1 of Masters et al. 2016 into data/masters2016/figure1_profiles.csv.

    Masters AR, Gufford BT, Lu JBL, Metzger IF, Jones DR, Desta Z.
    Chiral plasma pharmacokinetics and urinary excretion of bupropion and metabolites
    in healthy volunteers. J Pharmacol Exp Ther 2016;358:230-238. PMC4959100.
    Figure 1: https://cdn.ncbi.nlm.nih.gov/pmc/blobs/0266/4959100/7584e2fd88c6/jpet.116.232876f1.jpg

    15 healthy volunteers, single 100 mg immediate-release racemic bupropion
    hydrochloride tablet, fasted. Points are arithmetic means with S.D. whiskers.

Calibration is taken from each panel's own axis furniture: the decade labels left of
the y axis (the bottom one is 0.1 nM in every panel, and the number of decades spanned
fixes the top one), and the centroids of the x tick labels 12, 24, 36, 48, 60 and 72 h.

Blood was drawn at 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 10, 12, 16, 24, 48 and 72 h. At the
figure's 3.61 px/h the samples before 6 h are under 4 px apart and their markers
physically overlap, so only 6 h onward is recoverable here. Table 1 of the same paper
carries Cmax, Tmax, AUC and terminal half-life and is transcribed separately.

A marker is a run of rows that is wide in x (at least 4 dark px within +/- 4 columns of
the sampling time) and at least 3 rows tall. Runs one row apart are bridged, because an
open circle or triangle is hollow. An error-bar cap is wide but only one or two rows
tall, and a whisker is two px wide, so both are rejected. On a log axis the mean +/- S.D.
whisker is asymmetric, which is why the marker is found by width and not by extent.

Usage: python scripts/digitize_masters.py <figure1.jpg>
"""
import csv
import pathlib
import sys

import numpy as np
from PIL import Image

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "masters2016" / "figure1_profiles.csv"
SAMPLES = [6, 8, 10, 12, 16, 24, 48, 72]
HALF, WIDE, MIN_H = 4, 4, 3

# box = (row0, col0, row1, col1) of the panel; legend = the key block to ignore.
# names = (racemic trace, dominant stereoisomer, minor stereoisomer).
PANELS = {
    "A": dict(box=(0, 0, 361, 356), legend=(0, 215, 74, 356), names=("bup", "bup_R", "bup_S")),
    "B": dict(box=(0, 316, 361, 692), legend=(0, 218, 62, 376), names=("ohb", "ohb_RR", "ohb_SS")),
    "C": dict(box=(331, 0, 702, 356), legend=(0, 215, 74, 356), names=("ehb", "ehb_SR", "ehb_RS")),
    "D": dict(box=(331, 316, 702, 692), legend=(0, 225, 70, 376), names=("thb", "thb_RR", "thb_SS")),
}

# Where only two markers resolve, which pair is superimposed. The racemic trace is the
# molar sum of its two stereoisomers, so it tracks the dominant one within ~1.25x in
# every panel. Panel D is the exception at 6 and 8 h, where RR- and SS-threo cross.
MERGE_OVERRIDE = {("D", 6): "dom+min", ("D", 8): "dom+min"}


def runs_of(mask, min_len=1):
    out, cur = [], None
    for i, v in enumerate(mask):
        if v and cur is None:
            cur = i
        elif not v and cur is not None:
            out.append((cur, i - 1))
            cur = None
    if cur is not None:
        out.append((cur, len(mask) - 1))
    return [r for r in out if r[1] - r[0] + 1 >= min_len]


def calibrate(sub):
    ax_col, ax_row = int(np.argmax(sub.sum(0))), int(np.argmax(sub.sum(1)))

    left = sub[:, max(ax_col - 46, 0):ax_col - 7].sum(1)
    rows = [(a + b) / 2 for a, b in runs_of(left >= 2, 7) if 7 <= b - a + 1 <= 16]
    gaps = [rows[i + 1] - rows[i] for i in range(len(rows) - 1)]
    px_per_decade = float(np.median([g for g in gaps if g < 1.5 * min(gaps)]))
    n_decades = int(round((rows[-1] - rows[0]) / px_per_decade))

    merged = []
    for a, b in runs_of(sub[ax_row + 2:ax_row + 18, :].sum(0) >= 1):
        if merged and a - merged[-1][1] <= 10:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    centres = [(a + b) / 2 for a, b in merged if b - a >= 4 and (a + b) / 2 > ax_col + 20]
    if len(centres) != 6:
        raise RuntimeError(f"found {len(centres)} x labels, expected 6")
    px_per_h, col_0 = np.polyfit([12, 24, 36, 48, 60, 72], centres, 1)

    return dict(ax_col=ax_col, ax_row=ax_row, row_top=float(rows[0]),
                log_top=float(np.log10(0.1 * 10 ** n_decades)), px_per_decade=px_per_decade,
                n_decades=n_decades, px_per_h=float(px_per_h), col_0=float(col_0))


def markers_at(sub, cal, t, legend):
    col = cal["col_0"] + cal["px_per_h"] * t
    lo = max(int(round(col)) - HALF, int(cal["ax_col"]) + 1)
    width = sub[:, lo:min(int(round(col)) + HALF + 1, sub.shape[1])].sum(1)
    width[:max(int(cal["row_top"] - 0.3 * cal["px_per_decade"]), 0)] = 0
    width[int(cal["ax_row"]) - 1:] = 0
    r0, c0, r1, c1 = legend
    if c0 <= col <= c1:
        width[r0:r1] = 0

    spans = []
    for a, b in runs_of(width >= WIDE):
        if spans and a - spans[-1][1] <= 1:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    out = []
    for a, b in spans:
        if b - a + 1 < MIN_H:
            continue
        centre = float((np.arange(a, b + 1) * width[a:b + 1]).sum() / width[a:b + 1].sum())
        out.append(10 ** (cal["log_top"] - (centre - cal["row_top"]) / cal["px_per_decade"]))
    return sorted(out, reverse=True)


def main(path):
    dark = np.array(Image.open(path).convert("L"), dtype=float) < 128
    rows = []
    for name, spec in PANELS.items():
        r0, c0, r1, c1 = spec["box"]
        sub = dark[r0:r1, c0:c1]
        cal = calibrate(sub)
        rac, dom, mino = spec["names"]
        print(f"panel {name}: top {10 ** cal['log_top']:g} nM at row {cal['row_top']:.1f}, "
              f"{cal['px_per_decade']:.2f} px/decade, {cal['px_per_h']:.3f} px/h")
        for t in SAMPLES:
            v = markers_at(sub, cal, t, spec["legend"])
            if len(v) >= 3:
                triple = [(rac, v[0], "resolved"), (dom, v[1], "resolved"), (mino, v[-1], "resolved")]
            elif len(v) == 2 and MERGE_OVERRIDE.get((name, t)) == "dom+min":
                triple = [(rac, v[0], "resolved"), (dom, v[1], "superimposed on its partner"),
                          (mino, v[1], "superimposed on its partner")]
            elif len(v) == 2:
                triple = [(rac, v[0], "superimposed on the dominant isomer"),
                          (dom, v[0], "superimposed on the racemic trace"), (mino, v[1], "resolved")]
            else:
                raise RuntimeError(f"panel {name} t={t}: {len(v)} markers")
            closure = sum(x[1] for x in triple[1:]) / triple[0][1]
            print(f"   t={t:>3} h  " + "  ".join(f"{n}={c:8.2f}" for n, c, _ in triple)
                  + f"   (isomers)/racemic = {closure:.3f}")
            rows += [dict(analyte=n, time_h=t, conc_nM=round(c, 3), resolution=r, panel=name)
                     for n, c, r in triple]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["analyte", "time_h", "conc_nM", "resolution", "panel"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} points to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
