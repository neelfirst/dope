"""Matplotlib figures. Imported by the CLI only; the engine does not depend on it."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .units import ANALYTE_LABEL  # noqa: E402

COLORS = {"bup": "#1b2a4a", "ohb": "#c0552f", "thb": "#2f7d6b", "ehb": "#8a6bb5",
          "bup_R": "#1b2a4a", "bup_S": "#6b7a9a",
          "ohb_RR": "#c0552f", "ohb_SS": "#e0a08a",
          "thb_RR": "#2f7d6b", "thb_SS": "#8fc0b4",
          "ehb_SR": "#8a6bb5", "ehb_RS": "#c2b0dd"}
DISCLAIMER = ("Reduced-order research model. Not a dosing tool; no inference of therapeutic "
              "equivalence, efficacy or safety.")


def profile_figure(result, analytes=("bup", "ohb", "thb", "ehb"), observed=None, logy=False,
                   title="", doses=(), ax=None):
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(9, 5.2))
    for a in analytes:
        ax.plot(result.times, result.concentration(a), color=COLORS[a], lw=1.8,
                ls="--" if a.endswith(("_S", "_SS", "_RS")) else "-", label=ANALYTE_LABEL[a])
    if observed:
        for a, (t, c) in observed.items():
            if a in analytes:
                ax.plot(t, c, "o", ms=4.5, mfc="none", mew=1.2, color=COLORS[a],
                        label=f"{ANALYTE_LABEL[a]} (observed)")
    for d in doses:
        ax.axvline(d.time_h, color="0.8", lw=0.7, zorder=0)
    if logy:
        ax.set_yscale("log")
        finite = np.concatenate([result.concentration(a) for a in analytes])
        finite = finite[finite > 0]
        if finite.size:
            ax.set_ylim(max(finite.min(), finite.max() / 1e4), finite.max() * 1.6)
    ax.set_xlabel("time (h)")
    ax.set_ylabel("plasma concentration (nmol/L)")
    ax.set_title(title)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.25, lw=0.5)
    if created:
        fig.text(0.01, 0.01, DISCLAIMER, fontsize=6.5, color="0.45")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        return fig
    return ax.figure


def scenario_figure(results, labels, analyte="bup", logy=False, title=""):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    cmap = plt.get_cmap("viridis")
    for i, (r, lab) in enumerate(zip(results, labels)):
        ax.plot(r.times, r.concentration(analyte), lw=1.8,
                color=cmap(0.1 + 0.75 * i / max(len(results) - 1, 1)), label=lab)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("time (h)")
    ax.set_ylabel(f"{ANALYTE_LABEL[analyte]} (nmol/L)")
    ax.set_title(title or ANALYTE_LABEL[analyte])
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    fig.text(0.01, 0.01, DISCLAIMER, fontsize=6.5, color="0.45")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def validation_grid(studies, predictions, logy=True, ncols=4, title=""):
    n = len(studies)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows), squeeze=False)
    for ax, s in zip(axes.ravel(), studies):
        pred = predictions[s.study_id]
        for a, (t, c) in s.profiles.items():
            ax.plot(t, c, "o", ms=3, mfc="none", mew=0.9, color=COLORS[a])
            ax.plot(t, pred[a], "-", lw=1.3, color=COLORS[a])
        if logy:
            ax.set_yscale("log")
        ax.set_title(s.study_id.replace(" (n=", "\n(n="), fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2, lw=0.4)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.text(0.01, 0.005, DISCLAIMER, fontsize=6.5, color="0.45")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    return fig


def goodness_of_fit_figure(rows, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
    for ax, (attr_p, attr_o, name) in zip(axes, [("auc_pred", "auc_obs", "AUC"),
                                                 ("cmax_pred", "cmax_obs", "Cmax")]):
        lo = min(min(getattr(r, attr_o) for r in rows), min(getattr(r, attr_p) for r in rows))
        hi = max(max(getattr(r, attr_o) for r in rows), max(getattr(r, attr_p) for r in rows))
        span = np.array([lo * 0.6, hi * 1.6])
        ax.plot(span, span, "-", color="0.4", lw=1)
        for factor, style in ((2.0, "--"), (1.25, ":")):
            ax.plot(span, span * factor, style, color="0.7", lw=0.8)
            ax.plot(span, span / factor, style, color="0.7", lw=0.8)
        for a in COLORS:
            sel = [r for r in rows if r.analyte == a]
            if sel:
                ax.plot([getattr(r, attr_o) for r in sel], [getattr(r, attr_p) for r in sel],
                        "o", ms=5, mfc="none", mew=1.2, color=COLORS[a], label=ANALYTE_LABEL[a])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(f"observed {name}"); ax.set_ylabel(f"predicted {name}")
        ax.grid(alpha=0.2, lw=0.4)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title or "Predicted versus observed (dashed = 2-fold, dotted = 1.25-fold)", fontsize=10)
    fig.text(0.01, 0.01, DISCLAIMER, fontsize=6.5, color="0.45")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return fig
