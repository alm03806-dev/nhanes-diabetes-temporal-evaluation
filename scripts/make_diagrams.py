"""Shortened Fig 1 (participant flow) and Fig 2 (study workflow) mock-ups. Writes PNG (600 dpi) + PDF."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "pdf.fonttype": 42, "savefig.dpi": 600})
INK, INK2 = "#191919", "#555555"
BLUE_H, BLUE_F, BLUE_E = "#3aa6f0", "#e3f4fd", "#257de0"
ORNG_H, ORNG_F, ORNG_E = "#f7b955", "#fdebdc", "#e0782f"


def box(ax, x, y, w, h, text, fc, ec, lw=1.0, dashed=False, size=9, weight="normal", r=0.12):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=(0, (2, 1.5)) if dashed else "-"))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight=weight, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0,
                                                        mutation_scale=9))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.05)
    plt.close(fig); print("wrote", name)


# ============================================================ Fig 1: participant flow
fig, ax = plt.subplots(figsize=(7.2, 5.6)); ax.set_xlim(0, 14.4); ax.set_ylim(0, 11.2); ax.axis("off")
PANELS = [
    (0.1, "Development: 2011–2018 (cycles G–J)", BLUE_H, BLUE_F, BLUE_E,
     [["Adults ≥18 years", "n = 23,825"], ["Non-pregnant adults", "n = 23,578"],
      ["Full cohort", "n = 21,475", "HbA1c ≥6.5%: 2,646 (12.3%)"], ["Screened cohort", "n = 17,889", "HbA1c ≥6.5%: 489 (2.7%)"]],
     [["Excluded", "Pregnant: 247"], ["Excluded", "No HbA1c: 2,103"], ["Not screened", "Diagnosed: 3,123", "Uncertain: 463"]]),
    (7.3, "Evaluation: 2021–2023 (cycle L)", ORNG_H, ORNG_F, ORNG_E,
     [["Adults ≥18 years", "n = 8,153"], ["Non-pregnant adults", "n = 8,112"],
      ["Full cohort", "n = 5,965", "HbA1c ≥6.5%: 721 (12.1%)"], ["Screened cohort", "n = 4,888", "HbA1c ≥6.5%: 107 (2.2%)"]],
     [["Excluded", "Pregnant: 41"], ["Excluded", "No HbA1c: 2,147"], ["Not screened", "Diagnosed: 905", "Uncertain: 172"]]),
]


def lines(ax, x, ytop, rows, sizes, step):
    for i, t in enumerate(rows):
        ax.text(x, ytop - step * i, t, ha="center", va="center", fontsize=sizes[0] if i == 0 else sizes[1],
                fontweight="bold" if i == 0 else "normal", color=INK)


for x0, title, hc, fc, ec, mains, excl in PANELS:
    W = 7.0
    ax.add_patch(Rectangle((x0, 0.1), W, 11.0, fc="white", ec=INK2, lw=0.8))
    ax.add_patch(Rectangle((x0, 10.35), W, 0.75, fc=hc, ec=INK2, lw=0.8))
    ax.text(x0 + W / 2, 10.72, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    cx, ex = x0 + 2.25, x0 + 5.7
    ys = [9.3, 6.85, 4.25, 1.3]
    hs = [0.3 + 0.42 * len(m) for m in mains]
    for y, h, rows in zip(ys, hs, mains):
        box(ax, cx, y, 4.0, h, "", fc, ec, lw=1.1)
        lines(ax, cx, y + 0.21 * (len(rows) - 1), rows, (9.5, 8.5), 0.42)
    for k in range(3):
        y_top, y_bot = ys[k] - hs[k] / 2, ys[k + 1] + hs[k + 1] / 2
        arrow(ax, cx, y_top, cx, y_bot)
        ym = (y_top + y_bot) / 2
        ax.plot([cx, ex - 1.2], [ym, ym], color=INK, lw=1.0); arrow(ax, ex - 1.4, ym, ex - 1.2, ym)
        rows = excl[k]; eh = 0.3 + 0.36 * len(rows)
        box(ax, ex, ym, 2.4, eh, "", "white", INK2, lw=0.9, dashed=True, r=0.05)
        lines(ax, ex, ym + 0.18 * (len(rows) - 1), rows, (8, 7.8), 0.36)
save(fig, "Fig1_flow_short")

# ============================================================ Fig 2: workflow
fig, ax = plt.subplots(figsize=(7.7, 4.2)); ax.set_xlim(0, 15.4); ax.set_ylim(0, 8.4); ax.axis("off")
LEFT = [("NHANES 2011–2018 (G–J)", "Development data, n = 21,475", "#d9f2fb", "#2a9bc4"),
        ("42 non-glycemic predictors", "No HbA1c or glucose inputs", "#d9f2fb", "#2a9bc4"),
        ("8 models + calibrated stack", "Tuned on development data only", "#ece6fb", "#6a4ce2"),
        ("Models and thresholds locked", "Before cycle L was loaded", "#e8eef5", "#34495e"),
        ("NHANES 2021–2023 (L)", "Held-out evaluation, n = 5,965", "#fde3e0", "#e0605a")]
ys = np.linspace(7.55, 0.95, 5)
for (t, s, fc, ec), y in zip(LEFT, ys):
    box(ax, 2.3, y, 4.4, 1.05, "", fc, ec, lw=1.1)
    ax.text(2.3, y + 0.17, t, ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)
    ax.text(2.3, y - 0.24, s, ha="center", va="center", fontsize=7.6, color=INK2)
for a, b in zip(ys[:-1], ys[1:]):
    arrow(ax, 2.3, a - 0.525, 2.3, b + 0.525)
# padlock glyph on the lock box
lx, ly = 4.75, ys[3] - 0.05
ax.add_patch(Rectangle((lx - 0.17, ly - 0.2), 0.34, 0.26, fc="#f2a600", ec=INK, lw=0.7))
ax.add_patch(matplotlib.patches.Arc((lx, ly + 0.06), 0.24, 0.3, theta1=0, theta2=180, color=INK, lw=0.9))
# connector to evaluation block
ax.plot([4.5, 5.0], [ys[4], ys[4]], color=INK, lw=1.0); ax.plot([5.0, 5.0], [ys[4], 4.2], color=INK, lw=1.0)
arrow(ax, 5.0, 4.2, 5.25, 4.2)
ax.add_patch(FancyBboxPatch((5.25, 0.25), 10.05, 7.9, boxstyle="round,pad=0,rounding_size=0.18", fc="white", ec=INK2, lw=0.9))

PAN = [("1", "Temporal validation", "#d6f3f6", "#14a3b8", ["ROC", "Calibration"], "Performance on later-period data"),
       ("2", "Errors at fixed thresholds", "#fbe1e1", "#c75050", ["TP/FP/FN/TN", "Full vs screened"], "PPV and false positives"),
       ("3", "Survey-weighted analysis", "#fff0d6", "#e09a1a", ["Weighted AUC", "Subgroups"], "Population-level estimates"),
       ("4", "Sensitivity analyses", "#ddf2e7", "#2e9a6a", ["Missing data", "Selection", "Outcome", "Models"], "Robustness of findings")]
pos = [(5.45, 4.35), (10.45, 4.35), (5.45, 0.45), (10.45, 0.45)]; PW, PH = 4.65, 3.55


def glyph(ax, kind, x, y, col):
    s = 0.55
    if kind == "ROC":
        t = np.linspace(0, 1, 50); ax.plot(x - s + 2 * s * t, y - s + 2 * s * (1 - (1 - t) ** 3), color=col, lw=1.3)
        ax.plot([x - s, x + s], [y - s, y + s], color=INK2, lw=0.6, ls=(0, (2, 2)))
        ax.plot([x - s, x - s, x + s], [y + s, y - s, y - s], color=INK, lw=0.8)
    elif kind == "Calibration":
        t = np.linspace(0, 1, 6); ax.plot(x - s + 2 * s * t, y - s + 2 * s * (t ** 1.2), "o-", color=col, lw=1.1, ms=2.5)
        ax.plot([x - s, x + s], [y - s, y + s], color=INK2, lw=0.6, ls=(0, (2, 2)))
        ax.plot([x - s, x - s, x + s], [y + s, y - s, y - s], color=INK, lw=0.8)
    elif kind == "TP/FP/FN/TN":
        for i, (lab, f) in enumerate((("TP", "white"), ("FN", "white"), ("FP", col), ("TN", "white"))):
            xx, yy = x - s + (i % 2) * s, y - (i // 2) * s
            ax.add_patch(Rectangle((xx, yy), s, s, fc=f, ec=col, lw=0.9))
            ax.text(xx + s / 2, yy + s / 2, lab, ha="center", va="center", fontsize=7.5, color="white" if f != "white" else INK)
    elif kind == "Full vs screened":
        for k, (dx, h) in enumerate(((-0.3, 1.0), (0.3, 0.35))):
            ax.add_patch(Rectangle((x + dx - 0.2, y - s), 0.4, 2 * s * h, fc=col if k == 0 else "white", ec=col, lw=0.9))
        ax.plot([x - s - 0.1, x + s + 0.1], [y - s, y - s], color=INK, lw=0.8)
    elif kind == "Weighted AUC":
        glyph(ax, "ROC", x, y, col)
    elif kind == "Subgroups":
        for k, (e, w) in enumerate(((0.1, 0.25), (-0.2, 0.35), (0.25, 0.2))):
            yy = y + s - 0.05 - k * 0.5; ax.plot([x + e - w, x + e + w], [yy, yy], color=col, lw=1.1)
            ax.plot(x + e, yy, "o", color=col, ms=3.5)
        ax.plot([x, x], [y - s, y + s], color=INK2, lw=0.6, ls=(0, (2, 2)))


for (num, head, fc, ec, items, desc), (px, py) in zip(PAN, pos):
    ax.add_patch(FancyBboxPatch((px, py), PW, PH, boxstyle="round,pad=0,rounding_size=0.15", fc=fc, ec=ec, lw=1.0))
    ax.add_patch(Rectangle((px, py + PH - 0.7), PW, 0.7, fc=ec, ec=ec, lw=0))
    ax.add_patch(matplotlib.patches.Circle((px + 0.42, py + PH - 0.35), 0.24, fc="white", ec="white"))
    ax.text(px + 0.42, py + PH - 0.35, num, ha="center", va="center", fontsize=9, fontweight="bold", color=ec)
    ax.text(px + 0.8, py + PH - 0.35, head, ha="left", va="center", fontsize=8.2, fontweight="bold", color="white")
    if len(items) == 2:
        for k, it in enumerate(items):
            gx = px + PW * (0.25 + 0.5 * k)
            glyph(ax, it, gx, py + 1.95, ec)
            ax.text(gx, py + 1.05, it, ha="center", va="center", fontsize=8, color=INK)
    else:
        for k, it in enumerate(items):
            gx = px + PW * (0.27 + 0.46 * (k % 2)); gy = py + 2.3 - 0.9 * (k // 2)
            ax.add_patch(FancyBboxPatch((gx - 0.92, gy - 0.32), 1.84, 0.64, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc="white", ec=ec, lw=0.9))
            ax.text(gx, gy, it, ha="center", va="center", fontsize=8, color=INK)
    ax.plot([px + 0.3, px + PW - 0.3], [py + 0.72, py + 0.72], color=ec, lw=0.6, alpha=0.6)
    ax.text(px + PW / 2, py + 0.38, desc, ha="center", va="center", fontsize=8, style="italic", color=INK2)
save(fig, "Fig2_workflow_short")
