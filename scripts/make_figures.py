"""Publication figures for Manuscript_V19 (main Figs 3-8) and Supplementary_V19 (Figs S1-S11).
Reads only results/NHANES42_RUN/{tables,predictions}; writes PNG (600 dpi) + PDF to results/figures_v19/."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, precision_recall_curve

RUN = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
T = lambda n: pd.read_csv(RUN / "tables" / n)
PR = lambda n: pd.read_csv(RUN / "predictions" / n)

# validated reference categorical slots (light mode), fixed order; text never wears series colour
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2, GRID = "#b4b4b4", "#191919", "#666666", "#e6e6e6"
DIV_NEG, DIV_POS = "#257de0", "#ec4647"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42})
POP = {"FULL": "Full cohort", "SCREENED": "Screened cohort"}
NAME = {"LGBM": "LightGBM", "XGB": "XGBoost", "RF": "Random forest", "GBM": "Gradient boosting", "SVM": "SVM",
        "FT": "FT-style network", "LR_unweighted": "Logistic regression", "LR_balanced": "Logistic regression (balanced)",
        "STACK": "Six-model stack", "ADA_partial": "Partial ADA-type score", "LR_age_BMI_waist": "LR: age, BMI, waist",
        "LR_nonlab": "LR: non-laboratory", "LGBM_nonlab": "LightGBM: non-laboratory", "LR_top15": "LR: top 15",
        "LGBM_top15": "LightGBM: top 15"}
MODELS = ["LGBM", "XGB", "RF", "GBM", "SVM", "FT", "LR_unweighted", "LR_balanced", "STACK"]
KEY = {"STACK": (C1, "-"), "LGBM": (C2, "--"), "LR_unweighted": (C3, ":")}
RACE = {"1": "Mexican American", "2": "Other Hispanic", "3": "Non-Hispanic White", "4": "Non-Hispanic Black",
        "6": "Non-Hispanic Asian", "7": "Other/multiracial"}


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("wrote", name)


def panel_tag(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


auc = T("T03_discrimination.csv").set_index(["population", "model"])

# ---------------------------------------------------------------- Fig 3: ROC and PR
fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.4))
for c, pop in enumerate(["FULL", "SCREENED"]):
    d = PR(f"cycleL_main_{pop}.csv"); y = d.y.to_numpy()
    for m in [m for m in MODELS if m not in KEY] + list(KEY):
        col, ls = KEY.get(m, (GREY, "-")); lw = 1.6 if m in KEY else 0.7; z = 3 if m in KEY else 1
        f, t, _ = roc_curve(y, d[m]); p, r, _ = precision_recall_curve(y, d[m])
        a = auc.loc[(pop, m)]
        lab = f"{NAME[m]} ({a.auc:.3f})" if m in KEY else None
        axs[0, c].plot(f, t, color=col, ls=ls, lw=lw, zorder=z, label=lab)
        axs[1, c].plot(r, p, color=col, ls=ls, lw=lw, zorder=z, label=f"{NAME[m]} ({a.ap:.3f})" if m in KEY else None)
    axs[0, c].plot([0, 1], [0, 1], color=INK2, lw=0.6, ls=(0, (2, 2)))
    axs[1, c].axhline(y.mean(), color=INK2, lw=0.6, ls=(0, (2, 2)))
    axs[0, c].set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    axs[1, c].set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1.01))
    axs[0, c].set_title(f"ROC, {POP[pop].lower()} (n = {len(y):,}; {int(y.sum())} positive)")
    axs[1, c].set_title(f"Precision–recall, {POP[pop].lower()}")
    for r in range(2):
        grid(axs[r, c]); h, l = axs[r, c].get_legend_handles_labels()
        h.append(Line2D([], [], color=GREY, lw=0.7)); l.append("Other five learners")
        if r == 1: h.append(Line2D([], [], color=INK2, lw=0.6, ls=(0, (2, 2)))); l.append(f"Prevalence ({y.mean():.3f})")
        axs[r, c].legend(h, l, loc="lower right" if r == 0 else "upper right",
                         title="ROC-AUC" if r == 0 else "Average precision", title_fontsize=7.5)
for k, ax in enumerate(axs.flat): panel_tag(ax, "abcd"[k])
fig.tight_layout(); save(fig, "Fig3_ROC_PR")

# ---------------------------------------------------------------- Fig 4: confusion matrices
ops = T("T04_operating_points.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    o = ops[(ops.population == pop) & (ops.model == "STACK") & (ops.rule == "spec90")].iloc[0]
    M = np.array([[o.TP, o.FN], [o.FP, o.TN]], float)
    rowp = M / M.sum(1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#1c5fa8"])
    ax.imshow(rowp, cmap=cmap, vmin=0, vmax=1)
    lab = [["True positive", "False negative"], ["False positive", "True negative"]]
    for i in range(2):
        for j in range(2):
            dark = rowp[i, j] > 0.55
            ax.text(j, i - 0.12, f"{int(M[i, j]):,}", ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if dark else INK)
            ax.text(j, i + 0.2, f"{lab[i][j]}\n{100 * rowp[i, j]:.1f}% of row", ha="center", va="center", fontsize=7,
                    color="white" if dark else INK2)
    ax.set_xticks([0, 1], ["Predicted positive", "Predicted negative"]); ax.set_yticks([0, 1], ["HbA1c ≥6.5%", "HbA1c <6.5%"])
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(f"{POP[pop]} (threshold {o.threshold:.4f})", fontsize=8.5)
    panel_tag(ax, tag)
fig.tight_layout(); save(fig, "Fig4_confusion")

# ---------------------------------------------------------------- Fig 5: calibration
bins = T("T06b_reliability_bins.csv"); cal = T("T06_calibration.csv").set_index(["population", "model"])
fig = plt.figure(figsize=(7.0, 4.0)); gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], hspace=0.22)
for c, pop in enumerate(["FULL", "SCREENED"]):
    ax = fig.add_subplot(gs[0, c]); axh = fig.add_subplot(gs[1, c], sharex=ax)
    lim = 1.0 if pop == "FULL" else 0.5  # 0.5 keeps the single LightGBM bin near 0.43 in view
    ax.plot([0, lim], [0, lim], color=INK2, lw=0.6, ls=(0, (2, 2)))
    top = 0
    for m, col, mk, ls, mfc in (("LGBM", C2, "s", "--", "white"), ("STACK", C1, "o", "-", C1)):
        b = bins[(bins.population == pop) & (bins.model == m) & (bins.n > 0)]
        k = b.obs_rate * b.n; z = 1.96; n = b.n
        ctr = (k + z * z / 2) / (n + z * z); hw = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
        off = -0.012 * lim if m == "STACK" else 0.012 * lim  # dodge so the two models' points and CIs do not overlap
        top = max(top, float((ctr + hw).max()))
        ax.errorbar(b.mean_pred + off, b.obs_rate, yerr=[b.obs_rate - (ctr - hw), (ctr + hw) - b.obs_rate], fmt=mk,
                    ls=ls, color=col, ms=4, lw=1.1, elinewidth=0.7, capsize=1.5, capthick=0.7, mfc=mfc, mec=col, mew=0.9,
                    zorder=3 if m == "STACK" else 2, label=f"{'Stack' if m == 'STACK' else NAME[m]} (ECE {cal.loc[(pop, m)].ece10:.4f})")
        if m == "STACK":
            axh.bar(b.mean_pred, b.n, width=0.06 * lim, color=C1, alpha=0.85)
            for x_, n_ in zip(b.mean_pred, b.n):
                axh.text(x_, n_ * 1.15, f"{int(n_):,}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set(xlim=(-0.04 * lim, lim), ylim=(0, min(1.0, top + 0.03)), ylabel="Observed proportion")
    ax.set_title(f"{POP[pop]} (stack O/E {cal.loc[(pop, 'STACK')].O_E:.2f})"); grid(ax)
    h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], loc="upper left")
    plt.setp(ax.get_xticklabels(), visible=False)
    axh.set_yscale("log"); axh.set_ylim(1, 5e5); axh.set_ylabel("n (stack)"); axh.set_xlabel("Mean predicted probability")
    grid(axh, "y"); panel_tag(ax, "ab"[c])
fig.text(0.01, -0.02, "Ten equal-width bins; vertical bars are Wilson 95% CIs for the observed proportion; empty bins omitted.",
         fontsize=7, color=INK2)
save(fig, "Fig5_calibration")

# ---------------------------------------------------------------- forest helper
def forest(ax, labels, est, lo, hi, color=C1, ref=None, hollow=None, xlabel=""):
    yy = np.arange(len(labels))[::-1]
    hollow = np.zeros(len(labels), bool) if hollow is None else np.asarray(hollow)
    for y_, e, l, h, ho in zip(yy, est, lo, hi, hollow):
        if np.isfinite(l): ax.plot([l, h], [y_, y_], color=color, lw=1.2, solid_capstyle="round")
        ax.plot(e, y_, "o", ms=4.5, mfc="white" if ho else color, mec=color, mew=1.0, zorder=3)
    if ref is not None: ax.axvline(ref, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(yy, labels); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_xlabel(xlabel)
    return yy

# ---------------------------------------------------------------- Fig 6: survey weighted
sw = T("T08_survey_weighted.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, stat, ttl, tag in zip(axs, ["auc", "ap"], ["Survey-weighted ROC-AUC", "Survey-weighted average precision"], "ab"):
    labs, rows = [], []
    for pop in ["FULL", "SCREENED"]:
        for m in ["STACK", "LGBM"]:
            r = sw[(sw.population == pop) & (sw.model == m) & (sw.statistic == stat)].iloc[0]
            labs.append(f"{POP[pop]}: {NAME[m]}"); rows.append(r)
    yy = np.arange(len(rows))[::-1]
    for y_, r, lab in zip(yy, rows, labs):
        col = C1 if "stack" in lab else C2
        ax.plot([r.ci_lo, r.ci_hi], [y_, y_], color=col, lw=1.4); ax.plot(r.estimate, y_, "o" if col == C1 else "s", color=col, ms=5, mec="white", mew=0.6)
        ax.text(r.ci_hi, y_ + 0.18, f" {r.estimate:.3f} ({r.ci_lo:.3f}–{r.ci_hi:.3f})", fontsize=6.8, color=INK2, va="bottom")
    ax.set_yticks(yy, labs); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_title(ttl); panel_tag(ax, tag)
    ax.set_xlabel("Estimate (95% CI)")
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlim(0.82, 0.96) if stat == "auc" else ax.set_xlim(0.0, 0.75)
fig.tight_layout(); save(fig, "Fig6_survey_weighted")

# ---------------------------------------------------------------- Fig 7: subgroup sensitivity
sg = T("T11_subgroups_weighted.csv"); sg["level"] = sg.level.astype(str)
VARS = [("sex", "Sex", {"Female": "Female", "Male": "Male"}), ("age", "Age, years", {"18-39": "18–39", "40-59": "40–59", "60+": "≥60"}),
        ("bmi", "BMI, kg/m²", {"<25": "<25", "25-<30": "25–<30", ">=30": "≥30", "missing": "Missing"}),
        ("race_ethnicity_code", "Race/ethnicity", RACE),
        ("eGFR_CKDEPI2021", "eGFR, mL/min/1.73 m²", {">=60": "≥60", "<60": "<60", "missing": "Missing"})]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 6.2))
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    d = sg[(sg.population == pop) & (sg.statistic == "sensitivity")]
    labels, est, lo, hi, hollow, heads, npos = [], [], [], [], [], [], []
    for var, head, lv in VARS:
        heads.append(len(labels)); npos.append(0); labels.append(head); est.append(np.nan); lo.append(np.nan); hi.append(np.nan); hollow.append(False)
        for k, v in lv.items():
            r = d[(d.variable == var) & (d.level == k)]
            if r.empty: continue
            r = r.iloc[0]
            npos.append(int(r.denominator)); labels.append(f"   {v}"); est.append(r.estimate); lo.append(r.ci_lo); hi.append(r.ci_hi); hollow.append(not r.reportable_ci)
    yy = np.arange(len(labels))[::-1]
    for i, (y_, e, l, h, ho) in enumerate(zip(yy, est, lo, hi, hollow)):
        if i in heads: continue
        if np.isfinite(l): ax.plot([l, h], [y_, y_], color=C1, lw=1.2)
        ax.plot(e, y_, "o", ms=4.3, mfc="white" if ho else C1, mec=C1, mew=1.0, zorder=3)
        ax.text(1.02, y_, f"{npos[i]}", va="center", fontsize=6.8, color=INK2, transform=ax.get_yaxis_transform())
    overall = sw[(sw.population == pop) & (sw.model == "STACK") & (sw.statistic == "sensitivity")].estimate.iloc[0]
    ax.axvline(overall, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(overall + 0.01, -0.9, f"overall {overall:.2f}", fontsize=6.8, color=INK2, ha="left")
    ax.set_yticks(yy, labels); ax.tick_params(axis="y", length=0)
    for t in ax.get_yticklabels():
        if not t.get_text().startswith(" "): t.set_fontweight("bold")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-1.3, len(labels) - 0.5); grid(ax, "x"); ax.set_xlabel("Survey-weighted sensitivity (95% CI)")
    ax.set_title(POP[pop], pad=4); ax.text(1.02, len(labels) - 0.7, "n+", fontsize=6.8, color=INK2, transform=ax.get_yaxis_transform())
    panel_tag(ax, tag)
fig.text(0.01, -0.01, "Open circles: interval withheld (fewer than 20 positive participants, or estimate at 0 or 1). n+, positive participants.",
         fontsize=7, color=INK2)
fig.tight_layout(); save(fig, "Fig7_subgroup_sensitivity")

# ---------------------------------------------------------------- Fig 8: stack component ablation
ab = T("T14_stack_component_ablation.csv")
VL = {"without_LGBM": "Without LightGBM", "without_XGB": "Without XGBoost", "without_RF": "Without random forest",
      "without_GBM": "Without gradient boosting", "without_SVM": "Without SVM", "without_FT": "Without FT-style network",
      "simple_average": "Simple average of six"}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    d = ab[ab.population == pop].set_index("variant").loc[list(VL)]
    forest(ax, [VL[v] for v in d.index], d.delta_auc * 1000, d.ci_lo * 1000, d.ci_hi * 1000, ref=0,
           xlabel="Change in ROC-AUC × 10³ (paired DeLong 95% CI)")
    ax.set_title(f"{POP[pop]} (stack ROC-AUC {d.auc_ref.iloc[0]:.4f})"); panel_tag(ax, tag)
fig.tight_layout(); save(fig, "Fig8_component_ablation")

# ================================================================ supplementary
FEAT = {"RIDAGEYR": "Age", "RIAGENDR": "Sex", "RIDRETH3": "Race/ethnicity", "DMDEDUC2": "Education", "INDFMPIR": "Income-to-poverty ratio",
        "BMXWT": "Weight", "BMXHT": "Height", "BMXBMI": "BMI", "BMXWAIST": "Waist circumference", "WAIST_BMI_RATIO": "Waist/BMI ratio",
        "OBESE": "Obesity", "ABD_OBESITY": "Abdominal obesity", "SBP_MEAN": "Systolic BP", "DBP_MEAN": "Diastolic BP",
        "BPXPLS": "Pulse rate", "PULSE_PRESSURE": "Pulse pressure", "MAP": "Mean arterial pressure", "HYPERTENSION": "Hypertension",
        "LBXTC": "Total cholesterol", "HDL": "HDL cholesterol", "TC_HDL_RATIO": "TC/HDL ratio", "LBXSATSI": "ALT", "LBXSASSI": "AST",
        "LBXSGTSI": "GGT", "LBXSCR": "Creatinine", "LBXSUA": "Uric acid", "LBXSAL": "Albumin", "LBXSCLSI": "Chloride",
        "LBXSNASI": "Sodium", "LBXSKSI": "Potassium", "LBXWBCSI": "White cell count", "LBXRBCSI": "Red cell count",
        "LBXHGB": "Hemoglobin", "LBXHCT": "Hematocrit", "LBXPLTSI": "Platelets", "LBXLYPCT": "Lymphocytes (%)", "LBXRDW": "RDW",
        "SMQ020": "Ever smoked", "MCQ160F": "Stroke", "MCQ160B": "Heart failure", "MCQ160C": "Coronary heart disease",
        "MCQ160D": "Angina"}


def hbars(fname, df, val, ttl, xlabel, err=None):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.9))
    for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
        d = df[df.population == pop].nlargest(15, val).iloc[::-1]
        ax.barh([FEAT.get(f, f) for f in d.feature], d[val], color=C1, height=0.68,
                xerr=None if err is None else d[err], error_kw=dict(lw=0.7, ecolor=INK2))
        ax.set_title(POP[pop]); ax.set_xlabel(xlabel); ax.tick_params(axis="y", length=0); grid(ax, "x"); panel_tag(ax, tag)
    fig.tight_layout(); save(fig, fname)


hbars("FigS1_SHAP", T("T26_shap_importance.csv"), "mean_abs_shap_log_odds", "", "Mean |SHAP| (log-odds), top 15")
pm = T("T26b_permutation_importance.csv"); hbars("FigS2_permutation", pm[pm.model == "LGBM"], "auc_drop_mean", "",
                                                 "ROC-AUC drop when permuted (mean ± SD, 5 repeats)", err="auc_drop_sd")

# S3 group ablation: facet by model (no more than 3 hues on one plot)
ga = T("T15_predictor_group_ablation.csv"); GM = ["LGBM", "XGB", "LR_unweighted", "LR_balanced"]
GN = {"demographics": "Demographics", "anthropometry": "Anthropometry", "blood_pressure": "Blood pressure", "lipids": "Lipids",
      "liver_enzymes": "Liver enzymes", "electrolytes": "Electrolytes", "hematology": "Hematology", "smoking": "Smoking",
      "medical_history": "Medical history"}
fig, axs = plt.subplots(2, 4, figsize=(7.2, 5.0), sharey=True)
for r, pop in enumerate(["FULL", "SCREENED"]):
    for c, m in enumerate(GM):
        d = ga[(ga.population == pop) & (ga.model == m)].set_index("removed_group").loc[list(GN)]
        forest(axs[r, c], list(GN.values()), d.delta_auc * 100, d.ci_lo * 100, d.ci_hi * 100, ref=0)
        axs[r, c].set_title(f"{NAME[m]}", fontsize=8)
        if r == 1: axs[r, c].set_xlabel("ΔROC-AUC × 10²")
    axs[r, 0].text(-1.25, 1.04, POP[pop], transform=axs[r, 0].transAxes, fontweight="bold", fontsize=9)
fig.tight_layout(); save(fig, "FigS3_group_ablation")

# S4/S5 decision curves
dc = T("T09_decision_curve.csv")
for fname, w in (("FigS4_decision_curve", "unweighted"), ("FigS5_decision_curve_weighted", "survey_weighted")):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
        d = dc[(dc.population == pop) & (dc.weighting == w)]
        ax.plot(d.threshold, d.treat_all, color=GREY, lw=1.2, label="Treat all")
        ax.axhline(0, color=INK, lw=0.7, label="Treat none")
        for m, col, ls in (("STACK", C1, "-"), ("LGBM", C2, "--"), ("LR_nonlab", C3, ":"), ("LR_age_BMI_waist", C4, "-.")):
            ax.plot(d.threshold, d[m], color=col, ls=ls, lw=1.4, marker="o", ms=2.5, label=NAME[m])
        top = d[["STACK", "LGBM"]].max().max(); ax.set_ylim(min(-0.02, -0.15 * top), top * 1.15)
        ax.set(xlabel="Threshold probability", ylabel="Net benefit"); ax.set_title(POP[pop]); grid(ax); panel_tag(ax, tag)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0)); save(fig, fname)

# S6 referral
rf = T("T10_referral_budgets.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    for m, col, ls, mk in (("STACK", C1, "-", "o"), ("LGBM", C2, "--", "s"), ("LR_nonlab", C3, ":", "^"), ("LR_age_BMI_waist", C4, "-.", "D")):
        d = rf[(rf.population == pop) & (rf.model == m)]
        ax.plot(100 * d.referral_fraction, 100 * d.sensitivity, color=col, ls=ls, marker=mk, ms=4, lw=1.4, mec="white", mew=0.5, label=NAME[m])
    ax.set(xlabel="Participants flagged (%)", xticks=[5, 10, 20, 30], ylim=(0, 100)); ax.set_title(POP[pop]); grid(ax); panel_tag(ax, tag)
axs[0].set_ylabel("Positive participants captured (%)"); axs[1].legend(loc="lower right"); fig.tight_layout(); save(fig, "FigS6_referral")

# S7 seeds
sd = T("T18_seed_robustness.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    for k, (s, col, mk) in enumerate(((42, C1, "o"), (123, C2, "s"), (2024, C3, "^"))):
        d = sd[(sd.population == pop) & (sd.seed == s)].set_index("model").loc[MODELS[::-1]]
        ax.plot(d.auc, np.arange(len(d)) + (k - 1) * 0.18, mk, color=col, ms=4.5, mec="white", mew=0.5, label=f"Seed {s}")
    ax.set_yticks(range(len(MODELS)), [NAME[m] for m in MODELS[::-1]]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cycle-L ROC-AUC"); ax.set_title(POP[pop]); grid(ax, "x"); panel_tag(ax, tag)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0)); save(fig, "FigS7_seeds")

# S8 forward
fw = T("T19_forward_cycle.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    for k, ((tr, te), col, mk) in enumerate(((("G", "H"), C1, "o"), (("GH", "I"), C2, "s"), (("GHI", "J"), C3, "^"))):
        d = fw[(fw.population == pop) & (fw.train == tr) & (fw.test == te)].set_index("model").loc[MODELS[::-1]]
        trl = {"G": "G", "GH": "G–H", "GHI": "G–I"}[tr]
        ax.plot(d.auc, np.arange(len(d)) + (k - 1) * 0.18, mk, color=col, ms=4.5, mec="white", mew=0.5, label=f"{trl} → {te}")
    ax.set_yticks(range(len(MODELS)), [NAME[m] for m in MODELS[::-1]]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("ROC-AUC in the test cycle"); ax.set_title(POP[pop]); grid(ax, "x"); panel_tag(ax, tag)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0), title="Training cycles → test cycle", title_fontsize=7.5); save(fig, "FigS8_forward")

# S9 missingness
ms = T("T23_predictor_missingness.csv"); ms = ms[ms.statistic == "auc"]
fig, ax = plt.subplots(figsize=(5.2, 2.6))
labs, est, lo, hi, cols = [], [], [], [], []
for pop in ["FULL", "SCREENED"]:
    for m in ["STACK", "LGBM"]:
        for g, gl in (("complete", "complete data"), ("any_missing", "≥1 predictor missing")):
            r = ms[(ms.population == pop) & (ms.model == m) & (ms.group == g)].iloc[0]
            labs.append(f"{POP[pop]}, {NAME[m]}: {gl} (n+ {int(r.n_pos)})"); est.append(r.estimate); lo.append(r.ci_lo); hi.append(r.ci_hi)
            cols.append(C1 if m == "STACK" else C2)
yy = np.arange(len(labs))[::-1]
for y_, e, l, h, col in zip(yy, est, lo, hi, cols):
    ax.plot([l, h], [y_, y_], color=col, lw=1.2); ax.plot(e, y_, "o" if col == C1 else "s", color=col, ms=4.5, mec="white", mew=0.5)
ax.set_yticks(yy, labs); ax.tick_params(axis="y", length=0); grid(ax, "x"); ax.set_xlim(0.6, 1.0)
ax.set_xlabel("Survey-weighted ROC-AUC (95% CI)"); save(fig, "FigS9_missingness")

# S10 distribution shift: diverging SMD
sh = T("T25_distribution_shift.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.2), sharex=True)
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    d = sh[sh.population == pop].copy(); d["a"] = d.SMD_L_vs_GJ.abs(); d = d.nlargest(15, "a").iloc[::-1]
    ax.barh([FEAT.get(f, f) for f in d.feature], d.SMD_L_vs_GJ, color=np.where(d.SMD_L_vs_GJ > 0, DIV_POS, DIV_NEG), height=0.68)
    ax.axvline(0, color=INK2, lw=0.6)
    for v in (-0.1, 0.1): ax.axvline(v, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.set_xlabel("SMD, cycle L minus G–J"); ax.set_title(POP[pop]); ax.tick_params(axis="y", length=0); grid(ax, "x"); panel_tag(ax, tag)
fig.text(0.01, -0.02, "Fifteen largest absolute standardized mean differences; dashed lines mark ±0.1. Red: higher in cycle L; blue: lower.",
         fontsize=7, color=INK2)
fig.tight_layout(); save(fig, "FigS10_distribution_shift")

# S11 all paired differences
pc = T("T05_paired_comparisons.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
order = [m for m in MODELS if m != "STACK"] + ["LGBM_top15", "LR_top15", "LGBM_nonlab", "LR_nonlab", "LR_age_BMI_waist", "ADA_partial"]
for ax, pop, tag in zip(axs, ["FULL", "SCREENED"], "ab"):
    d = pc[pc.population == pop].copy(); d["m"] = d.comparison.str.replace("STACK minus ", "")
    d = d.set_index("m").loc[order]
    yy = forest(ax, [NAME[m] for m in order], d.delta_auc, d.ci_lo, d.ci_hi, ref=0,
                hollow=(d.p_holm >= 0.05).to_numpy(), xlabel="ΔROC-AUC, stack minus comparator (95% CI)")
    ax.axhline(yy[len(MODELS) - 2] - 0.5, color=GRID, lw=0.8)
    ax.set_title(POP[pop]); panel_tag(ax, tag)
fig.text(0.01, -0.02, "Filled: Holm-adjusted p < 0.05 within family (standalone learners; simpler comparators). Open: not significant.",
         fontsize=7, color=INK2)
fig.tight_layout(); save(fig, "FigS11_paired_differences")
