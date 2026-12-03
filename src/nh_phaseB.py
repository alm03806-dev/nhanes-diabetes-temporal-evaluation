"""Phase B: evaluation of the locked artefacts on cycle L (no fitting, tuning or threshold selection on L,
except the explicitly labelled model-updating analysis)."""
import json, platform, sys, time, zipfile, importlib.metadata
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, scipy.stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from nh_engine import *

RULES = ["spec90", "spec95", "kappa"]


def boot_idx(y, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            yield i


def pct(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) > 10 else (np.nan, np.nan)


def basic(y, p):
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "brier": brier_score_loss(y, p)}


def calib(y, p):
    a, s = calibration_intercept_slope(y, p)
    return {"brier": brier_score_loss(y, p), "ece10": ece_equal_width(y, p), "citl": a, "slope": s,
            "mean_pred": float(np.mean(p)), "observed": float(np.mean(y)), "O_E": float(np.mean(y) / np.mean(p))}


def net_benefit(y, flag, t, w=None):
    w = np.ones(len(y)) if w is None else w
    return float((w[flag & (y == 1)].sum() - w[flag & (y == 0)].sum() * t / (1 - t)) / w.sum())


class Eval:
    def __init__(self, run, L, design, B):
        self.run, self.L, self.B, self.cfg = run, L.reset_index(drop=True), B, run.cfg
        assert set(L.SEQN) <= set(design.SEQN)
        self.design = design.reset_index(drop=True)
        self.mult, self.df_design, _ = rao_wu_multipliers(design.SDMVSTRA, design.SDMVPSU, run.cfg["N_SURVEY_REP"], 2026)
        self.pos = pd.Series(np.arange(len(design)), index=design.SEQN)
        self.P, self.D = {}, {}
        for name, b in B.items():
            if name.startswith("time_"):
                continue
            pop = "DXONLY" if name == "dxonly" else name.split("_")[1]
            d = subset(self.L, pop).reset_index(drop=True)
            self.D[name] = d
            self.P[name] = b.predict(d)
            self.P[name].assign(y=d.Target.to_numpy(int)).to_csv(run.out / "predictions" / f"cycleL_{name}.csv", index=False)

    def main(self, pop):
        n = f"main_{pop}"
        return self.B[n], self.D[n], self.P[n], self.D[n].Target.to_numpy(int)

    def comparators(self, pop):
        """label -> (probabilities, frozen spec90 threshold), all aligned with the main population."""
        out = {}
        for name, m, label in [(f"score_{pop}", "ADA_partial", "ADA_partial"),
                               (f"red_{pop}_age_bmi_waist", "LR_unweighted", "LR_age_BMI_waist"),
                               (f"red_{pop}_nonlab", "LR_unweighted", "LR_nonlab"),
                               (f"red_{pop}_nonlab", "LGBM", "LGBM_nonlab"),
                               (f"red_{pop}_top15", "LR_unweighted", "LR_top15"),
                               (f"red_{pop}_top15", "LGBM", "LGBM_top15")]:
            out[label] = (self.P[name][m].to_numpy(), self.B[name].thr(m))
        return out

    # ------------------------------------------------------------ survey helper
    def survey(self, seqn, fn, weight="WTPH2YR"):
        """fn(weights) -> dict of statistics. Domain estimation on the full design frame with paired replicates."""
        i = self.pos.loc[seqn].to_numpy()
        w = self.design[weight].to_numpy()[i]
        est = fn(w)
        reps = [fn(w * m[i]) for m in self.mult]
        t = sps.t.ppf(0.975, self.df_design)
        rows = []
        for k, v in est.items():
            r = np.array([x[k] for x in reps], float)
            se = float(np.nanstd(r, ddof=1))
            lo, hi = v - t * se, v + t * se
            bounded = not k.startswith(("delta", "nb"))
            if bounded and 0 < v < 1:      # logit-scale t interval keeps limits inside (0,1)
                lg = np.log(v / (1 - v)); h = t * se / (v * (1 - v))
                lo, hi = 1 / (1 + np.exp(-(lg - h))), 1 / (1 + np.exp(-(lg + h)))
            rows.append({"statistic": k, "estimate": v, "se": se, "ci_lo": lo, "ci_hi": hi, "design_df": self.df_design})
        return rows

    @staticmethod
    def wmetrics(y, p, thr, w):
        def ratio(a, b):
            den = w[b].sum()
            return float(w[a].sum() / den) if den > 0 else np.nan
        out = {}
        ok = w[y == 1].sum() > 0 and w[y == 0].sum() > 0
        out["auc"] = roc_auc_score(y, p, sample_weight=w) if ok else np.nan
        out["ap"] = average_precision_score(y, p, sample_weight=w) if ok else np.nan
        out["brier"] = float(np.average((p - y) ** 2, weights=w)) if w.sum() > 0 else np.nan
        f = p >= thr
        out["sensitivity"] = ratio((y == 1) & f, y == 1)
        out["specificity"] = ratio((y == 0) & ~f, y == 0)
        out["ppv"] = ratio((y == 1) & f, f)
        out["prevalence"] = ratio(y == 1, np.ones(len(y), bool))
        return out

    # ------------------------------------------------------------ tables
    def cohorts_and_features(self, dev_all):
        rows = []
        for pop in ["FULL", "SCREENED", "DXONLY"]:
            for lab, d in (("G-J", subset(dev_all, pop)), ("L", subset(self.L, pop))):
                rows.append({"population": pop, "period": lab, "n": len(d), "n_pos": int(d.Target.sum()),
                             "prevalence": d.Target.mean(), "median_age": d.RIDAGEYR.median()})
        self.run.table("T01_cohorts", rows)
        grp = {f: g for g, fs in GROUPS.items() for f in fs}
        self.run.table("T02_predictor_registry", [{"order": i + 1, "feature": f, "group": grp[f],
                        "missing_pct_GJ": 100 * dev_all[f].isna().mean(), "missing_pct_L": 100 * self.L[f].isna().mean()}
                        for i, f in enumerate(FEATURES)])

    def performance(self):
        perf, ops, cal, bins, paired, rec = [], [], [], [], [], []
        N = self.cfg["N_BOOT"]
        for pop in POPS:
            b, d, P, y = self.main(pop)
            models = list(P.columns[1:])
            idx = list(boot_idx(y, N, 42))
            for m in models:
                p = P[m].to_numpy()
                a, lo, hi, _ = auc_ci_delong(y, p)
                br = pct([brier_score_loss(y[i], p[i]) for i in idx]); ap = pct([average_precision_score(y[i], p[i]) for i in idx])
                perf.append({"population": pop, "model": m, "n": len(y), "n_pos": int(y.sum()), "auc": a, "auc_lo": lo,
                             "auc_hi": hi, "ap": average_precision_score(y, p), "ap_lo": ap[0], "ap_hi": ap[1],
                             "brier": brier_score_loss(y, p), "brier_lo": br[0], "brier_hi": br[1]})
                for rule in RULES:
                    t = b.thr(m, rule)
                    r = metrics_at_threshold(y, p, t)
                    for k, (num, den) in {"sensitivity": (r["TP"], r["TP"] + r["FN"]), "specificity": (r["TN"], r["TN"] + r["FP"]),
                                          "PPV": (r["TP"], r["TP"] + r["FP"]), "NPV": (r["TN"], r["TN"] + r["FN"])}.items():
                        r[k + "_lo"], r[k + "_hi"] = wilson_ci(num, den)
                    ops.append({"population": pop, "model": m, "rule": rule, **r})
                c = {"population": pop, "model": m, **calib(y, p)}
                boots = [calib(y[i], p[i]) for i in idx[:self.cfg["N_BOOT_CAL"]]]
                for k in ("ece10", "citl", "slope", "O_E"):
                    c[k + "_lo"], c[k + "_hi"] = pct([x[k] for x in boots])
                cal.append(c)
                bins += [{"population": pop, "model": m, **r} for r in reliability_bins(y, p)]
            others = {m: (P[m].to_numpy(), None) for m in models if m != "STACK"}
            others.update(self.comparators(pop))
            s = P.STACK.to_numpy()
            fam = []
            for name, (q, _) in others.items():
                r = delong_paired(y, q, s)
                dap = pct([average_precision_score(y[i], s[i]) - average_precision_score(y[i], q[i]) for i in idx])
                fam.append({"population": pop, "comparison": f"STACK minus {name}",
                            "family": "learners" if name in models else "comparators", **r,
                            "delta_ap": average_precision_score(y, s) - average_precision_score(y, q),
                            "delta_ap_lo": dap[0], "delta_ap_hi": dap[1]})
            fam = pd.DataFrame(fam)
            for _, g in fam.groupby("family"):
                fam.loc[g.index, "p_holm"] = holm_adjust(g.p_value)
            paired.append(fam)
            # recalibration: (a) map learned on the G-J threshold partition; (b) cross-fitted updating on L
            for m in ("STACK", "LGBM"):
                p = P[m].to_numpy()
                lr = LogisticRegression(penalty=None).fit(logit(b.thr_pred[m]).reshape(-1, 1), b.thr_pred.y)
                qa = lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]
                qb = np.zeros(len(y))
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(p, y):
                    u = LogisticRegression(penalty=None).fit(logit(p[tr]).reshape(-1, 1), y[tr])
                    qb[te] = u.predict_proba(logit(p[te]).reshape(-1, 1))[:, 1]
                for lab, q in (("frozen", p), ("recalibrated_on_GJ_threshold_split", qa),
                               ("UPDATED_using_cycle_L_5fold_crossfit", qb)):
                    rec.append({"population": pop, "model": m, "version": lab, **calib(y, q)})
        self.run.table("T03_discrimination", perf); self.run.table("T04_operating_points", ops)
        self.run.table("T05_paired_comparisons", pd.concat(paired)); self.run.table("T06_calibration", cal)
        self.run.table("T06b_reliability_bins", bins); self.run.table("T07_recalibration", rec)

    def survey_tables(self):
        rows = []
        for pop in POPS:
            b, d, P, y = self.main(pop)
            models = {m: (P[m].to_numpy(), b.thr(m)) for m in P.columns[1:]}
            models.update(self.comparators(pop))
            for m, (p, t) in models.items():
                rows += [{"population": pop, "model": m, **r} for r in
                         self.survey(d.SEQN, lambda w: self.wmetrics(y, p, t, w))]
            s = P.STACK.to_numpy()
            for m in ("LGBM", "GBM", "LR_unweighted"):
                q = P[m].to_numpy()
                rows += [{"population": pop, "model": f"STACK minus {m}", **r} for r in self.survey(
                    d.SEQN, lambda w: {"delta_auc": roc_auc_score(y, s, sample_weight=w) - roc_auc_score(y, q, sample_weight=w)})]
        self.run.table("T08_survey_weighted", rows)

    def decision(self):
        dca, ref = [], []
        ts = [.01, .025, .05, .075, .10, .15, .20, .25, .30]
        for pop in POPS:
            b, d, P, y = self.main(pop)
            probs = {"STACK": P.STACK.to_numpy(), "LGBM": P.LGBM.to_numpy(),
                     "LR_age_BMI_waist": self.comparators(pop)["LR_age_BMI_waist"][0],
                     "LR_nonlab": self.comparators(pop)["LR_nonlab"][0]}
            w = self.design.WTPH2YR.to_numpy()[self.pos.loc[d.SEQN]]
            for t in ts:
                for wl, ww in (("unweighted", None), ("survey_weighted", w)):
                    row = {"population": pop, "weighting": wl, "threshold": t,
                           "treat_all": net_benefit(y, np.ones(len(y), bool), t, ww), "treat_none": 0.0}
                    for m, p in probs.items():
                        row[m] = net_benefit(y, p >= t, t, ww)
                    dca.append(row)
            idx = list(boot_idx(y, self.cfg["N_BOOT"], 51))

            def captured(y_, p_, f):
                k = int(np.ceil(len(y_) * f))
                return y_[np.argsort(-p_, kind="stable")[:k]].sum() / y_.sum()
            for f in (.05, .10, .20, .30):
                for m, p in probs.items():
                    r = {"population": pop, "referral_fraction": f, "model": m, "sensitivity": captured(y, p, f)}
                    if m != "STACK":
                        dd = [captured(y[i], probs["STACK"][i], f) - captured(y[i], p[i], f) for i in idx]
                        r["stack_minus_model"] = captured(y, probs["STACK"], f) - r["sensitivity"]
                        r["diff_lo"], r["diff_hi"] = pct(dd)
                    ref.append(r)
        self.run.table("T09_decision_curve", dca); self.run.table("T10_referral_budgets", ref)

    def subgroups(self):
        rows, diffs = [], []
        for pop in POPS:
            b, d, P, y = self.main(pop)
            p, t = P.STACK.to_numpy(), b.thr("STACK")
            female = d.RIAGENDR.to_numpy() == 2
            k = np.where(female, 0.7, 0.9); a = np.where(female, -0.241, -0.302); r = d.LBXSCR.to_numpy() / k
            egfr = 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.2 * 0.9938 ** d.RIDAGEYR.to_numpy() * np.where(female, 1.012, 1)
            lab = {
                "sex": np.where(female, "Female", "Male"),
                "age": np.select([d.RIDAGEYR < 40, d.RIDAGEYR < 60], ["18-39", "40-59"], "60+"),
                "bmi": np.select([d.BMXBMI.isna(), d.BMXBMI < 25, d.BMXBMI < 30], ["missing", "<25", "25-<30"], ">=30"),
                "race_ethnicity_code": d.RIDRETH3.fillna(-1).astype(int).astype(str).to_numpy(),
                "eGFR_CKDEPI2021": np.select([np.isnan(egfr), egfr < 60], ["missing", "<60"], ">=60")}
            ref = {"sex": "Male", "age": "40-59", "bmi": ">=30", "race_ethnicity_code": "3", "eGFR_CKDEPI2021": ">=60"}
            for var, g in lab.items():
                for level in sorted(set(g)):
                    s = g == level
                    den = {"sensitivity": int((y[s] == 1).sum()), "specificity": int((y[s] == 0).sum()),
                           "ppv": int((p[s] >= t).sum())}

                    def stats(w, s=s):
                        m = self.wmetrics(y, p, t, w * s)
                        return {k: m[k] for k in den}
                    for r_ in self.survey(d.SEQN, stats):
                        n_den = den[r_["statistic"]]
                        if n_den < 20 or not 0 < r_["estimate"] < 1:
                            r_["ci_lo"] = r_["ci_hi"] = np.nan
                        rows.append({"population": pop, "variable": var, "level": level, "n": int(s.sum()),
                                     "denominator": n_den, "reportable_ci": bool(np.isfinite(r_["ci_lo"])), **r_})
                    if level == ref[var] or (g == ref[var]).sum() == 0:
                        continue
                    sref = g == ref[var]

                    def diff(w, s=s, sref=sref):
                        a_, c_ = self.wmetrics(y, p, t, w * s), self.wmetrics(y, p, t, w * sref)
                        return {"delta_" + k: a_[k] - c_[k] for k in den}
                    for r_ in self.survey(d.SEQN, diff):
                        key = r_["statistic"][6:]
                        small = min(den[key], int({"sensitivity": (y[sref] == 1).sum(), "specificity": (y[sref] == 0).sum(),
                                                   "ppv": (p[sref] >= t).sum()}[key])) < 20
                        if small:
                            r_["ci_lo"] = r_["ci_hi"] = np.nan
                        diffs.append({"population": pop, "variable": var, "level": level, "reference": ref[var],
                                      "sparse": small, **r_, "note": "exploratory; no multiplicity adjustment"})
        self.run.table("T11_subgroups_weighted", rows); self.run.table("T11b_subgroup_differences", diffs)

    def outcome_definitions(self):
        b, d, P, y = self.main("FULL")
        el = ((d.HAS_FPG == 1) & (d.WTSAF2YR > 0) & d.Target_COMPOSITE.notna()).to_numpy()
        rows = []
        for m in P.columns[1:]:
            for lab, col in (("HbA1c>=6.5", "Target"), ("HbA1c_or_fasting_glucose", "Target_COMPOSITE")):
                yy, p = d.loc[el, col].to_numpy(int), P.loc[el, m].to_numpy()
                r = metrics_at_threshold(yy, p, b.thr(m))
                rows.append({"model": m, "label": lab, "n": int(el.sum()), "n_pos": int(yy.sum()), **basic(yy, p),
                             "sensitivity": r["sensitivity"], "specificity": r["specificity"]})
        self.run.table("T12_composite_outcome", rows)
        bx, dx, Px = self.B["dxonly"], self.D["dxonly"], self.P["dxonly"]
        yx = dx.Target.to_numpy(int)
        self.run.table("T13_diagnosis_only_population", [{"model": m, "n": len(yx), "n_pos": int(yx.sum()),
                        **basic(yx, Px[m]), **{k: metrics_at_threshold(yx, Px[m], bx.thr(m))[k]
                        for k in ("sensitivity", "specificity", "PPV")}} for m in Px.columns[1:]])

    def ensemble_and_ablations(self):
        comp, grp = [], []
        for pop in POPS:
            b, d, P, y = self.main(pop)
            s = P.STACK.to_numpy()
            variants = {}
            for drop in b.members:
                keep = [m for m in b.members if m != drop]
                meta = fit_meta(b.oof[keep].to_numpy(), b.oof.y.to_numpy(),
                                grouped_folds(subset(self.dev_all, pop).set_index("SEQN", drop=False).loc[b.oof.SEQN],
                                              5, self.cfg["SEED"], b.oof.y.to_numpy()))
                variants[f"without_{drop}"] = meta.predict_proba(logit(P[keep].to_numpy()))[:, 1]
            variants["simple_average"] = P[b.members].mean(axis=1).to_numpy()
            for n, q in variants.items():
                comp.append({"population": pop, "variant": n, **delong_paired(y, s, q), "reference": "STACK"})
            for g, removed in GROUPS.items():
                name = f"abl_{pop}_{g}"
                if name in self.P:
                    Q = self.P[name]
                    for m in Q.columns[1:]:
                        a, c = P[m].to_numpy(), Q[m].to_numpy()
                        r = delong_paired(y, a, c)
                        idx = list(boot_idx(y, self.cfg["N_BOOT"], 42))
                        dap = [average_precision_score(y[i], c[i]) - average_precision_score(y[i], a[i]) for i in idx]
                        row = {"population": pop, "removed_group": g, "removed": ",".join(removed), "model": m, **r,
                               "delta_ap": average_precision_score(y, c) - average_precision_score(y, a),
                               "delta_ap_lo": pct(dap)[0], "delta_ap_hi": pct(dap)[1],
                               "delta_brier": brier_score_loss(y, c) - brier_score_loss(y, a),
                               "sign": "reduced minus 42-predictor model"}
                        grp.append(row)
        self.run.table("T14_stack_component_ablation", comp); self.run.table("T15_predictor_group_ablation", grp)

    def sensitivity(self):
        red, seed_rows, mi = [], [], []
        for pop in POPS:
            b, d, P, y = self.main(pop)
            items = {k: v for k, v in self.comparators(pop).items()}
            items["LGBM_42"] = (P.LGBM.to_numpy(), b.thr("LGBM"))
            items["LR_42"] = (P.LR_unweighted.to_numpy(), b.thr("LR_unweighted"))
            items["STACK_42"] = (P.STACK.to_numpy(), b.thr("STACK"))
            for n, (p, t) in items.items():
                r = metrics_at_threshold(y, p, t)
                red.append({"population": pop, "model": n, **basic(y, p), **{k: r[k] for k in ("sensitivity", "specificity", "PPV")},
                            **{k: v for k, v in calib(y, p).items() if k in ("citl", "slope")}})
            for s in [self.cfg["SEED"]] + list(self.cfg["EXTRA_SEEDS"]):
                Q = P if s == self.cfg["SEED"] else self.P[f"seed_{pop}_{s}"]
                seed_rows += [{"population": pop, "seed": s, "model": m, **basic(y, Q[m])} for m in Q.columns[1:]]
            for m in CHEAP_MODELS:
                avg = np.mean([self.P[f"mice_{pop}_{i}"][m].to_numpy() for i in range(self.cfg["MICE_M"])], axis=0)
                per = [roc_auc_score(y, self.P[f"mice_{pop}_{i}"][m]) for i in range(self.cfg["MICE_M"])]
                mi.append({"population": pop, "model": m, **{"mice_" + k: v for k, v in basic(y, avg).items()},
                           **{"median_impute_" + k: v for k, v in basic(y, P[m]).items()},
                           "mice_auc_min": min(per), "mice_auc_max": max(per), **{("delta_auc_mice_minus_median" if k == "delta_auc" else "delta_auc_" + k): v for k, v in
                           delong_paired(y, P[m].to_numpy(), avg).items() if k in ("delta_auc", "ci_lo", "ci_hi")}})
        self.run.table("T17_reduced_and_simple_models", red); self.run.table("T18_seed_robustness", seed_rows)
        self.run.table("T22_multiple_imputation", mi)

    def missingness_and_selection(self):
        rows = []
        for pop in POPS:
            b, d, P, y = self.main(pop)
            comp = d[FEATURES].notna().all(axis=1).to_numpy()
            for m in ("STACK", "LGBM"):
                p, t = P[m].to_numpy(), b.thr(m)
                for lab, s in (("complete", comp), ("any_missing", ~comp)):
                    rows += [{"population": pop, "model": m, "group": lab, "n": int(s.sum()), "n_pos": int(y[s].sum()), **r}
                             for r in self.survey(d.SEQN, lambda w, s=s: self.wmetrics(y, p, t, w * s))]
                rows += [{"population": pop, "model": m, "group": "complete_minus_missing", **r} for r in self.survey(
                    d.SEQN, lambda w: {"delta_auc": self.wmetrics(y, p, t, w * comp)["auc"] - self.wmetrics(y, p, t, w * ~comp)["auc"]})]
        self.run.table("T23_predictor_missingness", rows)
        f = self.design
        adult = ((f.RIDAGEYR >= 18) & (f.RIDSTATR == 2) & (f.WTMEC2YR > 0)).to_numpy()
        inc = f.SEQN.isin(self.L.SEQN).to_numpy()
        vals = {"age_mean": f.RIDAGEYR.to_numpy(float), "female_share": (f.RIAGENDR == 2).to_numpy(float),
                "age60plus_share": (f.RIDAGEYR >= 60).to_numpy(float)}
        sub = f.SEQN[adult]
        rows = []
        for k, v in vals.items():
            v_, i_ = v[adult], inc[adult]

            def fn(w, v_=v_, i_=i_):
                a = np.average(v_[i_], weights=w[i_]); c = np.average(v_[~i_], weights=w[~i_])
                return {"nb_included": a, "nb_excluded": c, "delta_included_minus_excluded": a - c}  # unbounded scale
            rows += [{"variable": k, "n_included": int(i_.sum()), "n_excluded": int((~i_).sum()), **r,
                      "statistic": r["statistic"].replace("nb_", "mean_")} for r in self.survey(sub, fn, "WTMEC2YR")]
        self.run.table("T24_selection_audit", rows)

    def shift_and_sample_size(self):
        rows = []
        for pop in POPS:
            a, c = subset(self.dev_all, pop), subset(self.L, pop)
            for f in FEATURES:
                x, z = a[f].dropna().to_numpy(float), c[f].dropna().to_numpy(float)
                if f in CATEGORICAL:
                    cats = np.union1d(x, z)
                    e = np.array([(x == v).mean() for v in cats]); o = np.array([(z == v).mean() for v in cats])
                    diff = o - e
                    smd = diff[np.argmax(np.abs(diff))] / np.sqrt(max(np.mean(e * (1 - e) + o * (1 - o)) / 2, 1e-12))
                else:
                    edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
                    edges[0], edges[-1] = -np.inf, np.inf
                    e = np.histogram(x, edges)[0] / len(x); o = np.histogram(z, edges)[0] / len(z)
                    smd = (z.mean() - x.mean()) / np.sqrt((x.var() + z.var()) / 2)
                e, o = np.clip(e, 1e-6, None), np.clip(o, 1e-6, None)
                rows.append({"population": pop, "feature": f, "SMD_L_vs_GJ": smd, "PSI": float(np.sum((o - e) * np.log(o / e))),
                             "type": "categorical (largest level difference)" if f in CATEGORICAL else "continuous (decile PSI)"})
        self.run.table("T25_distribution_shift", rows)
        rows = []
        for pop in POPS:
            b, d, P, y = self.main(pop)
            devpop = subset(self.dev_all, pop).set_index("SEQN").loc[b.dev_ids]
            n, ev, phi = len(devpop), int(devpop.Target.sum()), devpop.Target.mean()
            n_par = len(b.finals["LR_unweighted"].fm.est.coef_[0])
            max_r2 = 1 - np.exp(2 * (phi * np.log(phi) + (1 - phi) * np.log(1 - phi)))
            r2 = 0.15 * max_r2           # conservative anticipated Cox-Snell R2 (Riley et al.)
            need = n_par / ((0.9 - 1) * np.log(1 - r2 / 0.9))
            a, lo, hi, se = auc_ci_delong(y, P.STACK)
            oe_se = np.sqrt((1 - y.mean()) / y.sum())
            rows.append({"population": pop, "dev_n": n, "dev_events": ev, "design_matrix_parameters": n_par,
                         "riley_min_n_shrinkage_0.9_logistic_reference": int(np.ceil(need)),
                         "L_n": len(y), "L_events": int(y.sum()), "L_auc_ci_width": hi - lo,
                         "L_OE": y.mean() / P.STACK.mean(), "L_OE_ci_width": (y.mean() / P.STACK.mean()) * 2 * np.sinh(1.96 * oe_se),
                         "caveat": "regression-based criterion; not a sufficiency proof for tree, SVM or neural models; clustering ignored"})
        self.run.table("T27_sample_size", rows)

    def latency(self):
        rows = []
        b, d, P, y = self.main("FULL")
        for m, cm in list(b.finals.items()):
            cm.predict(d)
            ts = []
            for _ in range(self.cfg["LATENCY_REPEATS"]):
                t = time.perf_counter(); cm.predict(d); ts.append(time.perf_counter() - t)
            rows.append({"model": m, "median_ms_per_1000": 1e6 * np.median(ts) / len(d),
                         "iqr_ms_per_1000": 1e6 * np.subtract(*np.percentile(ts, [75, 25])) / len(d)})
        ts = []
        for _ in range(self.cfg["LATENCY_REPEATS"]):
            t = time.perf_counter(); b.predict(d); ts.append(time.perf_counter() - t)
        rows.append({"model": "STACK", "median_ms_per_1000": 1e6 * np.median(ts) / len(d),
                     "iqr_ms_per_1000": 1e6 * np.subtract(*np.percentile(ts, [75, 25])) / len(d)})
        for r in rows:
            r.update({"device": self.run.device, "cpu": platform.processor() or platform.machine(),
                      "repeats": self.cfg["LATENCY_REPEATS"], "batch_n": len(d), "includes_preprocessing": True})
        self.run.table("T28_latency", rows)

    def run_all(self, dev_all):
        self.dev_all = dev_all
        self.cohorts_and_features(dev_all)
        for fn in (self.performance, self.survey_tables, self.decision, self.subgroups, self.outcome_definitions,
                   self.ensemble_and_ablations, self.sensitivity, self.missingness_and_selection,
                   self.shift_and_sample_size, self.latency):
            self.run.log(f"PHASE B step: {fn.__name__}")
            fn()


CHEAP_MODELS = ["LGBM", "LR_unweighted"]


# ---------------------------------------------------------------- figures
def save(run, fig, folder, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(run.out / folder / f"{name}.{ext}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def forest(ax, labels, est, lo, hi, ref=None):
    yy = np.arange(len(labels))[::-1]
    est, lo, hi = map(lambda a: np.asarray(a, float), (est, lo, hi))
    ax.errorbar(est, yy, xerr=[np.nan_to_num(est - lo).clip(0), np.nan_to_num(hi - est).clip(0)], fmt="o", ms=4, capsize=2)
    ax.set_yticks(yy, labels, fontsize=7)
    if ref is not None:
        ax.axvline(ref, color="grey", ls=":")


def figures(ev):
    run = ev.run
    T = lambda n: pd.read_csv(run.out / "tables" / f"{n}.csv")
    M, S = "figures_main", "figures_supplementary"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    show = ["STACK", "LGBM", "XGB", "LR_unweighted"]
    pops = list(POPS)
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    fc, axc = plt.subplots(1, 2, figsize=(10, 4.5))
    fm, axm = plt.subplots(1, 2, figsize=(8, 3.8))
    for r, pop in enumerate(pops):
        b, d, P, y = ev.main(pop)
        for m in show:
            fpr, tpr, _ = roc_curve(y, P[m]); pr, rc, _ = precision_recall_curve(y, P[m])
            ax[r, 0].plot(fpr, tpr, label=f"{m} ({roc_auc_score(y, P[m]):.3f})")
            ax[r, 1].plot(rc, pr, label=f"{m} ({average_precision_score(y, P[m]):.3f})")
        ax[r, 0].plot([0, 1], [0, 1], ":", c="grey")
        ax[r, 1].axhline(y.mean(), ls=":", c="grey")
        ax[r, 0].set(title=f"{pop}: ROC", xlabel="1 - specificity", ylabel="Sensitivity")
        ax[r, 1].set(title=f"{pop}: precision-recall", xlabel="Recall", ylabel="Precision")
        ax[r, 0].legend(fontsize=7); ax[r, 1].legend(fontsize=7)
        for m in ("STACK", "LGBM"):
            bn = pd.DataFrame(reliability_bins(y, P[m])).query("n > 0")
            axc[r].plot(bn.mean_pred, bn.obs_rate, "o-", label=m)
        axc[r].plot([0, 1], [0, 1], ":", c="grey"); axc[r].legend()
        axc[r].set(title=pop, xlabel="Predicted probability", ylabel="Observed proportion")
        q = metrics_at_threshold(y, P.STACK, b.thr("STACK"))
        cm = np.array([[q["TN"], q["FP"]], [q["FN"], q["TP"]]])
        axm[r].imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                axm[r].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        axm[r].set(title=f"{pop} (frozen spec90)", xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="HbA1c status")
    save(run, fig, M, "Fig1_ROC_PR"); save(run, fc, M, "Fig2_calibration"); save(run, fm, M, "Fig3_confusion")
    dca = T("T09_decision_curve")
    for wt, folder, nm in (("unweighted", M, "Fig4_decision_curve"), ("survey_weighted", S, "FigS_decision_curve_weighted")):
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for r, pop in enumerate(pops):
            z = dca[(dca.population == pop) & (dca.weighting == wt)]
            for m in ["STACK", "LGBM", "LR_age_BMI_waist", "LR_nonlab", "treat_all", "treat_none"]:
                ax[r].plot(z.threshold, z[m], label=m)
            top = z[["STACK", "LGBM"]].to_numpy().max()
            ax[r].set(title=f"{pop} ({wt})", xlabel="Threshold probability", ylabel="Net benefit", ylim=(-0.3 * top, 1.15 * top))
            ax[r].legend(fontsize=7)
        save(run, fig, folder, nm)
    sg = T("T11_subgroups_weighted").query("statistic == 'sensitivity'")
    fig, ax = plt.subplots(1, 2, figsize=(10, 6))
    for r, pop in enumerate(pops):
        z = sg[sg.population == pop]
        forest(ax[r], [f"{a}: {b_} (n+={c})" for a, b_, c in zip(z.variable, z.level, z.denominator)], z.estimate, z.ci_lo, z.ci_hi)
        ax[r].set(title=f"{pop}: weighted sensitivity", xlim=(0, 1))
    save(run, fig, M, "Fig5_subgroup_sensitivity")
    sv = T("T08_survey_weighted")
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    for r, pop in enumerate(pops):
        for c, st in enumerate(("auc", "ap")):
            z = sv[(sv.population == pop) & (sv.statistic == st) & ~sv.model.str.contains("minus")]
            forest(ax[r, c], list(z.model), z.estimate, z.ci_lo, z.ci_hi); ax[r, c].set(title=f"{pop}: weighted {st}")
    save(run, fig, M, "Fig6_survey_weighted")
    # supplementary
    for tab, val, nm, title in (("T26_shap_importance", "mean_abs_shap_log_odds", "FigS_SHAP", "mean |SHAP| (raw log-odds)"),
                                ("T26b_permutation_importance", "auc_drop_mean", "FigS_permutation", "ROC-AUC drop (G-J)")):
        z = T(tab)
        if "model" in z:
            z = z[z.model == "STACK"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        for r, pop in enumerate(pops):
            q = z[z.population == pop].nlargest(15, val)[::-1]
            ax[r].barh(q.feature, q[val]); ax[r].set(title=pop, xlabel=title)
        save(run, fig, S, nm)
    for tab, key, label, nm, model in (("T15_predictor_group_ablation", "delta_auc", "removed_group", "FigS_group_ablation", "LGBM"),
                                       ("T14_stack_component_ablation", "delta_auc", "variant", "FigS_component_ablation", None),
                                       ("T05_paired_comparisons", "delta_auc", "comparison", "FigS_paired_differences", None)):
        z = T(tab)
        if model:
            z = z[z.model == model]
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        for r, pop in enumerate(pops):
            q = z[z.population == pop]
            forest(ax[r], list(q[label]), q[key], q.ci_lo, q.ci_hi, 0); ax[r].set(title=pop, xlabel="Paired ROC-AUC difference")
        save(run, fig, S, nm)
    z = T("T18_seed_robustness").query("model == 'STACK'")
    fig, ax = plt.subplots(figsize=(6, 4))
    for pop in pops:
        q = z[z.population == pop]; ax.plot(q.seed.astype(str), q.auc, "o-", label=pop)
    ax.set(xlabel="Seed", ylabel="STACK ROC-AUC"); ax.legend(); save(run, fig, S, "FigS_seeds")
    z = T("T19_forward_cycle").query("model == 'STACK'")
    fig, ax = plt.subplots(figsize=(6, 4))
    for pop in pops:
        q = z[z.population == pop].sort_values("test")
        ax.plot(q.train + " > " + q.test, q.auc, "o-", label=pop)
    ax.set(ylabel="STACK ROC-AUC", title="Forward-cycle tests"); ax.legend(); save(run, fig, S, "FigS_forward")
    z = T("T25_distribution_shift").query("population == 'FULL'").sort_values("PSI").tail(20)
    fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(z.feature, z.PSI); ax.set(xlabel="PSI (cycle L vs G-J)")
    save(run, fig, S, "FigS_distribution_shift")
    z = T("T02_predictor_registry")
    fig, ax = plt.subplots(figsize=(8, 10)); yy = np.arange(len(z))
    ax.barh(yy - .2, z.missing_pct_GJ, .4, label="G-J"); ax.barh(yy + .2, z.missing_pct_L, .4, label="L")
    ax.set_yticks(yy, z.feature, fontsize=7); ax.invert_yaxis(); ax.legend(); ax.set(xlabel="Missing (%)")
    save(run, fig, S, "FigS_missingness")
    z = T("T10_referral_budgets")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for r, pop in enumerate(pops):
        for m, q in z[z.population == pop].groupby("model"):
            ax[r].plot(100 * q.referral_fraction, q.sensitivity, "o-", label=m)
        ax[r].set(title=pop, xlabel="Referred (%)", ylabel="Sensitivity"); ax[r].legend(fontsize=7)
    save(run, fig, S, "FigS_referral")


# ---------------------------------------------------------------- export
NOTES = """# Run notes (keep with the results)
- Predictors: fixed ordered panel of 42 (tables/T02). The panel was designated BEFORE this run but AFTER earlier
  cycle-L results had been inspected. Cycle L is a later-period hold-out for fitting, tuning, calibration and
  threshold selection in this run; it is NOT an untouched or never-seen hold-out.
- This is a revised analysis protocol (PSU-grouped splits, equal tuning budgets, nested-CV check); the changes were
  also decided after earlier results were known.
- audit/PRE_CYCLE_L_LOCK.json records hashes of every frozen model and threshold before this run opened cycle L.
- Survey inference: Rao-Wu rescaled PSU bootstrap in Python on the 11,933-record design frame, t(df) intervals
  (not the R survey package; describe it this way in Methods).
- Intervals from participant bootstrap and DeLong ignore the survey design. Subgroup, ablation and referral
  analyses are exploratory.
- T07 rows labelled UPDATED_using_cycle_L are model updating, not validation of the frozen model.
- The creatinine / uric acid / albumin group ablation and leave-one-cycle-out tests were not run.
- ADA_partial is not the complete ADA Risk Test. Nested CV covers only the models listed in T21.
"""


def export(run):
    (run.out / "RUN_NOTES.md").write_text(NOTES)
    vers = {}
    for p in ["numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "xgboost", "optuna", "torch", "joblib", "matplotlib"]:
        try:
            vers[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            vers[p] = None
    (run.out / "audit" / "environment.json").write_text(json.dumps(
        {"python": sys.version, "platform": platform.platform(), "device": run.device, "packages": vers}, indent=2))
    (run.out / "audit" / "run_config.json").write_text(json.dumps(run.cfg, indent=2))
    skip = ("cache", "input")
    files = [p for p in sorted(run.out.rglob("*")) if p.is_file() and p.relative_to(run.out).parts[0] not in skip
             and p.name != "FILE_SHA256.csv"]
    pd.DataFrame([{"file": str(p.relative_to(run.out)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
                  for p in files]).to_csv(run.out / "audit" / "FILE_SHA256.csv", index=False)
    files.append(run.out / "audit" / "FILE_SHA256.csv")
    root = run.out.parent
    sets = {"NHANES_MAIN_FIGURES.zip": [p for p in files if p.parent.name == "figures_main"],
            "NHANES_SUPPLEMENTARY_FIGURES.zip": [p for p in files if p.parent.name == "figures_supplementary"],
            "NHANES_ALL_OUTPUTS.zip": files}
    man = []
    for z, fl in sets.items():
        with zipfile.ZipFile(root / z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in fl:
                zf.write(p, p.relative_to(run.out))
        assert zipfile.ZipFile(root / z).testzip() is None and fl
        man.append({"zip": z, "files": len(fl), "bytes": (root / z).stat().st_size, "sha256": sha256_file(root / z)})
    pd.DataFrame(man).to_csv(root / "NHANES_ZIP_MANIFEST.csv", index=False)
    return pd.DataFrame(man)
