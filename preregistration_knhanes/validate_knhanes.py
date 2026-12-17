"""Path B: external validation of the locked NHANES models in KNHANES (protocol Sections 5-10).

Usage
  python validate_knhanes.py --count-only DATA_DIR                 # pooling rule (Section 9): prints N and events per year only
  python validate_knhanes.py DATA_DIR LOCKED_DIR OUT_DIR [--years 2016-2024] [--boot 2000]
                             [--cost-hba1c X --cost-panel Y]        # unit costs, same currency (Section 7, economics)

DATA_DIR holds the KNHANES basic DB files, one per year: HN16_ALL.sas7bdat ... HN24_ALL.sas7bdat (.csv also accepted,
with a column `year`). Nothing is refitted; every threshold, constant and coefficient comes from LOCKED_DIR.
"""
import sys, os, re, json, argparse, glob
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("locked", nargs="?"); ap.add_argument("out", nargs="?")
ap.add_argument("--count-only", action="store_true"); ap.add_argument("--years", default="2016-2024")
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=2027)
ap.add_argument("--cost-hba1c", type=float); ap.add_argument("--cost-panel", type=float)
A = ap.parse_args()
y0, y1 = map(int, A.years.split("-"))
assert y0 >= 2016, "uric acid is measured from 2016 (protocol Section 9)"

# ---------------------------------------------------------------- read and harmonize (protocol Appendix A)
COLS = ["year", "age", "sex", "edu", "ho_incm", "HE_ht", "HE_wt", "HE_BMI", "HE_wc", "HE_sbp", "HE_dbp", "HE_mPLS", "HE_PLS_30",
        "HE_chol", "HE_HDL_st2", "HE_TG", "HE_ast", "HE_alt", "HE_crea", "HE_Uacid", "HE_WBC", "HE_RBC", "HE_HB", "HE_HCT", "HE_Bplt",
        "BS1_1", "DI3_dg", "DI5_dg", "DI6_dg", "DI1_2", "DE1_dg", "DE1_31", "DE1_32", "HE_prg", "HE_HbA1c",
        "HE_DMfh1", "HE_DMfh2", "HE_DMfh3", "wt_itvex", "kstrata", "psu"]


def read_year(path):
    if path.lower().endswith(".csv"):
        d = pd.read_csv(path)
    else:
        d = pd.read_sas(path) if path.lower().endswith(".sas7bdat") else pd.read_spss(path)
        d["year"] = 2000 + int(re.search(r"HN(\d\d)", os.path.basename(path), re.I).group(1))
    low = {c.lower(): c for c in COLS}
    d.columns = [low.get(str(c).lower(), c) for c in d.columns]   # SAS/SPSS files may differ in case
    for c in COLS:
        if c not in d.columns: d[c] = np.nan          # e.g. HE_TG or family history absent in a test file
    return d[COLS]


files = sorted(glob.glob(os.path.join(A.data, "*")))
files = [f for f in files if re.search(r"(HN\d\d_ALL\.(sas7bdat|sav)|\.csv)$", f, re.I)]
raw = pd.concat([read_year(f) for f in files], ignore_index=True)
raw = raw[(raw.year >= y0) & (raw.year <= y1)]

code = lambda s, yes: np.where(s.isin(yes), 1.0, np.where(s.isin([0, 1, 2, 3]), 0.0, np.nan))   # 8/9 = not applicable / unknown
d = pd.DataFrame({"year": raw.year})
d["RIDAGEYR"] = raw.age
d["MALE"] = (raw.sex == 1).astype(float)
d["COLLEGE"] = np.where(raw.edu == 4, 1.0, np.where(raw.edu.isin([1, 2, 3]), 0.0, np.nan))
d["INC_Q"] = raw.ho_incm.where(raw.ho_incm.isin([1, 2, 3, 4]))
d["BMXHT"], d["BMXWT"], d["BMXBMI"], d["BMXWAIST"] = raw.HE_ht, raw.HE_wt, raw.HE_BMI, raw.HE_wc
d["SBP_MEAN"], d["DBP_MEAN"] = raw.HE_sbp, raw.HE_dbp
d["BPXPLS"] = raw.HE_mPLS.where(raw.HE_mPLS.notna(), raw.HE_PLS_30 * 2)
d["LBXTC"], d["HDL"] = raw.HE_chol, raw.HE_HDL_st2
d["LBXSASSI"], d["LBXSATSI"] = raw.HE_ast, raw.HE_alt
d["LBXSCR"], d["LBXSUA"] = raw.HE_crea, raw.HE_Uacid
d["LBXWBCSI"], d["LBXRBCSI"], d["LBXHGB"], d["LBXHCT"], d["LBXPLTSI"] = raw.HE_WBC, raw.HE_RBC, raw.HE_HB, raw.HE_HCT, raw.HE_Bplt
d["SMOKE_EVER"] = np.where(raw.BS1_1 == 2, 1.0, np.where(raw.BS1_1.isin([1, 3]), 0.0, np.nan))   # 2 = >=5 packs (100 cigarettes)
d["STROKE"] = code(raw.DI3_dg, [1])
mi, an = code(raw.DI5_dg, [1]), code(raw.DI6_dg, [1])
d["IHD"] = np.where((mi == 1) | (an == 1), 1.0, np.where((mi == 0) & (an == 0), 0.0, np.nan))
d["KNOWN_DM"] = np.where((raw.DE1_dg == 1) | (raw.DE1_31 == 1) | (raw.DE1_32 == 1), 1.0,
                         np.where(raw.DE1_dg == 0, 0.0, np.nan))
d["HBA1C"], d["TG"] = raw.HE_HbA1c, raw.HE_TG
d["FAMHX"] = np.where((raw[["HE_DMfh1", "HE_DMfh2", "HE_DMfh3"]] == 1).any(axis=1), 1.0, 0.0)
d["BP_MED"] = raw.DI1_2.isin([1, 2, 3, 4]).astype(float)
d["W"] = raw.wt_itvex
d["CLUSTER"] = raw.year.astype(int).astype(str) + "_" + raw.kstrata.astype(str) + "_" + raw.psu.astype(str)
d = d[(d.RIDAGEYR >= 20) & d.HBA1C.notna() & (raw.HE_prg != 1)].reset_index(drop=True)
d["y"] = (d.HBA1C >= 6.5).astype(int)
d["W"] = d.W / (y1 - y0 + 1)                       # pooled-year weight (KNHANES guidebook: divide by the number of years)

if A.count_only:
    s = d[d.KNOWN_DM == 0].groupby("year").y.agg(N="size", events="sum")
    print(s.to_string()); print("cumulative from latest year:"); print(s[::-1].cumsum().to_string())
    sys.exit(0)

os.makedirs(A.out, exist_ok=True)
rng = np.random.default_rng(A.seed)


# ---------------------------------------------------------------- locked models
def rcs(v, knots):
    t1, t2, t3 = knots
    p = lambda u: np.clip(u, 0, None) ** 3
    return (p(v - t1) - p(v - t2) * (t3 - t1) / (t3 - t2) + p(v - t3) * (t2 - t1) / (t3 - t2)) / (t3 - t1) ** 2


def preprocess(x, B):
    x = x[B["base"] + B["binary"]].copy()
    for k in B["base"]: x[k] = x[k].fillna(B["const"]["median"][k])
    for k in B["binary"]: x[k] = x[k].fillna(B["const"]["mode"][k])
    x["PULSE_PRESSURE"] = x.SBP_MEAN - x.DBP_MEAN
    x["MAP"] = x.DBP_MEAN + (x.SBP_MEAN - x.DBP_MEAN) / 3
    x["WAIST_BMI_RATIO"] = x.BMXWAIST / x.BMXBMI
    x["TC_HDL_RATIO"] = x.LBXTC / x.HDL
    x["OBESE"] = (x.BMXBMI >= 30).astype(float)
    x["ABD_OBESITY"] = np.where(x.MALE == 1, x.BMXWAIST > 102, x.BMXWAIST > 88).astype(float)
    x["HYPERTENSION"] = ((x.SBP_MEAN >= 130) | (x.DBP_MEAN >= 80)).astype(float)
    return x[B["features"]]


def score(x, B):
    X = preprocess(x, B)
    XD = X.copy()
    for k in B["spline"]: XD[k + "_rcs"] = rcs(X[k].to_numpy(float), B["const"]["knots"][k])
    m = B["LR_RCS"]; p_lr = m["model"].predict_proba(m["scaler"].transform(XD[m["columns"]]))[:, 1]
    m = B["LR15"]; p15 = m["model"].predict_proba(m["scaler"].transform(X[m["features"]]))[:, 1]
    m = B["LGBM"]; r = np.clip(m["model"].predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    p_gb = m["platt"].predict_proba(np.log(r / (1 - r)).reshape(-1, 1))[:, 1]
    return {"LR_RCS": p_lr, "LR15": p15, "LGBM": p_gb}


# ---------------------------------------------------------------- guideline rules (protocol Section 6)
def rules(x, uspstf_bmi=23.0):
    age, bmi = x.RIDAGEYR, x.BMXBMI
    risk = ((bmi >= 23) | np.where(x.MALE == 1, x.BMXWAIST >= 90, x.BMXWAIST >= 85) | (x.SBP_MEAN >= 140) | (x.DBP_MEAN >= 90)
            | (x.BP_MED == 1) | (x.HDL < 35) | (x.TG >= 250) | (x.FAMHX == 1))
    return {"USPSTF": (age.between(35, 70) & (bmi >= uspstf_bmi)).to_numpy(),
            "ADA_age35": (age >= 35).to_numpy(),
            "KDA": ((age >= 35) | ((age >= 19) & risk)).to_numpy(),          # KDA 2025 Rec. 2.1; risk factors measurable in KNHANES
            "Age35_BMI": ((age >= 35) & (bmi >= uspstf_bmi)).to_numpy()}


def topk(p, k):
    s = np.zeros(len(p), bool); s[np.argsort(-p, kind="stable")[:k]] = True; return s


def tests_saved_same_yield(p, y, rule, w=None):
    """Fraction of the rule's tests saved when the model, ranking from the highest score, finds as many cases as the rule."""
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(-p, kind="stable"); ctp = np.cumsum(w[o] * (y[o] == 1)); cn = np.cumsum(w[o])
    need = (w * (rule & (y == 1))).sum()
    k = np.searchsorted(ctp, need - 1e-9)
    return 1 - cn[min(k, len(cn) - 1)] / (w * rule).sum()


def sel_stats(s, y, w=None):
    w = np.ones(len(y)) if w is None else w
    tp = (w * (s & (y == 1))).sum(); nsel = (w * s).sum(); pos = (w * (y == 1)).sum()
    return dict(selected=nsel, frac=nsel / w.sum(), TP=tp, sens=tp / pos, ppv=tp / nsel if nsel else np.nan,
                tests_per_case=nsel / tp if tp else np.nan)


def calib(p, y):
    lp = np.log(p / (1 - p))
    a = 0.0
    for _ in range(50):                               # calibration-in-the-large: intercept with offset lp
        q = 1 / (1 + np.exp(-(a + lp))); a += (y - q).sum() / (q * (1 - q)).sum()
    slope = LogisticRegression(C=1e8, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0, 0]
    return a, slope


def estimands(x, P, B, w=None):
    """All Section 7 estimands for one (re)sample; returns a flat dict."""
    y = x.y.to_numpy(); R = rules(x); out = {}
    for name, s in R.items():
        for k, v in sel_stats(s, y, w).items(): out[f"{name}|{k}"] = v
    for m, p in P.items():
        s = p >= B["thresholds"][m]
        for k, v in sel_stats(s, y, w).items(): out[f"{m}_locked|{k}"] = v
        out[f"{m}|ratio_tests_per_case_vs_USPSTF"] = out[f"{m}_locked|tests_per_case"] / out["USPSTF|tests_per_case"]
        for name, r in R.items():
            sm = topk(p, int(r.sum()))
            st = sel_stats(sm, y, w)
            out[f"{m}_vol_{name}|sens"] = st["sens"]; out[f"{m}_vol_{name}|tests_per_case"] = st["tests_per_case"]
            out[f"{m}_vol_{name}|sens_diff"] = st["sens"] - out[f"{name}|sens"]
            out[f"{m}_yield_{name}|tests_saved"] = tests_saved_same_yield(p, y, r, w)
        out[f"{m}|auc"] = roc_auc_score(y, p, sample_weight=w)
        out[f"{m}|ap"] = average_precision_score(y, p, sample_weight=w)
    return out


def cluster_boot(x, P, B, weighted):
    cl = x.CLUSTER.to_numpy(); yr = x.year.to_numpy()
    by_year = {t: np.unique(cl[yr == t]) for t in np.unique(yr)}
    idx_of = pd.Series(np.arange(len(x))).groupby(cl).apply(np.array).to_dict()
    reps = []
    for b in range(A.boot):
        pick = np.concatenate([rng.choice(v, len(v), replace=True) for v in by_year.values()])   # PSUs within year
        ii = np.concatenate([idx_of[c] for c in pick])
        xb = x.iloc[ii].reset_index(drop=True); Pb = {m: p[ii] for m, p in P.items()}
        if xb.y.nunique() < 2: continue
        reps.append(estimands(xb, Pb, B, xb.W.to_numpy() if weighted else None))
    return pd.DataFrame(reps)


def summarize(point, reps):
    rows = [dict(estimand=k, estimate=v, lo=np.nanpercentile(reps[k], 2.5), hi=np.nanpercentile(reps[k], 97.5)) for k, v in point.items()]
    return pd.DataFrame(rows)


def net_benefit(p, y, ts):
    n = len(y); r = []
    for t in ts:
        s = p >= t; tp = (s & (y == 1)).sum(); fp = (s & (y == 0)).sum()
        r.append(dict(threshold=t, nb_model=tp / n - fp / n * t / (1 - t), nb_treat_all=y.mean() - (1 - y.mean()) * t / (1 - t)))
    return r


def egfr(x):                                              # CKD-EPI 2021, creatinine only
    k = np.where(x.MALE == 1, 0.9, 0.7); a = np.where(x.MALE == 1, -0.302, -0.241)
    sc = x.LBXSCR / k
    return 142 * np.minimum(sc, 1) ** a * np.maximum(sc, 1) ** -1.2 * 0.9938 ** x.RIDAGEYR * np.where(x.MALE == 1, 1, 1.012)


# ---------------------------------------------------------------- analyses
log = {"years": [y0, y1], "files": [os.path.basename(f) for f in files], "boot": A.boot, "seed": A.seed}
for pop in ["SCREENED", "FULL"]:
    B = joblib.load(os.path.join(A.locked, f"locked_{pop}.joblib"))
    x = d if pop == "FULL" else d[d.KNOWN_DM == 0]
    x = x.reset_index(drop=True)
    P = score(x, B); y = x.y.to_numpy()
    log[pop] = dict(n=int(len(x)), events=int(y.sum()), n_clusters=int(x.CLUSTER.nunique()))
    for weighted in [False, True]:
        tag = f"{pop}_{'weighted' if weighted else 'unweighted'}"
        pt = estimands(x, P, B, x.W.to_numpy() if weighted else None)
        summarize(pt, cluster_boot(x, P, B, weighted)).to_csv(os.path.join(A.out, f"estimands_{tag}.csv"), index=False)
    cal = [dict(model=m, citl=calib(np.clip(p, 1e-6, 1 - 1e-6), y)[0], slope=calib(np.clip(p, 1e-6, 1 - 1e-6), y)[1],
                mean_pred=p.mean(), observed=y.mean()) for m, p in P.items()]
    pd.DataFrame(cal).to_csv(os.path.join(A.out, f"calibration_{pop}.csv"), index=False)
    pd.DataFrame([dict(model=m, **r) for m, p in P.items() for r in net_benefit(p, y, np.round(np.arange(0.02, 0.201, 0.01), 2))]
                 ).to_csv(os.path.join(A.out, f"net_benefit_{pop}.csv"), index=False)
    pd.DataFrame({"y": y, "year": x.year, "W": x.W, **P}).to_csv(os.path.join(A.out, f"predictions_{pop}.csv"), index=False)

    # fairness: sensitivity and missed cases by age group and sex (Section 7)
    grp = pd.cut(x.RIDAGEYR, [19, 39, 59, 69, 200], labels=["20-39", "40-59", "60-69", ">=70"]).astype(str)
    R = rules(x); S = {"LR_RCS_locked": P["LR_RCS"] >= B["thresholds"]["LR_RCS"], **R,
                       **{f"LR_RCS_vol_{k}": topk(P["LR_RCS"], int(v.sum())) for k, v in R.items()}}
    fr = []
    for gname, g in [("age", grp), ("sex", np.where(x.MALE == 1, "male", "female"))]:
        for lev in np.unique(g):
            m_ = (g == lev) & (y == 1)
            for sname, s in S.items():
                fr.append(dict(group=gname, level=lev, strategy=sname, positives=int(m_.sum()), found=int((s & m_).sum()),
                               missed=int((~s & m_).sum()), sens=(s & m_).sum() / max(m_.sum(), 1)))
    pd.DataFrame(fr).to_csv(os.path.join(A.out, f"fairness_{pop}.csv"), index=False)

    # economics: cost per case found (Section 7); scenario (a) labs on record, (b) panel bought for screening
    if A.cost_hba1c is not None:
        ec = []
        for sname, s in S.items():
            st = sel_stats(s, y)
            a_ = st["selected"] * A.cost_hba1c / st["TP"]
            b_ = (a_ + (len(y) * A.cost_panel / st["TP"] if (A.cost_panel is not None and sname.startswith("LR_RCS")) else 0))
            for f in (0.5, 1.0, 2.0):                    # one-way sensitivity on unit costs
                ec.append(dict(strategy=sname, cost_factor=f, cost_per_case_a=a_ * f, cost_per_case_b=b_ * f))
        pd.DataFrame(ec).to_csv(os.path.join(A.out, f"economics_{pop}.csv"), index=False)

    # prespecified sensitivity analyses (Section 10), point estimates of the primary estimands
    if pop == "SCREENED":
        sa = []
        def prim(xx, PP, tag, uspstf_bmi=23.0, m="LR_RCS", BB=None):
            BB = B if BB is None else BB
            yy = xx.y.to_numpy(); RR = rules(xx, uspstf_bmi)
            lk = sel_stats(PP[m] >= BB["thresholds"][m], yy); us = sel_stats(RR["USPSTF"], yy)
            sa.append(dict(analysis=tag, n=len(yy), events=int(yy.sum()), auc=roc_auc_score(yy, PP[m]),
                           P1_ratio=lk["tests_per_case"] / us["tests_per_case"],
                           P2_tests_saved_vs_ADA=tests_saved_same_yield(PP[m], yy, RR["ADA_age35"])))
        prim(x, P, "primary")
        BF = joblib.load(os.path.join(A.locked, "locked_FULL.joblib")); xf = d.reset_index(drop=True)
        prim(xf, score(xf, BF), "full population", BB=BF)
        cc = x[x[B["base"] + B["binary"]].notna().all(axis=1)].reset_index(drop=True); prim(cc, score(cc, B), "complete cases")
        prim(x, P, "USPSTF BMI >= 25", uspstf_bmi=25.0)
        ok = ~(((x.MALE == 1) & (x.LBXHGB < 13)) | ((x.MALE == 0) & (x.LBXHGB < 12)) | (egfr(x) < 60))
        xo = x[ok.to_numpy()].reset_index(drop=True); prim(xo, score(xo, B), "excluding anemia or eGFR<60")
        prim(x, P, "LightGBM in place of LR", m="LGBM")
        # multiple imputation (20 imputations, chained equations on the base measurements); estimates averaged
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        mi_rows = []
        for i in range(20):
            imp = IterativeImputer(sample_posterior=True, random_state=A.seed + i, max_iter=10)
            xi = x.copy(); xi[B["base"]] = imp.fit_transform(x[B["base"]])
            prim(xi, score(xi, B), f"MI {i}"); mi_rows.append(sa.pop())
        m_ = pd.DataFrame(mi_rows)
        sa.append(dict(analysis="multiple imputation (mean of 20)", n=len(x), events=int(y.sum()), auc=m_.auc.mean(),
                       P1_ratio=m_.P1_ratio.mean(), P2_tests_saved_vs_ADA=m_.P2_tests_saved_vs_ADA.mean()))
        pd.DataFrame(sa).to_csv(os.path.join(A.out, "sensitivity_analyses.csv"), index=False)

json.dump(log, open(os.path.join(A.out, "run_log.json"), "w"), indent=1)
print(json.dumps(log, indent=1))
print("validation complete")
