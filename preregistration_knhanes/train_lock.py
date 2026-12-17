"""Path B: develop and lock the NHANES models for external validation in KNHANES.

Usage: python train_lock.py NHANES42_kaggle_dataset.zip pathB_external/locked

Development data: NHANES 2011-2018 (cycles G-J) and August 2021-August 2023 (cycle L), adults aged >=20 years.
Predictors: the 32 variables available with equivalent definitions in both surveys (protocol Appendix A).
Models, fitted separately in the screened (no reported diabetes diagnosis or treatment; primary) and full populations:
  LR_RCS  logistic regression, restricted cubic splines (3 knots) for age, BMI and waist, L2 penalty by grouped CV (primary)
  LGBM    LightGBM, 50 random-search configurations by grouped CV, Platt calibration on out-of-fold predictions
  LR15    logistic regression on the 15 predictors with the largest standardized LR_RCS effects (calculator model)
Locked outputs: model files, preprocessing constants and spec90 thresholds from out-of-fold predictions; SHA-256 manifest.
No KNHANES data is read here.
"""
import sys, os, json, hashlib, zipfile
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
import lightgbm as lgb

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEED = 2026
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- data
z = zipfile.ZipFile(DATA)
gj = pd.read_csv(z.open("NHANES_TRAIN_GtoJ_RAW.csv"))
L = pd.read_csv(z.open("NHANES_VAL_L_RAW.csv"))
gj["W"] = gj.WTMEC8YR_GJ * 4 / 5          # five pooled 2-year cycles: each cycle weight x 1/5
L["W"] = L.WTMEC2YR / 5
d = pd.concat([gj, L], ignore_index=True)
d = d[d.RIDAGEYR >= 20].reset_index(drop=True)
d["GROUP"] = d.CYCLE + "_" + d.SDMVSTRA.astype(int).astype(str) + "_" + d.SDMVPSU.astype(int).astype(str)

# harmonized raw predictors (same construction will be applied to KNHANES)
d["MALE"] = (d.RIAGENDR == 1).astype(float)
d["COLLEGE"] = np.where(d.DMDEDUC2.isin([4, 5]), 1.0, np.where(d.DMDEDUC2.isin([1, 2, 3]), 0.0, np.nan))
d["INC_Q"] = d.groupby("CYCLE").INDFMPIR.transform(lambda s: np.ceil(s.rank(pct=True) * 4).clip(1, 4))   # ties (top-coded 5.0) share a quartile
d["SMOKE_EVER"] = d.SMQ020.map({1: 1.0, 2: 0.0})
d["STROKE"] = d.MCQ160F.map({1: 1.0, 2: 0.0})
c, a = d.MCQ160C.map({1: 1.0, 2: 0.0}), d.MCQ160D.map({1: 1.0, 2: 0.0})
d["IHD"] = np.where((c == 1) | (a == 1), 1.0, np.where((c == 0) & (a == 0), 0.0, np.nan))   # CHD or angina (KNHANES: MI or angina)

BASE = ["RIDAGEYR", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "SBP_MEAN", "DBP_MEAN", "BPXPLS", "LBXTC", "HDL",
        "LBXSATSI", "LBXSASSI", "LBXSCR", "LBXSUA", "LBXWBCSI", "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXPLTSI", "INC_Q"]
BIN = ["MALE", "COLLEGE", "SMOKE_EVER", "STROKE", "IHD"]
DERIVED = ["PULSE_PRESSURE", "MAP", "WAIST_BMI_RATIO", "TC_HDL_RATIO", "OBESE", "ABD_OBESITY", "HYPERTENSION"]
FEATURES = BASE + BIN + DERIVED
assert len(FEATURES) == 32
SPLINE = ["RIDAGEYR", "BMXBMI", "BMXWAIST"]


def derive(x):
    """Derived predictors recomputed from (imputed) measurements; definitions as in the 42-predictor study."""
    x = x.copy()
    x["PULSE_PRESSURE"] = x.SBP_MEAN - x.DBP_MEAN
    x["MAP"] = x.DBP_MEAN + (x.SBP_MEAN - x.DBP_MEAN) / 3
    x["WAIST_BMI_RATIO"] = x.BMXWAIST / x.BMXBMI
    x["TC_HDL_RATIO"] = x.LBXTC / x.HDL
    x["OBESE"] = (x.BMXBMI >= 30).astype(float)
    x["ABD_OBESITY"] = np.where(x.MALE == 1, x.BMXWAIST > 102, x.BMXWAIST > 88).astype(float)
    x["HYPERTENSION"] = ((x.SBP_MEAN >= 130) | (x.DBP_MEAN >= 80)).astype(float)
    return x[FEATURES]


def preprocess(x, const):
    x = x[BASE + BIN].copy()
    for k in BASE: x[k] = x[k].fillna(const["median"][k])
    for k in BIN: x[k] = x[k].fillna(const["mode"][k])
    return derive(x)


def rcs(v, knots):
    """Restricted cubic spline, 3 knots (Harrell): the linear term plus one non-linear term."""
    t1, t2, t3 = knots
    p = lambda u: np.clip(u, 0, None) ** 3
    return (p(v - t1) - p(v - t2) * (t3 - t1) / (t3 - t2) + p(v - t3) * (t2 - t1) / (t3 - t2)) / (t3 - t1) ** 2


def design(x, knots):
    m = x.copy()
    for k in SPLINE: m[k + "_rcs"] = rcs(x[k].to_numpy(float), knots[k])
    return m


def spec90(p, y):
    return float(np.quantile(p[y == 0], 0.90))


manifest, summary = {}, []
for pop in ["SCREENED", "FULL"]:
    dp = d if pop == "FULL" else d[d.KNOWN_DM == 0]
    dp = dp.reset_index(drop=True)
    y, g = dp.Target.to_numpy(int), dp.GROUP.to_numpy()
    w = dp.W.to_numpy(float); w = w / w.mean()
    const = {"median": {k: float(dp[k].median()) for k in BASE},
             "mode": {k: float(dp[k].mode().iloc[0]) for k in BIN}}
    X = preprocess(dp, const)
    assert not X.isna().any().any()
    const["knots"] = {k: [float(q) for q in np.quantile(X[k], [0.10, 0.50, 0.90])] for k in SPLINE}
    folds = list(GroupKFold(n_splits=5).split(X, y, g))
    for tr, va in folds: assert not set(g[tr]) & set(g[va])

    # ---- LR_RCS (primary)
    XD = design(X, const["knots"])
    def lr_oof(Xm, C):
        oof = np.zeros(len(y))
        for tr, va in folds:
            sc = StandardScaler().fit(Xm.iloc[tr])
            m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xm.iloc[tr]), y[tr], sample_weight=w[tr])
            oof[va] = m.predict_proba(sc.transform(Xm.iloc[va]))[:, 1]
        return oof
    Cs = np.logspace(-3, 1, 9)
    ll = [log_loss(y, lr_oof(XD, C)) for C in Cs]
    C = float(Cs[int(np.argmin(ll))])
    oof_lr = lr_oof(XD, C)
    sc = StandardScaler().fit(XD)
    lr = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(XD), y, sample_weight=w)

    # ---- LR15: rank predictors by standardized effect (spline variables: linear + non-linear terms)
    coef = pd.Series(np.abs(lr.coef_[0]), index=XD.columns)
    eff = pd.Series({f: coef[f] + (coef[f + "_rcs"] if f in SPLINE else 0) for f in FEATURES})
    top15 = eff.sort_values(ascending=False).index[:15].tolist()
    X15 = X[top15]
    ll15 = [log_loss(y, lr_oof(X15, C_)) for C_ in Cs]
    C15 = float(Cs[int(np.argmin(ll15))])
    oof15 = lr_oof(X15, C15)
    sc15 = StandardScaler().fit(X15)
    lr15 = LogisticRegression(C=C15, max_iter=5000).fit(sc15.transform(X15), y, sample_weight=w)

    # ---- LGBM: 50 random configurations, grouped CV log loss, Platt on out-of-fold scores
    def lgb_oof(params):
        oof = np.zeros(len(y))
        for tr, va in folds:
            m = lgb.LGBMClassifier(**params).fit(X.iloc[tr], y[tr], sample_weight=w[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        return oof
    best, best_ll = None, np.inf
    for i in range(50):
        params = dict(n_estimators=int(rng.integers(100, 800)), learning_rate=float(10 ** rng.uniform(-2.3, -0.8)),
                      num_leaves=int(rng.integers(8, 64)), min_child_samples=int(rng.integers(20, 200)),
                      subsample=float(rng.uniform(0.6, 1.0)), subsample_freq=1, colsample_bytree=float(rng.uniform(0.5, 1.0)),
                      reg_lambda=float(10 ** rng.uniform(-2, 1)), random_state=SEED, verbose=-1)
        o = lgb_oof(params); l_ = log_loss(y, o)
        if l_ < best_ll: best, best_ll, oof_gb_raw = params, l_, o
    gbm = lgb.LGBMClassifier(**best).fit(X, y, sample_weight=w)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof_gb_raw).reshape(-1, 1), y)
    # out-of-fold Platt for the threshold (Platt fitted on the other folds' out-of-fold scores)
    oof_gb = np.zeros(len(y))
    for tr, va in folds:
        pl = LogisticRegression(C=1e6, max_iter=1000).fit(logit(oof_gb_raw[tr]).reshape(-1, 1), y[tr])
        oof_gb[va] = pl.predict_proba(logit(oof_gb_raw[va]).reshape(-1, 1))[:, 1]

    thr = {"LR_RCS": spec90(oof_lr, y), "LR15": spec90(oof15, y), "LGBM": spec90(oof_gb, y)}
    for m, o in [("LR_RCS", oof_lr), ("LR15", oof15), ("LGBM", oof_gb)]:
        spec = float((o[y == 0] < thr[m]).mean()); sens = float((o[y == 1] >= thr[m]).mean())
        auc = roc_auc_score(y, o)
        assert abs(spec - 0.90) < 0.005, (pop, m, spec)
        assert auc > 0.75, (pop, m, auc)
        summary.append(dict(population=pop, model=m, n=len(y), events=int(y.sum()), oof_auc=round(auc, 4),
                            oof_sens_at_spec90=round(sens, 4), threshold=round(thr[m], 6)))

    bundle = dict(population=pop, features=FEATURES, base=BASE, binary=BIN, spline=SPLINE, const=const,
                  LR_RCS=dict(scaler=sc, model=lr, C=C, columns=list(XD.columns)),
                  LR15=dict(scaler=sc15, model=lr15, C=C15, features=top15),
                  LGBM=dict(model=gbm, params=best, platt=platt), thresholds=thr, seed=SEED)
    f = os.path.join(OUT, f"locked_{pop}.joblib"); joblib.dump(bundle, f)
    json.dump(dict(population=pop, features=FEATURES, const=const, LR_C=C, LR15_features=top15, LR15_C=C15,
                   LGBM_params=best, thresholds=thr), open(os.path.join(OUT, f"locked_{pop}.json"), "w"), indent=1)

pd.DataFrame(summary).to_csv(os.path.join(OUT, "development_oof_summary.csv"), index=False)
print(pd.DataFrame(summary).to_string(index=False))
for fn in sorted(os.listdir(OUT)) + [os.path.abspath(__file__)]:
    p = fn if os.path.isabs(fn) else os.path.join(OUT, fn)
    if os.path.basename(p) == "SHA256_MANIFEST.txt": continue
    manifest[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
open(os.path.join(OUT, "SHA256_MANIFEST.txt"), "w").write("".join(f"{v}  {k}\n" for k, v in manifest.items()))
print("self-checks passed; manifest written")
