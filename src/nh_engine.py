"""Data contract, PSU-grouped splits, resumable cache, tuning, calibrated stack, cycle-L lock."""
import json, os, time, zipfile
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from nh_models import *
from nh_models import _best_full_params

# ---------------------------------------------------------------- predictor registry
GROUPS = {
    "demographics": ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "INDFMPIR"],
    "anthropometry": ["BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "WAIST_BMI_RATIO", "OBESE", "ABD_OBESITY"],
    "blood_pressure": ["SBP_MEAN", "DBP_MEAN", "BPXPLS", "PULSE_PRESSURE", "MAP", "HYPERTENSION"],
    "lipids": ["LBXTC", "HDL", "TC_HDL_RATIO"],
    "liver_enzymes": ["LBXSATSI", "LBXSASSI", "LBXSGTSI"],
    "renal_markers_albumin": ["LBXSCR", "LBXSUA", "LBXSAL"],
    "electrolytes": ["LBXSCLSI", "LBXSNASI", "LBXSKSI"],
    "hematology": ["LBXWBCSI", "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXPLTSI", "LBXLYPCT", "LBXRDW"],
    "smoking": ["SMQ020"],
    "medical_history": ["MCQ160F", "MCQ160B", "MCQ160C", "MCQ160D"],
}
FEATURES = [
    "RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST",
    "SBP_MEAN", "DBP_MEAN", "BPXPLS", "PULSE_PRESSURE", "MAP", "LBXTC", "HDL", "TC_HDL_RATIO",
    "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSCR", "LBXSUA", "LBXSAL", "LBXSCLSI", "LBXSNASI", "LBXSKSI",
    "LBXWBCSI", "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXPLTSI", "LBXLYPCT", "LBXRDW", "SMQ020",
    "MCQ160F", "MCQ160B", "MCQ160C", "MCQ160D", "WAIST_BMI_RATIO", "OBESE", "ABD_OBESITY", "HYPERTENSION"]
assert len(FEATURES) == 42 and sorted(sum(GROUPS.values(), [])) == sorted(FEATURES)
NONLAB = [f for k in ("demographics", "anthropometry", "blood_pressure", "smoking", "medical_history") for f in GROUPS[k]]
ALL_MODELS = BASE_MODELS + LR_MODELS
POPS = {"FULL": None, "SCREENED": ("KNOWN_DM", 0)}


def subset(df, pop):
    if pop == "DXONLY":
        return df[df.DX_DIQ010_ONLY == 0]
    f = POPS[pop]
    return df if f is None else df[df[f[0]] == f[1]]


class BudgetStop(Exception):
    """Raised before new work starts when the session time budget is used up."""


class Run:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = Path(cfg["OUT_DIR"]); self.out.mkdir(parents=True, exist_ok=True)
        self.cache = self.out / "cache"; self.cache.mkdir(exist_ok=True)
        for d in ("tables", "figures_main", "figures_supplementary", "predictions", "models", "audit"):
            (self.out / d).mkdir(exist_ok=True)
        self.t0 = time.time()
        self.device = resolve_device(_C(cfg))
        self.trials, self.splits = [], []

    def check_budget(self):
        if (time.time() - self.t0) > self.cfg["MAX_HOURS"] * 3600:
            raise BudgetStop()

    def log(self, msg):
        line = f"[{(time.time() - self.t0) / 3600:6.2f} h] {msg}"
        print(line, flush=True)
        with open(self.out / "audit" / "execution_log.txt", "a") as f:
            f.write(line + "\n")

    def cached(self, name, parts, fn):
        key = sha256_obj({"name": name, "parts": parts, "data": self.cfg["DATA_SHA"], "code": self.cfg["CODE_SHA"],
                          "smoke": self.cfg["SMOKE"]})[:20]
        p = self.cache / f"{name}__{key}.joblib"
        if p.exists():
            return joblib.load(p)
        self.check_budget()
        v = fn()
        joblib.dump(v, p.with_suffix(".tmp"), compress=3)
        os.replace(p.with_suffix(".tmp"), p)
        return v

    def table(self, name, df):
        df = pd.DataFrame(df)
        df.to_csv(self.out / "tables" / f"{name}.csv", index=False)
        return df


class _C:
    """Attribute view of the config for the model functions."""
    def __init__(self, cfg):
        self.DEVICE = cfg["DEVICE"]; self.N_JOBS = cfg["N_JOBS"]; self.ALL_NAN_POLICY = "fail"
        self.SMOKE_SPACE = cfg["SMOKE"]; self.FT_EPOCHS_TUNE = cfg["FT_EPOCHS_TUNE"]
        self.FT_PATIENCE_TUNE = cfg["FT_PATIENCE_TUNE"]; self.FT_EPOCHS_FINAL = cfg["FT_EPOCHS_FINAL"]
        self.FT_PATIENCE_FINAL = cfg["FT_PATIENCE_FINAL"]


# ---------------------------------------------------------------- grouped splits (NHANES PSU)
def psu_groups(df):
    return (df.CYCLE.astype(str) + "_" + df.SDMVSTRA.astype(int).astype(str) + "_" + df.SDMVPSU.astype(int).astype(str)).to_numpy()


def grouped_folds(df, k, seed, y=None):
    """Outcome-stratified folds that never split a PSU."""
    y = df.Target.to_numpy(int) if y is None else y
    g = psu_groups(df)
    folds = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(g, y, g))
    for tr, va in folds:
        assert not set(g[tr]) & set(g[va])
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            raise ValueError("single-class grouped fold")
    return folds


def grouped_holdout(df, frac, seed):
    tr, ho = grouped_folds(df, int(round(1 / frac)), seed)[0]
    return tr, ho


# ---------------------------------------------------------------- passive multiple imputation
DERIVED = {"PULSE_PRESSURE": lambda d: d.SBP_MEAN - d.DBP_MEAN,
           "MAP": lambda d: d.DBP_MEAN + (d.SBP_MEAN - d.DBP_MEAN) / 3,
           "WAIST_BMI_RATIO": lambda d: d.BMXWAIST / d.BMXBMI,
           "TC_HDL_RATIO": lambda d: d.LBXTC / d.HDL}


class PassiveMICE:
    """Chained equations on the measured continuous variables; derived ratios are recomputed from the imputed parts
    (they are exact functions of each other, which makes direct chained imputation numerically unstable)."""

    def __init__(self, cont, seed, max_iter=10):
        self.base = [c for c in cont if c not in DERIVED]
        self.seed, self.max_iter = seed, max_iter

    def __repr__(self):
        return f"PassiveMICE(seed={self.seed}, max_iter={self.max_iter})"

    def fit(self, d):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        X = d[self.base].to_numpy(float)
        self.mean_, self.sd_ = np.nanmean(X, 0), np.nanstd(X, 0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = (X - self.mean_) / self.sd_
        self.imp = IterativeImputer(sample_posterior=True, max_iter=self.max_iter, random_state=self.seed,
                                    min_value=np.nanmin(Z, 0), max_value=np.nanmax(Z, 0)).fit(Z)
        return self

    def apply(self, d):
        out = d.copy()
        Z = (d[self.base].to_numpy(float) - self.mean_) / self.sd_
        out[self.base] = self.imp.transform(Z) * self.sd_ + self.mean_
        for name, f in DERIVED.items():
            if name in out:
                miss = out[name].isna()
                out.loc[miss, name] = f(out)[miss]
        return out


# ---------------------------------------------------------------- calibrated learner
def fit_calibrated(run, name, params, pool, features, seed):
    """fit / (FT) early-stop / calibration rows are PSU-disjoint subsets of `pool`."""
    C = _C(run.cfg)
    y = pool.Target.to_numpy(int)
    rest, cal_i = grouped_holdout(pool, 0.10, sub_seed(seed, name, "cal"))
    df_es = y_es = None
    fit_i = rest
    if name == "FT":
        a, b = grouped_holdout(pool.iloc[rest], 1 / 9, sub_seed(seed, name, "es"))
        fit_i, es_i = rest[a], rest[b]
        df_es, y_es = pool.iloc[es_i], y[es_i]
    d = pool.iloc[fit_i]
    fm = fit_core(name, params, d, y[fit_i], d.SEQN.to_numpy(), features, seed, C, run.device, df_es, y_es)
    s = fm.score(pool.iloc[cal_i])
    cal = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000).fit(s.reshape(-1, 1), y[cal_i])
    return CalibratedModel(fm, cal, {"n_fit": len(fit_i), "n_cal": len(cal_i), "ft_epoch": fm.selected_epoch,
                                     "n_params": fm.n_params})


# ---------------------------------------------------------------- tuning
def tune(run, name, dev, features, n_trials, tag):
    """Optuna TPE; objective = mean PSU-grouped CV ROC-AUC on development rows only."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg, C = run.cfg, _C(run.cfg)
    k = cfg["CV_FOLDS"]
    sid = sha256_obj([tag, name, sha256_ids(dev.SEQN), features, n_trials, cfg["DATA_SHA"], cfg["CODE_SHA"], cfg["SMOKE"]])[:20]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["TUNE_SEED"]),
                                storage=f"sqlite:///{run.cache}/optuna_{sid}.db", study_name=sid, load_if_exists=True)
    y = dev.Target.to_numpy(int)
    folds = grouped_folds(dev, k, cfg["TUNE_CV_SEED"])

    def objective(trial):
        run.check_budget()
        t = time.time()
        p = finalize_params(name, suggest_params(name, trial, C), C, final=False)
        scores = []
        for fi, (tr, va) in enumerate(folds):
            trn, ytr, es, yes = dev.iloc[tr], y[tr], None, None
            if name == "FT":
                a, b = grouped_holdout(trn, 0.10, sub_seed(cfg["TUNE_SEED"], fi, "es"))
                es, yes, trn, ytr = trn.iloc[b], ytr[b], trn.iloc[a], ytr[a]
            fm = fit_core(name, p, trn, ytr, trn.SEQN.to_numpy(), features, cfg["TUNE_SEED"], C, run.device, es, yes)
            scores.append(roc_auc_score(y[va], fm.score(dev.iloc[va])))
        trial.set_user_attr("seconds", time.time() - t)
        return float(np.mean(scores))

    done = sum(t.state.name == "COMPLETE" for t in study.trials)
    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done, gc_after_trial=True)
    for t in study.trials:
        run.trials.append({"experiment": tag, "model": name, "trial": t.number, "state": t.state.name,
                           "cv_auc": t.value, "seconds": t.user_attrs.get("seconds"), "params": json.dumps(t.params),
                           "budget": n_trials})
    return finalize_params(name, _best_full_params(name, study.best_trial), C, final=True)


# ---------------------------------------------------------------- stack bundle
def fit_meta(P, y, folds):
    m = LogisticRegressionCV(Cs=[0.01, 0.1, 1.0, 10.0], cv=folds, scoring="neg_log_loss", solver="lbfgs", max_iter=2000)
    return m.fit(logit(P), y)


class Bundle:
    """Everything frozen on development data for one experiment."""
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def predict(self, df):
        out = pd.DataFrame({"SEQN": df.SEQN.to_numpy()})
        src = self.impute(df) if getattr(self, "imputer", None) is not None else df
        for m, cm in self.finals.items():
            out[m] = cm.predict(src)
        if self.meta is not None:
            out["STACK"] = self.meta.predict_proba(logit(out[self.members].to_numpy()))[:, 1]
        return out

    def impute(self, df):
        return self.imputer.apply(df)

    def thr(self, model, rule="spec90"):
        return self.thresholds[model][rule]["threshold"]


def _panel(features):
    k = len(FEATURES) - len(features)
    return "all 42" if k == 0 else (f"42 minus {k} (group ablation)" if k <= 7 else f"subset of size {len(features)}")


def experiment(run, tag, df_pop, features=FEATURES, models=ALL_MODELS, params=None, n_trials=None, stack=True,
               seed=None, imputer=None):
    """80/20 PSU-grouped development/threshold split -> tune -> OOF -> meta -> final fits -> frozen thresholds."""
    cfg = run.cfg
    seed = cfg["SEED"] if seed is None else seed
    assert_no_forbidden(list(features), tag)
    di, ti = grouped_holdout(df_pop, 0.20, cfg["SPLIT_SEED"])
    dev, thr = df_pop.iloc[di].reset_index(drop=True), df_pop.iloc[ti].reset_index(drop=True)
    dev_fit = dev
    if imputer is not None:
        imputer.fit(dev)
        dev_fit, thr_fit = imputer.apply(dev), imputer.apply(thr)
    else:
        thr_fit = thr
    run.log(f"experiment {tag}: dev={len(dev)} thr={len(thr)} predictors={_panel(features)}")
    best = {}
    for m in models:
        if params is not None:
            best[m] = params[m]
        else:
            best[m] = tune(run, m, dev_fit, list(features), n_trials or cfg["TRIALS"][m], tag)
    members = [m for m in BASE_MODELS if m in models] if stack else []
    parts = {"tag": tag, "rows": sha256_ids(df_pop.SEQN), "f": list(features), "best": best, "seed": seed,
             "imp": repr(imputer) if imputer else None, "fit": [cfg["OUTER_FOLDS"], cfg["FT_EPOCHS_FINAL"]]}
    meta, oof, lr_oof = None, None, None
    y = dev.Target.to_numpy(int)
    folds = grouped_folds(dev, cfg["OUTER_FOLDS"], seed)
    if len(members) >= 2:
        oof = np.full((len(dev), len(members)), np.nan)
        for j, m in enumerate(members):
            for k, (tr, ho) in enumerate(folds):
                oof[ho, j] = run.cached(f"oof_{tag}_{m}_f{k}", parts, lambda: fit_calibrated(
                    run, m, best[m], dev_fit.iloc[tr], list(features), sub_seed(seed, "oof", k, m)).predict(dev_fit.iloc[ho]))
        assert np.isfinite(oof).all()
        meta = fit_meta(oof, y, folds)
    finals = {m: run.cached(f"final_{tag}_{m}", parts, lambda: fit_calibrated(
        run, m, best[m], dev_fit, list(features), sub_seed(seed, "final", m))) for m in models}
    b = Bundle(tag=tag, features=list(features), finals=finals, meta=meta, members=members, best=best, imputer=None,
               dev_ids=dev.SEQN.to_numpy(), thr_ids=thr.SEQN.to_numpy(), thresholds={})
    tp = b.predict(thr_fit)
    yt = thr.Target.to_numpy(int)
    b.thr_pred = tp.assign(y=yt)
    b.thresholds = {c: select_thresholds(yt, tp[c].to_numpy()) for c in tp.columns[1:]}
    b.oof = None if oof is None else pd.DataFrame(oof, columns=members).assign(SEQN=dev.SEQN.to_numpy(), y=y)
    b.imputer = imputer  # applied to raw rows at prediction time
    g = psu_groups(df_pop)
    run.splits.append({"experiment": tag, "n_dev": len(dev), "n_thr": len(thr), "pos_dev": int(y.sum()),
                       "pos_thr": int(yt.sum()), "psu_dev": len(set(g[di])), "psu_thr": len(set(g[ti])),
                       "psu_overlap": len(set(g[di]) & set(g[ti]))})
    return b


class ScoreModel(Bundle):
    """Partial ADA-type risk points (age, sex, measured hypertension, BMI). Family history, gestational diabetes
    and physical activity are not among the model inputs, so this is NOT the complete ADA Risk Test."""

    @staticmethod
    def points(d):
        age, bmi = d.RIDAGEYR.to_numpy(float), d.BMXBMI.to_numpy(float)
        pts = np.select([age >= 60, age >= 50, age >= 40], [3, 2, 1], 0)
        pts = pts + (d.RIAGENDR.to_numpy(float) == 1) + (np.nan_to_num(d.HYPERTENSION.to_numpy(float)) == 1)
        pts = pts + np.select([bmi >= 40, bmi >= 30, bmi >= 25], [3, 2, 1], 0)   # missing BMI scores 0
        return pts.astype(float)

    def predict(self, df):
        return pd.DataFrame({"SEQN": df.SEQN.to_numpy(),
                             "ADA_partial": self.lr.predict_proba(self.points(df).reshape(-1, 1))[:, 1]})


def score_model(tag, df_pop, split_seed):
    di, ti = grouped_holdout(df_pop, 0.20, split_seed)
    dev, thr = df_pop.iloc[di], df_pop.iloc[ti]
    lr = LogisticRegression(penalty=None).fit(ScoreModel.points(dev).reshape(-1, 1), dev.Target.astype(int))
    b = ScoreModel(tag=tag, lr=lr, best={}, features=["RIDAGEYR", "RIAGENDR", "HYPERTENSION", "BMXBMI"],
                   dev_ids=dev.SEQN.to_numpy(), thr_ids=thr.SEQN.to_numpy(), thresholds={})
    tp = b.predict(thr); y = thr.Target.to_numpy(int)
    b.thr_pred = tp.assign(y=y)
    b.thresholds = {"ADA_partial": select_thresholds(y, tp.ADA_partial.to_numpy())}
    return b


# ---------------------------------------------------------------- data and cycle-L lock
def _read_member(run, source, name):
    """`source` is the dataset ZIP, or a folder holding the extracted CSVs (Kaggle unzips uploaded archives)."""
    if Path(source).is_dir():
        return pd.read_csv(Path(source) / name)
    ext = run.out / "input"; ext.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z:
        z.extract(name, ext)
    return pd.read_csv(ext / name)


def data_sha(source):
    if Path(source).is_dir():
        return sha256_obj([sha256_file(Path(source) / n) for n in ("NHANES_TRAIN_GtoJ_RAW.csv", "NHANES_VAL_L_RAW.csv")])
    return sha256_file(source)


def load_development(run, data_zip):
    d = _read_member(run, data_zip, "NHANES_TRAIN_GtoJ_RAW.csv")     # the cycle-L table is NOT loaded here
    assert len(d) == 21475 and d.SEQN.is_unique and set(d.CYCLE) == {"G", "H", "I", "J"}
    assert not set(FEATURES) - set(d.columns) and d.Target.isin([0, 1]).all()
    return d


def lock_models(run, bundles):
    """Save every frozen artefact and record hashes BEFORE cycle L is opened."""
    rec = {}
    for name, b in bundles.items():
        p = run.out / "models" / f"{name}.joblib"
        joblib.dump(b, p, compress=3)
        rec[name] = {"file_sha256": sha256_file(p), "thresholds_sha256": sha256_obj(b.thresholds)}
    lock = {"locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bundles": rec,
            "features": FEATURES, "features_sha256": sha256_obj(FEATURES), "config": run.cfg,
            "statement": "Cycle L was not read by this run before this lock was written. The predictor set was "
                         "designated before this run but after earlier cycle-L results had been inspected; "
                         "cycle L is therefore not an untouched hold-out."}
    (run.out / "audit" / "PRE_CYCLE_L_LOCK.json").write_text(json.dumps(lock, indent=2, default=str))
    run.log(f"LOCK written: {len(bundles)} frozen model bundles (a count of fitted pipelines)")


def load_cycle_L(run, data_zip, bundles):
    lp = run.out / "audit" / "PRE_CYCLE_L_LOCK.json"
    assert lp.exists(), "lock_models() must run before cycle L is opened"
    lock = json.loads(lp.read_text())
    assert set(lock["bundles"]) == set(bundles)
    for name, r in lock["bundles"].items():
        assert sha256_file(run.out / "models" / f"{name}.joblib") == r["file_sha256"], f"{name} changed after lock"
        assert sha256_obj(bundles[name].thresholds) == r["thresholds_sha256"]
    run.log("lock verified; opening cycle L now")
    d = _read_member(run, data_zip, "NHANES_VAL_L_RAW.csv")
    assert len(d) == 5965 and d.SEQN.is_unique and set(d.CYCLE) == {"L"} and not set(FEATURES) - set(d.columns)
    return d


DESIGN_COLS = ["SEQN", "SDMVSTRA", "SDMVPSU", "WTMEC2YR", "RIDSTATR", "RIDAGEYR", "RIAGENDR", "WTPH2YR"]


def load_design_frame(run, source):
    """Reads ONLY survey-design/demographic columns of the 11,933-row cycle-L frame (any other column is ignored).
    `source`: design CSV, or a zip containing C04_full_survey_frame.csv."""
    if str(source).endswith(".zip"):
        with zipfile.ZipFile(source) as z, z.open("C04_full_survey_frame.csv") as f:
            d = pd.read_csv(f, usecols=DESIGN_COLS)
    else:
        d = pd.read_csv(source, usecols=DESIGN_COLS)
    assert len(d) == 11933 and d.SEQN.is_unique
    for c in ("WTPH2YR", "WTMEC2YR"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0.0)
        d.loc[d[c] < 1e-30, c] = 0.0          # SAS transport artefact for zero weights
    d.to_csv(run.out / "audit" / "cycle_L_design_only.csv", index=False)
    return d
