"""Phase A: everything that uses development cycles G-J only."""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from nh_engine import *

LIGHT = ["LGBM", "XGB", "LR_unweighted", "LR_balanced"]
CHEAP = ["LGBM", "LR_unweighted"]


def basic(y, p):
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "brier": brier_score_loss(y, p)}


def core(run, dev_all, B):
    for pop in POPS:
        B[f"main_{pop}"] = experiment(run, f"main_{pop}", subset(dev_all, pop))


def nested_cv(run, dev_all, pops=tuple(POPS)):
    """Outer PSU-grouped folds of the 80% development part; tuning is repeated inside every outer-training fold."""
    mode = run.cfg["NESTED_MODE"]
    if mode == "off":
        return
    models = LIGHT if mode == "light" else ALL_MODELS
    rows = []
    for pop in pops:
        d = subset(dev_all, pop)
        dev = d.iloc[grouped_holdout(d, 0.20, run.cfg["SPLIT_SEED"])[0]].reset_index(drop=True)
        folds = grouped_folds(dev, run.cfg["OUTER_FOLDS"], run.cfg["SEED"])
        y = dev.Target.to_numpy(int)
        preds = {m: np.full(len(dev), np.nan) for m in models}
        for k, (tr, ho) in enumerate(folds):
            inner = dev.iloc[tr].reset_index(drop=True)
            for m in models:
                best = tune(run, m, inner, FEATURES, run.cfg["TRIALS"][m], f"nested_{pop}_o{k}")
                preds[m][ho] = run.cached(f"nested_{pop}_{m}_o{k}", {"best": best}, lambda: fit_calibrated(
                    run, m, best, inner, FEATURES, sub_seed(run.cfg["SEED"], "nested", k, m)).predict(dev.iloc[ho]))
        for m in models:
            rows.append({"population": pop, "model": m, "estimate": "nested", **basic(y, preds[m])})
        if mode == "full":
            P = np.column_stack([preds[m] for m in BASE_MODELS])
            st = np.full(len(dev), np.nan)
            for tr, ho in folds:   # meta-learner cross-fitted over the nested predictions
                st[ho] = fit_meta(P[tr], y[tr], grouped_folds(dev.iloc[tr], 5, run.cfg["SEED"])).predict_proba(logit(P[ho]))[:, 1]
            rows.append({"population": pop, "model": "STACK", "estimate": "nested", **basic(y, st)})
        run.table("T21_nested_cv_development", rows)


def non_nested_reference(run, dev_all, B):
    """Same outer folds, globally tuned parameters: the optimism reference for the nested estimates."""
    if run.cfg["NESTED_MODE"] == "off":
        return
    t = pd.read_csv(run.out / "tables" / "T21_nested_cv_development.csv")
    rows = []
    for pop in POPS:
        d = subset(dev_all, pop)
        dev = d.iloc[grouped_holdout(d, 0.20, run.cfg["SPLIT_SEED"])[0]].reset_index(drop=True)
        folds = grouped_folds(dev, run.cfg["OUTER_FOLDS"], run.cfg["SEED"])
        y = dev.Target.to_numpy(int)
        for m in t[t.population == pop].model.unique():
            if m == "STACK":
                continue
            p = np.full(len(dev), np.nan)
            for k, (tr, ho) in enumerate(folds):
                best = B[f"main_{pop}"].best[m]
                p[ho] = run.cached(f"nonnested_{pop}_{m}_f{k}", {"best": best}, lambda: fit_calibrated(
                    run, m, best, dev.iloc[tr], FEATURES, sub_seed(run.cfg["SEED"], "nested", k, m)).predict(dev.iloc[ho]))
            rows.append({"population": pop, "model": m, "estimate": "non_nested", **basic(y, p)})
    run.table("T21_nested_cv_development", pd.concat([t[t.estimate == "nested"], pd.DataFrame(rows)]))


ABLATION_SKIP = {"renal_markers_albumin"}      # not run in this analysis: no model is trained for this ablation


def ablations(run, dev_all, B):
    for pop in POPS:
        main = B[f"main_{pop}"]
        d = subset(dev_all, pop)
        for g, removed in GROUPS.items():          # frozen main hyper-parameters, no retuning
            if g in ABLATION_SKIP:
                continue
            B[f"abl_{pop}_{g}"] = experiment(run, f"abl_{pop}_{g}", d, [f for f in FEATURES if f not in removed],
                                             LIGHT, params=main.best, stack=False)


def shap_and_permutation(run, dev_all, B):
    """LightGBM exact tree SHAP (pred_contrib) in raw log-odds units; permutation importance on the threshold split."""
    shap_rows, perm_rows = [], []
    for pop in POPS:
        b = B[f"main_{pop}"]
        d = subset(dev_all, pop).set_index("SEQN", drop=False)
        thr = d.loc[b.thr_ids].reset_index(drop=True)
        fm = b.finals["LGBM"].fm
        samp = d.loc[b.dev_ids].sample(min(2000, len(b.dev_ids)), random_state=run.cfg["SEED"])
        X = fm.pre.transform(samp)
        contrib = fm.est.predict(X, pred_contrib=True)[:, :-1]
        names = fm.pre.cont + fm.pre.cats           # tree encoding order
        assert contrib.shape[1] == len(names)
        for n, v in zip(names, np.abs(contrib).mean(0)):
            shap_rows.append({"population": pop, "feature": n, "mean_abs_shap_log_odds": v,
                              "scale": "uncalibrated LightGBM raw log-odds", "n_rows": len(samp)})
        y = thr.Target.to_numpy(int)
        base = b.predict(thr)
        rng = np.random.default_rng(run.cfg["SEED"])
        for model in ("LGBM", "STACK"):
            a0 = roc_auc_score(y, base[model])
            for f in FEATURES:
                def one(model=model, f=f):
                    drops = []
                    for _ in range(run.cfg["PERM_REPEATS"]):
                        z = thr.copy(); z[f] = z[f].to_numpy()[rng.permutation(len(z))]
                        drops.append(a0 - roc_auc_score(y, b.predict(z)[model]))
                    return drops
                dr = run.cached(f"perm_{pop}_{model}_{f}", {"b": b.best}, one)
                perm_rows.append({"population": pop, "model": model, "feature": f, "auc_drop_mean": np.mean(dr),
                                  "auc_drop_sd": np.std(dr), "evaluated_on": "G-J threshold partition"})
    run.table("T26_shap_importance", shap_rows)
    run.table("T26b_permutation_importance", perm_rows)


def reduced_and_comparators(run, dev_all, B):
    """Reduced-input and simple models tuned and fitted under the SAME protocol as the 42-predictor learners."""
    sh = pd.read_csv(run.out / "tables" / "T26_shap_importance.csv")
    for pop in POPS:
        d = subset(dev_all, pop)
        top = sh[sh.population == pop].nlargest(15, "mean_abs_shap_log_odds").feature.tolist()
        sets = {"top15": [f for f in FEATURES if f in top], "nonlab": NONLAB,
                "age_bmi_waist": ["RIDAGEYR", "BMXBMI", "BMXWAIST"]}
        B[f"score_{pop}"] = score_model(f"score_{pop}", d, run.cfg["SPLIT_SEED"])
        for name, feats in sets.items():
            models = ["LR_unweighted"] if name == "age_bmi_waist" else CHEAP
            B[f"red_{pop}_{name}"] = experiment(run, f"red_{pop}_{name}", d, feats, models, stack=False)


def seeds(run, dev_all, B):
    for pop in POPS:
        for s in run.cfg["EXTRA_SEEDS"]:
            B[f"seed_{pop}_{s}"] = experiment(run, f"seed_{pop}_{s}", subset(dev_all, pop),
                                              params=B[f"main_{pop}"].best, seed=s)


def mice(run, dev_all, B):
    """Multiple imputation sensitivity: m chained-equation imputations fitted on development rows only."""
    cont = [f for f in FEATURES if f not in CATEGORICAL]
    for pop in POPS:
        for i in range(run.cfg["MICE_M"]):
            imp = PassiveMICE(cont, seed=1000 + i)
            B[f"mice_{pop}_{i}"] = experiment(run, f"mice_{pop}_{i}", subset(dev_all, pop), models=CHEAP,
                                              params=B[f"main_{pop}"].best, stack=False, imputer=imp)


def dx_only(run, dev_all, B):
    B["dxonly"] = experiment(run, "dxonly", subset(dev_all, "DXONLY"), params=B["main_FULL"].best
                             if run.cfg["DXONLY_RETUNE"] is False else None)


def temporal_within_development(run, dev_all):
    """Forward-cycle tests of the complete six-learner stack, tuned inside each training window."""
    designs = [(["G"], "H"), (["G", "H"], "I"), (["G", "H", "I"], "J")]
    rows = []
    for pop in POPS:
        d = subset(dev_all, pop)
        for tr, test in designs:
            tag = f"time_{pop}_{''.join(tr)}_to_{test}"
            b = experiment(run, tag, d[d.CYCLE.isin(tr)], n_trials=run.cfg["TEMPORAL_TRIALS"])
            te = d[d.CYCLE == test]
            pr = b.predict(te)
            y = te.Target.to_numpy(int)
            for m in pr.columns[1:]:
                t = metrics_at_threshold(y, pr[m], b.thr(m))
                rows.append({"population": pop, "train": "".join(tr), "test": test, "model": m,
                             "n": len(y), "n_pos": int(y.sum()), **basic(y, pr[m]),
                             "sens_spec90": t["sensitivity"], "spec_spec90": t["specificity"]})
            run.table("T19_forward_cycle", rows)


# Notebook 1 stops after STEPS_PART1. Notebook 2 walks through every step; finished work is loaded from the cache.
STEPS_PART1 = ["core", "nested_part1", "ablations", "shap", "reduced"]
STEPS_PART2 = ["core", "nested", "nonnested", "ablations", "shap", "reduced", "seeds", "mice", "dxonly", "temporal"]
MARKER = "PART1_DONE.json"
SESSION_KEYS = ("OUT_DIR", "MAX_HOURS", "DEVICE", "N_JOBS")


def _settings(cfg):
    return json.loads(json.dumps({k: v for k, v in cfg.items() if k not in SESSION_KEYS}))


def check_part1(run):
    """Notebook 2 must reuse notebook 1's work; refuse to start (instead of silently retraining) otherwise."""
    p = run.cache / MARKER
    assert p.exists(), "Notebook 1 is not complete, or its NHANES_CACHE.zip was not restored."
    m = json.loads(p.read_text())
    now = _settings(run.cfg)
    diff = sorted(k for k in set(now) | set(m["settings"]) if now.get(k) != m["settings"].get(k))
    assert not diff, f"settings/data/code differ from notebook 1: {diff}"
    missing = [f for f in m["files"] if not (run.cache / f).exists()]
    assert not missing, f"{len(missing)} cache files from notebook 1 are missing"


def run_phase_A(run, dev_all, part):
    if part == 2:
        check_part1(run)
    B = {}
    fns = {"core": lambda: core(run, dev_all, B), "nested_part1": lambda: nested_cv(run, dev_all, ["FULL"]),
           "nested": lambda: nested_cv(run, dev_all),
           "nonnested": lambda: non_nested_reference(run, dev_all, B), "ablations": lambda: ablations(run, dev_all, B),
           "shap": lambda: shap_and_permutation(run, dev_all, B), "reduced": lambda: reduced_and_comparators(run, dev_all, B),
           "seeds": lambda: seeds(run, dev_all, B), "mice": lambda: mice(run, dev_all, B),
           "dxonly": lambda: dx_only(run, dev_all, B), "temporal": lambda: temporal_within_development(run, dev_all)}
    for s in (STEPS_PART1 if part == 1 else STEPS_PART2):
        run.log(f"PHASE A step: {s}")
        fns[s]()
        run.table("T29_tuning_trials", pd.DataFrame(run.trials).drop_duplicates(["experiment", "model", "trial"]))
        run.table("T30_psu_split_audit", pd.DataFrame(run.splits))
    if part == 1:
        files = sorted(f.name for f in run.cache.iterdir() if f.name != MARKER)
        (run.cache / MARKER).write_text(json.dumps({"settings": _settings(run.cfg), "files": files}))
        run.log("PART 1 COMPLETE")
    else:
        lock_models(run, B)
    return B
