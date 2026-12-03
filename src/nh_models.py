"""Model, preprocessing and statistics definitions (recorded modelling procedure)."""
import dataclasses, hashlib, json, math, warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np, pandas as pd, scipy.stats as sps
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
Config = object


CATEGORICAL = ["RIAGENDR", "RIDRETH3", "DMDEDUC2", "SMQ020", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160F",
               "OBESE", "ABD_OBESITY", "HYPERTENSION"]


FORBIDDEN_EXACT = {"Target", "Target_COMPOSITE", "HAS_FPG", "HAS_A1C", "KNOWN_DM", "DX_DIQ010_ONLY", "SEQN",
                   "CYCLE", "WEIGHT_NORM", "SDMVPSU", "SDMVSTRA"}


FORBIDDEN_PREFIX = ("WT", "DIET_", "LBXGLU", "LBXGH", "LBDGLU", "GLU", "HBA1C", "A1C", "FPG")


BASE_MODELS = ["LGBM", "XGB", "RF", "GBM", "SVM", "FT"]          # fixed stack column order


LR_MODELS = ["LR_unweighted", "LR_balanced"]


class DataContractError(RuntimeError):
    """Raised before any fitting when a mandatory data/feature/leakage contract fails."""


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def sha256_ids(ids) -> str:
    a = np.sort(np.asarray(ids, dtype=np.int64))
    return hashlib.sha256(a.tobytes()).hexdigest()


def sub_seed(*parts) -> int:
    """Deterministic derived seed from arbitrary parts (recorded in the audit tables)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def assert_no_forbidden(features: Sequence[str], where=""):
    bad = [c for c in features if c in FORBIDDEN_EXACT or c.upper().startswith(tuple(p.upper() for p in FORBIDDEN_PREFIX))]
    if bad:
        raise DataContractError(f"forbidden predictors in {where}: {bad}")


class FoldPreprocessor:
    """kind='tree'  : [continuous median-imputed | categorical numeric codes, missing = -1]
       kind='linear': [continuous median-imputed + standardised | one-hot (+missing level) per categorical]
       kind='ft'    : same matrix as 'linear' (categoricals enter the FT model as one-hot numeric tokens).
    Every statistic is learned in fit() from the DataFrame passed in; transform() never refits."""

    def __init__(self, features: Sequence[str], kind: str, all_nan_policy="fail"):
        assert kind in ("tree", "linear", "ft")
        self.features, self.kind, self.policy = list(features), kind, all_nan_policy
        self.cont = [f for f in self.features if f not in CATEGORICAL]
        self.cats = [f for f in self.features if f in CATEGORICAL]
        self.fitted = False

    def fit(self, df: pd.DataFrame, fit_ids=None):
        X = df[self.features]
        self.medians_ = {}
        for c in self.cont:
            col = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
            if np.isinf(col).any():
                raise DataContractError(f"infinite values in {c}")
            if np.isnan(col).all():
                if self.policy == "fail":
                    raise DataContractError(f"feature {c} is all-NaN in the fitting rows (policy=fail)")
                self.medians_[c] = 0.0   # pre-specified training-only fallback
            else:
                self.medians_[c] = float(np.nanmedian(col))
        self.levels_ = {c: sorted(pd.to_numeric(X[c], errors="coerce").dropna().unique().tolist()) for c in self.cats}
        if self.kind in ("linear", "ft"):
            M = self._cont_matrix(X)
            self.mean_ = M.mean(0)
            sd = M.std(0)
            self.scale_ = np.where(sd > 0, sd, 1.0)
        self.fit_n_ = len(df)
        self.fit_ids_hash_ = sha256_ids(fit_ids) if fit_ids is not None else None
        self.fitted = True
        self.n_out_ = self.transform(df.iloc[:2]).shape[1]
        return self

    def _cont_matrix(self, X):
        M = np.column_stack([pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float) for c in self.cont])
        for j, c in enumerate(self.cont):
            M[np.isnan(M[:, j]), j] = self.medians_[c]
        return M

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.fitted
        X = df[self.features]
        M = self._cont_matrix(X)
        if self.kind in ("linear", "ft"):
            M = (M - self.mean_) / self.scale_
        parts = [M]
        for c in self.cats:
            v = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
            if self.kind == "tree":
                parts.append(np.where(np.isnan(v), -1.0, v)[:, None])
            else:
                lv = self.levels_[c]
                oh = np.column_stack([(v == l).astype(float) for l in lv] + [np.isnan(v).astype(float)])
                parts.append(oh)      # unseen level -> all zeros (handle_unknown='ignore')
        return np.hstack(parts).astype(np.float32)

    def audit_row(self):
        return {"kind": self.kind, "fit_n": self.fit_n_, "fit_ids_sha256": self.fit_ids_hash_,
                "n_continuous": len(self.cont), "n_categorical_raw": len(self.cats), "encoded_dim": self.n_out_,
                "levels_hash": sha256_obj(self.levels_), "medians_hash": sha256_obj(self.medians_)}


def resolve_device(cfg: Config) -> str:
    if cfg.DEVICE in ("cpu", "cuda"):
        return cfg.DEVICE
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def preproc_kind(model: str) -> str:
    return {"SVM": "linear", "LR_unweighted": "linear", "LR_balanced": "linear", "FT": "ft"}.get(model, "tree")


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_ft_module(n_features, c):
    torch, nn = _torch()

    class FeatureTokenizer(nn.Module):
        def __init__(self, n, d):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(n, d))
            self.bias = nn.Parameter(torch.empty(n, d))
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            nn.init.zeros_(self.bias)

        def forward(self, x):
            return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)

    class MHSA(nn.Module):
        def __init__(self, d, h, p):
            super().__init__()
            self.h, self.dh, self.scale = h, d // h, (d // h) ** -0.5
            self.qkv, self.proj, self.drop = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d), nn.Dropout(p)

        def forward(self, x):
            B, N, D = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            a = self.drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
            return self.proj((a @ v).transpose(1, 2).reshape(B, N, D))

    class Block(nn.Module):
        def __init__(self, d, h, ff, pa, pf):
            super().__init__()
            self.n1, self.attn, self.n2 = nn.LayerNorm(d), MHSA(d, h, pa), nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, d * ff), nn.GELU(), nn.Dropout(pf), nn.Linear(d * ff, d))

        def forward(self, x):
            x = x + self.attn(self.n1(x))
            return x + self.ffn(self.n2(x))

    class FTStyle(nn.Module):
        def __init__(self, n, c):
            super().__init__()
            d = c["d_token"]
            self.tok = FeatureTokenizer(n, d)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.blocks = nn.ModuleList([Block(d, c["n_heads"], c["ffn_factor"], c["attn_dropout"], c["ffn_dropout"])
                                         for _ in range(c["n_layers"])])
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1)

        def forward(self, x):
            t = torch.cat([self.cls.expand(x.size(0), -1, -1), self.tok(x)], dim=1)
            for b in self.blocks:
                t = b(t)
            return self.head(self.norm(t[:, 0])).squeeze(-1)

    return FTStyle(n_features, c)


def _ft_logits(model, X, device, bs=1024):
    torch, _ = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.as_tensor(X[i:i + bs]).to(device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_ft_style(Xf, yf, Xe, ye, c, seed, device, epochs, patience, n_threads=1):
    """Early stopping uses ONLY (Xe, ye), a subset carved from the model's own training fold by the caller.
    Returns (model, history_list, selected_epoch). Class weight from the FIT part only."""
    torch, nn = _torch()
    torch.set_num_threads(max(1, n_threads))
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = build_ft_module(Xf.shape[1], c).to(device)
    pw = torch.tensor([(yf == 0).sum() / max(1, (yf == 1).sum())], dtype=torch.float32).to(device)
    crit, crit_es = nn.BCEWithLogitsLoss(pos_weight=pw), nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)
    g = torch.Generator()
    g.manual_seed(seed)
    ds = torch.utils.data.TensorDataset(torch.as_tensor(Xf), torch.as_tensor(yf.astype(np.float32)))
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True, generator=g)
    best, best_w, best_ep, bad, hist = -1.0, None, 0, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        tl, nb = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(loss.detach()); nb += 1
        sch.step()
        lg = _ft_logits(model, Xe, device)
        es_auc = roc_auc_score(ye, lg)
        es_loss = float(crit_es(torch.as_tensor(lg, dtype=torch.float32), torch.as_tensor(ye.astype(np.float32))))
        hist.append({"epoch": ep, "train_loss": tl / max(1, nb), "earlystop_loss": es_loss, "earlystop_auc": es_auc})
        if es_auc > best:
            best, bad, best_ep = es_auc, 0, ep
            best_w = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_w)
    return model, hist, best_ep


class FittedModel:
    """preprocessor + estimator. score(df) -> real-valued ranking score (logit scale where meaningful)."""

    def __init__(self, name, pre, est, kind, device="cpu"):
        self.name, self.pre, self.est, self.kind, self.device = name, pre, est, kind, device
        self.history, self.selected_epoch, self.n_params = None, None, None

    def score(self, df):
        X = self.pre.transform(df)
        if self.kind == "prob":
            return logit(self.est.predict_proba(X)[:, 1])
        if self.kind == "decision":
            return np.asarray(self.est.decision_function(X), dtype=np.float64)
        if self.kind == "ft":
            return _ft_logits(self.est, X, self.device)
        raise ValueError(self.kind)

    def __getstate__(self):
        d = dict(self.__dict__)
        if self.kind == "ft":
            torch, _ = _torch()
            m = d["est"]
            d["est"] = {"state": {k: v.cpu() for k, v in m.state_dict().items()}, "cfg": d.get("ft_cfg"),
                        "n_in": self.pre.n_out_}
            d["device"] = "cpu"
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self.kind == "ft" and isinstance(self.est, dict):
            m = build_ft_module(self.est["n_in"], self.est["cfg"])
            m.load_state_dict(self.est["state"])
            self.est = m


def _lr_penalty_kwargs(pen):
    """sklearn>=1.8 deprecates `penalty` in favour of `l1_ratio`; keep both versions working (liblinear = pure l1/l2)."""
    import sklearn
    v = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    return {"l1_ratio": 1.0 if pen == "l1" else 0.0} if v >= (1, 8) else {"penalty": pen}


def class_weights_from(y):
    n, n1 = len(y), int((y == 1).sum())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("fitting subset has a single class")
    return n0 / n1, {0: n / (2.0 * n0), 1: n / (2.0 * n1)}


def fit_core(name, params, df_fit, y_fit, ids_fit, features, seed, cfg: Config, device,
             df_es=None, y_es=None):
    """Fit preprocessing + estimator on df_fit ONLY. FT early-stops on (df_es, y_es), which the caller carved from
    the same training fold. class weights / scale_pos_weight come from this fitting subset only."""
    pre = FoldPreprocessor(features, preproc_kind(name), cfg.ALL_NAN_POLICY).fit(df_fit, ids_fit)
    X = pre.transform(df_fit)
    spw, cw = class_weights_from(y_fit)
    p = dict(params)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        est = LGBMClassifier(objective="binary", scale_pos_weight=spw, n_jobs=cfg.N_JOBS, verbose=-1,
                             random_state=seed, deterministic=True, force_row_wise=True, subsample_freq=1, **p)
        est.fit(X, y_fit); kind = "prob"
    elif name == "XGB":
        from xgboost import XGBClassifier
        est = XGBClassifier(objective="binary:logistic", scale_pos_weight=spw, n_jobs=cfg.N_JOBS, verbosity=0,
                            eval_metric="aucpr", tree_method="hist", random_state=seed, **p)
        est.fit(X, y_fit); kind = "prob"
    elif name == "RF":
        est = RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=cfg.N_JOBS, **p)
        est.fit(X, y_fit); kind = "prob"
    elif name == "GBM":
        est = GradientBoostingClassifier(random_state=seed, **p)
        est.fit(X, y_fit, sample_weight=np.where(y_fit == 1, cw[1], cw[0])); kind = "prob"
    elif name == "SVM":
        pp = dict(p)
        gt = pp.pop("gamma_type", "scale")
        gamma = pp.pop("gamma", None) if gt == "numeric" else gt
        pp.pop("gamma", None)
        est = SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=seed, cache_size=1000,
                  gamma=gamma, **pp)
        est.fit(X, y_fit); kind = "decision"
    elif name in LR_MODELS:
        pp = dict(p)
        pen = pp.pop("penalty", "l2")
        est = LogisticRegression(solver="liblinear", max_iter=2000, random_state=seed,
                                 class_weight=("balanced" if name == "LR_balanced" else None), **_lr_penalty_kwargs(pen), **pp)
        est.fit(X, y_fit); kind = "decision"
    elif name == "FT":
        assert df_es is not None and y_es is not None, "FT needs an inner early-stop subset"
        assert set(np.asarray(df_es["SEQN"])).isdisjoint(set(np.asarray(ids_fit))), "early-stop rows leaked into fit"
        Xe = pre.transform(df_es)
        c = dict(p)
        epochs = c.pop("_epochs"); patience = c.pop("_patience")
        model, hist, sel = train_ft_style(X, y_fit, Xe, y_es, c, seed, device, epochs, patience, cfg.N_JOBS)
        fm = FittedModel(name, pre, model, "ft", device)
        fm.history, fm.selected_epoch, fm.ft_cfg = hist, sel, c
        fm.n_params = int(sum(t.numel() for t in model.parameters()))
        return fm
    else:
        raise ValueError(name)
    fm = FittedModel(name, pre, est, kind, device)
    return fm


class CalibratedModel:
    """Base model + Platt (sigmoid) map fitted on a held-out calibration sample of its own training fold.
    Calibration input: SVM/LR/FT -> raw decision/logit score; tree models -> logit(clip(prob, 1e-6)). Pre-specified."""

    def __init__(self, fm: FittedModel, cal: LogisticRegression, meta: dict):
        self.fm, self.cal, self.meta = fm, cal, meta

    def predict(self, df):
        s = self.fm.score(df)
        return self.cal.predict_proba(s.reshape(-1, 1))[:, 1]

    @property
    def calibration_map(self):
        return {"intercept": float(self.cal.intercept_[0]), "slope": float(self.cal.coef_[0, 0])}


def suggest_params(name, trial, cfg: Config):
    sm = cfg.SMOKE_SPACE
    if name == "LGBM":
        return dict(n_estimators=trial.suggest_int("n_estimators", *((20, 40) if sm else (200, 1000)), step=(20 if sm else 100)),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    num_leaves=trial.suggest_int("num_leaves", *((8, 15) if sm else (31, 127))),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.1, 2.0), reg_alpha=trial.suggest_float("reg_alpha", 0.0, 1.0),
                    min_child_samples=trial.suggest_int("min_child_samples", 10, 50))
    if name == "XGB":
        return dict(n_estimators=trial.suggest_int("n_estimators", *((20, 40) if sm else (200, 1000)), step=(20 if sm else 100)),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    max_depth=trial.suggest_int("max_depth", *((3, 4) if sm else (4, 10))),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.1, 2.0), reg_alpha=trial.suggest_float("reg_alpha", 0.0, 1.0))
    if name == "RF":
        return dict(n_estimators=trial.suggest_int("n_estimators", *((30, 60) if sm else (200, 700)), step=(30 if sm else 100)),
                    max_depth=trial.suggest_int("max_depth", *((4, 8) if sm else (8, 20))),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 30),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]))
    if name == "GBM":
        return dict(n_estimators=trial.suggest_int("n_estimators", *((20, 40) if sm else (100, 500)), step=(20 if sm else 50)),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                    max_depth=trial.suggest_int("max_depth", 3, (4 if sm else 7)),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 30),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]))
    if name == "SVM":
        gt = trial.suggest_categorical("gamma_type", ["scale", "auto", "numeric"])
        p = dict(C=trial.suggest_float("C", 0.01, 100.0, log=True), gamma_type=gt)
        if gt == "numeric":
            p["gamma"] = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)
        return p
    if name in LR_MODELS:
        return dict(C=trial.suggest_float("C", 1e-4, 1e2, log=True), penalty=trial.suggest_categorical("penalty", ["l1", "l2"]))
    if name == "FT":
        d = trial.suggest_categorical("d_token", [16, 32] if sm else [128, 192, 256])
        heads = trial.suggest_categorical("n_heads", [2, 4] if sm else [4, 8])
        return dict(d_token=d, n_heads=heads, n_layers=trial.suggest_int("n_layers", *((1, 2) if sm else (2, 4))),
                    ffn_factor=trial.suggest_categorical("ffn_factor", [2, 4]),
                    attn_dropout=trial.suggest_float("attn_dropout", 0.0, 0.3), ffn_dropout=trial.suggest_float("ffn_dropout", 0.0, 0.3),
                    lr=trial.suggest_float("lr", 1e-5, 1e-3, log=True), weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True))
    raise ValueError(name)


def finalize_params(name, params, cfg: Config, final: bool):
    """Add run-time (non-searched) FT settings so best-params JSON is self-contained."""
    p = dict(params)
    if name == "FT":
        p["_epochs"] = cfg.FT_EPOCHS_FINAL if final else cfg.FT_EPOCHS_TUNE
        p["_patience"] = cfg.FT_PATIENCE_FINAL if final else cfg.FT_PATIENCE_TUNE
    return p


def _best_full_params(name, best_trial):
    p = dict(best_trial.params)
    if name == "SVM" and p.get("gamma_type") != "numeric":
        p.pop("gamma", None)
    return p


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def ece_equal_width(y, p, n_bins=10):
    """Expected calibration error, FIXED rule: 10 equal-width bins on [0,1], count-weighted |mean(p)-mean(y)|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def reliability_bins(y, p, n_bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        rows.append({"bin": k, "lo": k / n_bins, "hi": (k + 1) / n_bins, "n": int(m.sum()),
                     "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                     "obs_rate": float(y[m].mean()) if m.any() else np.nan})
    return rows


def calibration_intercept_slope(y, p):
    """slope: coefficient of logit(p) in an unpenalised logistic regression;
    intercept (calibration-in-the-large): intercept with slope fixed at 1 (offset logit(p))."""
    from scipy.optimize import brentq
    y = np.asarray(y, float)
    lp = logit(p)
    slope = float(LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000).fit(lp.reshape(-1, 1), y).coef_[0, 0])
    f = lambda a: float(np.sum(y - expit(a + lp)))
    try:
        a = brentq(f, -20, 20)
    except ValueError:
        a = np.nan
    return float(a), slope


def threshold_for_specificity(y, p, target):
    """Smallest threshold t (predict positive iff p >= t) whose specificity on THIS sample is >= target."""
    y, p = np.asarray(y), np.asarray(p)
    neg = np.sort(p[y == 0])
    cands = np.unique(p)
    spec = np.searchsorted(neg, cands, side="left") / len(neg)
    ok = np.where(spec >= target)[0]
    return float(cands[ok[0]]) if len(ok) else float(cands[-1] + 1e-9)


def threshold_max_kappa(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    cands = np.unique(p)
    tp = len(pos) - np.searchsorted(pos, cands, side="left")
    fp = len(neg) - np.searchsorted(neg, cands, side="left")
    n = len(y)
    fn, tn = len(pos) - tp, len(neg) - fp
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kap = np.where(pe < 1, (po - pe) / (1 - pe), 0.0)
    return float(cands[int(np.argmax(kap))])


def metrics_at_threshold(y, p, t):
    y, p = np.asarray(y).astype(int), np.asarray(p)
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    n = tp + tn + fp + fn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kap = (po - pe) / (1 - pe) if pe < 1 else np.nan
    return {"threshold": float(t), "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn), "sensitivity": sens,
            "specificity": spec, "PPV": ppv, "NPV": npv, "F1": f1, "kappa": kap, "n_flagged": int(tp + fp)}


def select_thresholds(y_thr, p_thr):
    """All three frozen rules are selected on the 20% threshold-selection partition ONLY."""
    out = {}
    for rule, t in (("kappa", threshold_max_kappa(y_thr, p_thr)), ("spec90", threshold_for_specificity(y_thr, p_thr, 0.90)),
                    ("spec95", threshold_for_specificity(y_thr, p_thr, 0.95))):
        m = metrics_at_threshold(y_thr, p_thr, t)
        out[rule] = {"threshold": t, "thr_set_sensitivity": m["sensitivity"], "thr_set_specificity": m["specificity"]}
    return out


def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_auc_cov(y, preds):
    """Fast DeLong (Sun & Xu 2014). preds: (k, n). Returns aucs (k,), cov (k,k)."""
    y = np.asarray(y).astype(int)
    preds = np.atleast_2d(preds)
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx, ty, tz = (np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n)))
    for r in range(k):
        tx[r], ty[r] = _midrank(pos[r]), _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov)


def auc_ci_delong(y, p, alpha=0.05):
    a, c = delong_auc_cov(y, np.asarray(p)[None, :])
    se = float(np.sqrt(c[0, 0]))
    z = sps.norm.ppf(1 - alpha / 2)
    return float(a[0]), max(0.0, float(a[0] - z * se)), min(1.0, float(a[0] + z * se)), se


def delong_paired(y, p_ref, p_new, alpha=0.05):
    a, c = delong_auc_cov(y, np.vstack([p_ref, p_new]))
    d = a[1] - a[0]
    var = c[0, 0] + c[1, 1] - 2 * c[0, 1]
    se = float(np.sqrt(max(var, 1e-18)))
    z = d / se
    zc = sps.norm.ppf(1 - alpha / 2)
    return {"auc_ref": float(a[0]), "auc_new": float(a[1]), "delta_auc": float(d), "se": se, "ci_lo": float(d - zc * se),
            "ci_hi": float(d + zc * se), "z": float(z), "p_value": float(2 * sps.norm.sf(abs(z)))}


def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def wilson_ci(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = sps.norm.ppf(1 - alpha / 2)
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def rao_wu_multipliers(strata, psu, n_rep, seed):
    strata, psu = np.asarray(strata), np.asarray(psu)
    n = len(strata)
    mult = np.ones((n_rep, n))
    rng = np.random.default_rng(seed)
    df, n_single = 0, 0
    for h in np.unique(strata):
        rows_h = np.where(strata == h)[0]
        psus = np.unique(psu[rows_h])
        nh = len(psus)
        if nh < 2:
            n_single += 1
            continue
        df += nh - 1
        draws = rng.integers(0, nh, size=(n_rep, nh - 1))
        counts = np.stack([(draws == j).sum(1) for j in range(nh)], axis=1)        # (n_rep, nh)
        fac = nh / (nh - 1.0) * counts
        for j, pj in enumerate(psus):
            mult[:, rows_h[psu[rows_h] == pj]] = fac[:, [j]]
    return mult, df, n_single
