"""Full-cohort stack and LightGBM, at their locked full-cohort spec90 thresholds, scored in the screened cycle-L subset.
Uses only archived cycle-L predictions and locked thresholds (no refitting, no model files).
Isolates the effect of prevalence on PPV: same model, same threshold, lower-prevalence population."""
import sys, pandas as pd
from sklearn.metrics import roc_auc_score
import math
def wilson(k, n, z=1.959963984540054):
    p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return c - h, c + h
R = sys.argv[1]; OUT = sys.argv[2]
full = pd.read_csv(f"{R}/predictions/cycleL_main_FULL.csv")
scr = pd.read_csv(f"{R}/predictions/cycleL_main_SCREENED.csv")
op = pd.read_csv(f"{R}/tables/T04_operating_points.csv")
sub = full[full.SEQN.isin(scr.SEQN)]
assert len(sub) == len(scr) == 4888, len(sub)
chk = sub.merge(scr[["SEQN", "y"]], on="SEQN"); assert (chk.y_x == chk.y_y).all()
rows = []
for m in ["STACK", "LGBM"]:
    t = op.query("population=='FULL' and model==@m and rule=='spec90'").threshold.item()
    for name, d in [("FULL cohort", full), ("screened subset", sub)]:
        f = d[m] >= t; y = d.y == 1
        tp, fp, fn, tn = int((f & y).sum()), int((f & ~y).sum()), int((~f & y).sum()), int((~f & ~y).sum())
        lo, hi = wilson(tp, tp + fp)
        rows.append(dict(model=m, threshold=t, scored_in=name, n=len(d), positives=int(y.sum()),
                         prevalence=y.mean(), auc=roc_auc_score(y, d[m]), TP=tp, FP=fp, FN=fn, TN=tn,
                         sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), PPV=tp / (tp + fp), PPV_lo=lo, PPV_hi=hi,
                         FP_per_TP=fp / tp))
out = pd.DataFrame(rows); out.to_csv(OUT, index=False); print(out.round(4).to_string())
# self-check: full-cohort row must reproduce T04
s = out.query("model=='STACK' and scored_in=='FULL cohort'").iloc[0]; assert (s.TP, s.FP) == (458, 581)
lo, hi = wilson(458, 1039); assert abs(lo - 0.41089259) < 1e-6 and abs(hi - 0.47116043) < 1e-6  # matches T04 PPV CI
