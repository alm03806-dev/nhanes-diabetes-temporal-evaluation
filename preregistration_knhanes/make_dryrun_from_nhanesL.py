"""Plumbing test only: write NHANES cycle L in KNHANES column names so validate_knhanes.py can be run end to end
before any KNHANES data exist. Cycle L is development data for the locked models, so the numbers are NOT validation results.
Usage: python make_dryrun_from_nhanesL.py NHANES42_kaggle_dataset.zip OUT_DIR"""
import sys, os, zipfile, numpy as np, pandas as pd
L = pd.read_csv(zipfile.ZipFile(sys.argv[1]).open("NHANES_VAL_L_RAW.csv"))
q = np.ceil(L.INDFMPIR.rank(pct=True) * 4).clip(1, 4)
k = pd.DataFrame({"year": 2022, "age": L.RIDAGEYR, "sex": L.RIAGENDR,
    "edu": L.DMDEDUC2.map({1: 1, 2: 2, 3: 3, 4: 4, 5: 4}), "ho_incm": q,
    "HE_ht": L.BMXHT, "HE_wt": L.BMXWT, "HE_BMI": L.BMXBMI, "HE_wc": L.BMXWAIST, "HE_sbp": L.SBP_MEAN, "HE_dbp": L.DBP_MEAN,
    "HE_mPLS": L.BPXPLS, "HE_chol": L.LBXTC, "HE_HDL_st2": L.HDL, "HE_ast": L.LBXSASSI, "HE_alt": L.LBXSATSI,
    "HE_crea": L.LBXSCR, "HE_Uacid": L.LBXSUA, "HE_WBC": L.LBXWBCSI, "HE_RBC": L.LBXRBCSI, "HE_HB": L.LBXHGB, "HE_HCT": L.LBXHCT,
    "HE_Bplt": L.LBXPLTSI, "BS1_1": L.SMQ020.map({1: 2, 2: 3}), "DI3_dg": L.MCQ160F.map({1: 1, 2: 0}),
    "DI5_dg": L.MCQ160C.map({1: 1, 2: 0}), "DI6_dg": L.MCQ160D.map({1: 1, 2: 0}),
    "DE1_dg": L.KNOWN_DM.map({1: 1, 0: 0}), "HE_prg": 0, "HE_HbA1c": np.where(L.Target == 1, 7.0, 5.5),
    "wt_itvex": L.WTMEC2YR, "kstrata": L.SDMVSTRA, "psu": L.SDMVPSU})
os.makedirs(sys.argv[2], exist_ok=True); k.to_csv(os.path.join(sys.argv[2], "dryrun_nhanesL.csv"), index=False)
print(k.shape)
