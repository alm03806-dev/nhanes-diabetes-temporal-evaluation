# Preregistration protocol (final draft for registration, 17 December 2026)

**Working title:** Laboratory-based classifiers versus guideline criteria for selecting adults for HbA1c testing: development in the US NHANES and external validation in the Korea National Health and Nutrition Examination Survey (KNHANES)

**Registry:** OSF Registries (preregistration template). This protocol must be timestamped **before any KNHANES outcome variable (HbA1c, diabetes questionnaire items) is read or tabulated.** KNHANES codebooks may be read before registration so that the predictor set can be fixed.

**Status of prior data use.**
- NHANES 2011–2018 (cycles G–J) and August 2021–August 2023 (cycle L) were analyzed in an earlier study (Manuscript V19).
- Both are treated here as development data only.
- No KNHANES data had been downloaded or analyzed when this protocol was written.

---

## 1. Objectives

1. **Primary.** Estimate how efficiently a classifier developed in NHANES selects adults for HbA1c testing in KNHANES, compared with guideline criteria. The classifier uses routine examination and laboratory results.
2. **Secondary.**
   - Discrimination, calibration and clinical utility in KNHANES.
   - Distribution of missed cases by age group and sex.
   - Cost per case found.

## 2. Data

| | Development | External validation |
|---|---|---|
| Source | NHANES 2011–2018 and August 2021–August 2023 (public) | KNHANES 2016–2024. HbA1c has been measured in all examinees aged ≥10 years since 2011, and serum uric acid since 2016 (KNHANES IX guidebook, pp. 79–81). |
| Population | Adults ≥20 years, non-pregnant, with HbA1c measured | Same |
| Design variables | Weights, strata, PSU | Examination weight `wt_itvex` (pooled weights per the guidebook), strata `kstrata`, cluster `psu` |

**Primary analysis population: screened adults.** These are adults without a self-reported diagnosis of diabetes and without diabetes medication or insulin. The full adult population is secondary.

## 3. Outcome

HbA1c ≥6.5% (48 mmol/mol) on a single measurement. Glucose is not used in the outcome.

## 4. Predictors

The predictors are the variables available with equivalent definitions in both surveys. The final list is fixed in Appendix A: 32 predictors (31 of the 42 NHANES predictors, with stroke kept and coronary items combined, plus household income quartile in place of the income-to-poverty ratio).

| Group | Predictors |
|---|---|
| Demographic | Age, sex, any college education (yes/no), household income quartile |
| Examination | Height, weight, BMI, waist circumference, systolic and diastolic BP, pulse |
| Derived | Pulse pressure, mean arterial pressure, waist-to-BMI ratio, obesity, abdominal obesity, hypertension (NHANES definitions applied to raw values in both surveys) |
| History | Stroke; ischemic heart disease (NHANES: coronary heart disease or angina; KNHANES: myocardial infarction or angina); smoking ever (≥100 cigarettes) |
| Laboratory | Total cholesterol, HDL cholesterol, total-to-HDL ratio, AST, ALT, creatinine, uric acid, white cell count, red cell count, hemoglobin, hematocrit, platelet count |

**Excluded predictors:**
- race and ethnicity, because the variable does not exist in KNHANES;
- sodium, potassium, chloride, albumin, lymphocyte % and RDW, because KNHANES does not measure them;
- GGT, because KNHANES measured it only in 2010–2011;
- congestive heart failure, because KNHANES has no equivalent item;
- glucose and any diabetes-related item;
- any variable defined differently in the two surveys.

**Laboratory harmonization.** Both surveys report these measurements in the same units (mg/dL, IU/L, 10³/µL, 10⁶/µL, g/dL, %), so no unit conversion is needed. No cross-survey calibration of laboratory values is applied in the primary analysis. Any difference in laboratory method is part of the transportability being tested.

## 5. Models (fixed before validation)

**Primary model.** Logistic regression with restricted cubic splines (3 knots) for age, BMI and waist, and an L2 penalty.
- The penalty is chosen by 5-fold cross-validation grouped by PSU in the development data (adults aged ≥20 years; G–J weights × 4/5, L weights × 1/5).
- It is fitted with survey weights normalized to the sample size.
- Logistic regression is primary because the earlier study found no advantage of complex learners in the screened population.

**Secondary model.** LightGBM with 50 random-search configurations, cross-validation grouped by PSU, and Platt calibration on out-of-fold predictions.

**Calculator model (LR15).** Logistic regression on the 15 predictors with the largest standardized effects in the primary model (linear terms only, L2 penalty by the same grouped cross-validation), locked with its coefficients for use as an online calculator.

**Missing data.** Continuous predictors are imputed with the development medians; categorical predictors get the development mode. There is no imputation within KNHANES. A multiple-imputation analysis is a sensitivity analysis.

**Locking.**
- All model files, thresholds and the analysis code are committed to the public GitHub repository and their SHA-256 hashes are listed in Appendix B before registration.
- The validation code may not be changed after the KNHANES outcome is read, except to fix errors. Any such fix is documented with the reason.

## 6. Thresholds and selection strategies

| Strategy | Definition |
|---|---|
| Model, locked threshold | Threshold giving 90% specificity in screened development out-of-fold predictions |
| Model, matched volume | Same number of adults selected as each guideline rule, in the validation data |
| USPSTF 2021 | Age 35–70 years and BMI ≥23 kg/m² in KNHANES (Asian cutoff); BMI ≥25 in NHANES, ≥23 for Asian American adults |
| ADA (age only) | All adults aged ≥35 years |
| Korean national guideline (KDA 2025, Rec. 2.1) | All adults aged ≥35 years, and adults aged 19–34 years with ≥1 risk factor measurable in KNHANES: BMI ≥23 kg/m², waist ≥90 cm (men) or ≥85 cm (women), BP ≥140/90 mmHg or antihypertensive medication, HDL <35 mg/dL, triglycerides ≥250 mg/dL, or diabetes in a parent or sibling |
| Age-35-plus-BMI rule | Age ≥35 years and BMI above the population cutoff, with no upper age limit |

## 7. Estimands

**Primary.**

- **(P1) Tests per positive found.** For each strategy: the number selected divided by the true positives selected. The model at its locked threshold is compared with USPSTF as the ratio of tests per positive found, with a 95% CI.
- **(P2) Tests saved at equal yield.** The fraction of the ADA (age-only) rule's tests that the primary model saves when, ranking participants from the highest predicted risk, it finds as many positive participants as the rule. Reported with a 95% CI.
  - The ADA rule is the primary comparator for P2 because it has no upper age limit; the earlier study showed that the upper age limit of the USPSTF criteria explains most of the gap at matched volume.
  - An equal-yield comparison is used because rules that select most adults (ADA, KDA) leave little room for a sensitivity difference at matched volume.
  - The same quantity is reported for USPSTF, KDA and the age-35-plus-BMI rule as secondary estimands.

**Secondary.**
- ROC-AUC and average precision.
- Calibration-in-the-large and calibration slope; flexible calibration curve if there are at least 200 events.
- Sensitivity, specificity and PPV at the locked threshold.
- Sensitivity difference from each rule at matched volume.
- Net benefit at threshold probabilities of 0.02–0.20.
- Recalibration-in-the-large (intercept only, estimated in KNHANES) as a reported update, never in place of the primary estimates.

**Fairness.**
- Sensitivity and number of missed cases by age group (20–39, 40–59, 60–69, ≥70 years) and sex, for each strategy.
- In NHANES only, also by race and ethnicity.

**Economics.**
- Cost per case found = number tested × HbA1c unit cost ÷ cases found.
- Scenarios:
  - (a) laboratory results already on record (model cost 0);
  - (b) laboratory panel bought for screening.
- Unit costs come from the US CMS Clinical Laboratory Fee Schedule and the Korean National Health Insurance fee schedule current at analysis.
- One-way sensitivity analysis on the unit costs.

## 8. Statistical analysis

- **Unweighted estimates are primary**, because they describe performance in the participants tested.
- Survey-weighted estimates use the examination weights, with intervals from the same PSU cluster bootstrap within year, and are reported alongside.
- **Confidence intervals** come from 2,000 bootstrap resamples, stratified by survey year and paired across strategies. The resamples are cluster bootstrap by PSU where PSU is released, and participant bootstrap otherwise.
- No hypothesis tests are used for model selection. Only the estimates in Section 7 are reported.
- **Reverse direction (exploratory).** The same specification is fitted in KNHANES and validated on NHANES cycle L. Its code is not part of the locked bundle, cycle L was used earlier, and it is reported as exploratory.

## 9. Sample size

- External validation should have at least 100 events, preferably 200 or more, for precise calibration (Riley et al., BMJ 2024; Collins et al., Stat Med 2016).
- KNHANES years are pooled, starting from the most recent, until the screened population contains **≥200 participants with HbA1c ≥6.5%**.
- The pooling rule is fixed now: start from the most recent year and add earlier years, never beyond 2016 (because uric acid is available from 2016).
- Only the count of events is examined to apply this rule, not their relation to predictors. This count is checked by a script that prints only N and the event count. The script output is archived.

## 10. Sensitivity analyses (prespecified)

1. Full adult population.
2. Multiple imputation (20 imputations).
3. Complete cases only.
4. USPSTF with BMI ≥25 in KNHANES.
5. Excluding participants with anemia (WHO hemoglobin cutoffs) or eGFR <60, because HbA1c is less reliable in these conditions.
6. LightGBM in place of logistic regression.

## 10a. Analysis code and dry run

- The full analysis is `validate_knhanes.py`, hashed in Appendix B. It reads the KNHANES basic DB files, applies the Appendix A harmonization and the locked models, and writes every estimand in Sections 7 and 10.
- The pooling rule (Section 9) is applied with `validate_knhanes.py --count-only`, which prints only N and event counts by year.
- Before registration, the code was run end to end on NHANES cycle L rewritten in KNHANES variable names (`make_dryrun_from_nhanesL.py`). Cycle L is development data for the locked models, so the dry run tests the code only; its numbers are not validation results and are not reported.

## 11. Deviations

All deviations from this protocol are listed in the paper with reasons.

## 12. Reporting

TRIPOD+AI (2024). Code, model files and harmonization tables are public. KNHANES data are redistributed only as permitted by the KDCA data-use terms.

---

### Appendix A: predictor and guideline harmonization table

Source: KNHANES IX (2022–2024) raw-data user guidebook, pages as cited. Availability across 2016–2024 is from the year tables on pp. 79–81. Final codes are to be checked against the 2016–2021 guidebooks (KNHANES VII and VIII) before registration.

| Predictor | NHANES | KNHANES | Units / conversion |
|---|---|---|---|
| Age | RIDAGEYR | age | years |
| Sex | RIAGENDR | sex | 1 male, 2 female in both |
| Education | DMDEDUC2 4–5 = any college | edu 4 = college or higher | binary |
| Income | INDFMPIR, converted to quartiles within cycle | ho_incm (household quartile) | ordinal 1–4 |
| Height, weight | BMXHT, BMXWT | HE_ht, HE_wt | cm, kg |
| BMI | BMXBMI | HE_BMI | kg/m² |
| Waist | BMXWAIST | HE_wc | cm |
| Systolic / diastolic BP | mean of readings | HE_sbp, HE_dbp (mean of 2nd and 3rd readings) | mmHg |
| Pulse | BPXPLS (60 s) | HE_mPLS (60 s); HE_PLS_30 × 2 when only the 30-s count is recorded | beats/min |
| Total cholesterol | LBXTC | HE_chol | mg/dL |
| HDL cholesterol | LBDHDD | HE_HDL_st2 | mg/dL |
| AST, ALT | LBXSASSI, LBXSATSI | HE_ast, HE_alt | IU/L |
| Creatinine | LBXSCR | HE_crea | mg/dL |
| Uric acid | LBXSUA | HE_Uacid | mg/dL |
| White cells | LBXWBCSI | HE_WBC | 10³/µL |
| Red cells | LBXRBCSI | HE_RBC | 10⁶/µL |
| Hemoglobin | LBXHGB | HE_HB | g/dL |
| Hematocrit | LBXHCT | HE_HCT | % |
| Platelets | LBXPLTSI | HE_Bplt | 10³/µL |
| Smoking ever | SMQ020 (≥100 cigarettes) | BS1_1 (lifetime cigarette smoking; ≥5 packs = 100 cigarettes) | yes/no |
| Stroke | MCQ160F | DI3_dg | doctor diagnosis |
| Ischemic heart disease | MCQ160C (coronary heart disease) or MCQ160D (angina) | DI5_dg (myocardial infarction) or DI6_dg (angina) | doctor diagnosis; the definitions differ slightly and the difference is acknowledged |
| Outcome | LBXGH ≥6.5% | HE_HbA1c ≥6.5% | % (NGSP) |
| Diagnosed diabetes | DIQ010, DIQ050, DIQ070 | DE1_dg, DE1_31 (insulin), DE1_32 (oral agents) | used to define the screened population |

**Guideline rules.**
- USPSTF: age 35–70 years and BMI ≥23 kg/m² (Asian cutoff) in KNHANES.
- ADA (age only): age ≥35 years.
- Korean Diabetes Association: Kang S, et al. 2025 Clinical Practice Guidelines for Diabetes Management in Korea. Diabetes Metab J. 2025;49(4):582–783. doi:10.4093/dmj.2025.0469. The guideline's full risk-factor list (its Supplementary Table 4) includes items not measured in KNHANES; only the measurable items above are used.

### Appendix B: locked artefacts

Models locked on 17 December 2026 by `train_lock.py` (seed 2026), before any KNHANES data were downloaded. Files are in `preregistration_knhanes/locked/` of the public repository. Hashes are of the files as stored in git (LF line endings).

| File | SHA-256 |
|---|---|
| `development_oof_summary.csv` | `50700556e6f180f6727d625afdcb20c4f86fe8b939185f843fd40a6efb5a9868` |
| `locked_FULL.joblib` | `ac027ca7c54d6a34a8cefc8cbbf093bebdd97a08bd922385c455835cb46c7200` |
| `locked_FULL.json` | `7c79b55d42c6625375c19282c1a4afd87009fccc0b05c984ff496c355bca4b2e` |
| `locked_SCREENED.joblib` | `3c773a11e056b8aaa6217ddc243992be538dd6a1ab3ec5b5563198f7c7edb8fc` |
| `locked_SCREENED.json` | `6adba66809505c1e999091cb9348078cc9824f35943c47870bef28028e76f0ce` |
| `train_lock.py` | `2d327fc9da054558204000004570fb1b9a90b5cc4f065723c0205aba52f71ee5` |
| `validate_knhanes.py` | `096f01eff31a2b042775adc990915de9bf379bfd21c60d821075b868a81c0611` |
| `make_dryrun_from_nhanesL.py` | `3fe7cb093c0f92038ac911e6ba922a5a6252bd92296f6b1f1e361ef9fda471ea` |

Development out-of-fold performance (grouped 5-fold CV; screened: n = 21,500, 595 events; full: n = 26,143, 3,362 events):

| Population | Model | OOF ROC-AUC | Sensitivity at spec90 | Locked threshold |
|---|---|---|---|---|
| Screened | LR_RCS (primary) | 0.811 | 0.435 | 0.0530 |
| Screened | LR15 | 0.799 | 0.424 | 0.0503 |
| Screened | LGBM | 0.817 | 0.459 | 0.0633 |
| Full | LR_RCS | 0.827 | 0.464 | 0.2450 |
| Full | LR15 | 0.806 | 0.418 | 0.2248 |
| Full | LGBM | 0.846 | 0.511 | 0.2726 |

LR15 predictors (screened): age, HDL, red cell count, hemoglobin, BMI, waist, creatinine, ALT, uric acid, obesity, total cholesterol, pulse, income quartile, waist-to-BMI ratio, weight.

### Items to confirm before registration

Confirmed from the KNHANES VII (2016–2018), VIII (2019–2021) and IX (2022–2024) guidebooks:
- Every Appendix A variable is present in all three; `HE_PLS_30` exists only from 2019, so 2016–2018 use `HE_mPLS` (60-s pulse) directly.
- HbA1c is measured in all examinees aged ≥10 since 2011.
- Design variables `kstrata`, `psu` and `wt_itvex` are in the public files.
- Platelets are available in all years from 2009; GGT is not (2010–2011 only).
- Uric acid is available from 2016, which sets the start year.
- Pulse is available (`HE_mPLS`).
- Basic DB download did not show a login requirement. Registration (name, affiliation, email, mobile verification) is needed only for linked data and research-data applications.

Still open:

- KDCA data-use terms (KOGL "attribution" type applies to the guidebook; data terms still to be read).
