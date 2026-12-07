# Temporal evaluation of machine-learning classifiers for HbA1c-defined diabetes in NHANES

Code, derived analysis files and results for the manuscript on classifying HbA1c-defined diabetes (HbA1c ≥6.5%) from 42 non-glycemic predictors. Models were developed on NHANES 2011–2018 (cycles G–J) and evaluated, after locking, on NHANES August 2021–August 2023 (cycle L).

## Repository structure

| Path | Contents |
|---|---|
| `notebooks/00_data_preparation.ipynb` | Data-preparation notebook (version 11): reads the NHANES XPT files, builds the cohorts and outcomes, and writes the analysis files |
| `notebooks/01_train.ipynb` | Notebook 1 of 2: development on cycles G–J (tuning, calibration, stacking, threshold selection) |
| `notebooks/02_evaluate.ipynb` | Notebook 2 of 2: remaining development work, the pre-evaluation lock, evaluation on cycle L after the lock is verified, survey-weighted and sensitivity analyses, figures |
| `src/` | Python modules written by the notebooks (`nh_engine.py`, `nh_models.py`, `nh_phaseA.py`, `nh_phaseB.py`) |
| `data/` | Analysis files: `NHANES_TRAIN_GtoJ_RAW.csv`, `NHANES_VAL_L_RAW.csv` (missing predictor values preserved) and `C04_full_survey_frame.csv` (cycle-L survey design frame) |
| `results/tables/` | All result tables reported in the manuscript and supplement |
| `results/predictions/` | SEQN-linked predicted probabilities for every model |
| `results/audit/` | `PRE_CYCLE_L_LOCK.json` (SHA-256 hashes of every fitted model and threshold, written before cycle L was loaded), execution log, run configuration, environment and file checksums |
| `results/RUN_NOTES.md` | Notes on the scope and limitations of the run |
| `figures/` | Manuscript and supplementary figures (file names are mapped to the manuscript numbering below) |
| `scripts/` | `make_figures.py` (figures from the result tables) and `make_diagrams.py` |
| `extra_analysis/` | Post hoc analysis added during revision: the full-cohort stack and LightGBM scored in the screened cycle-L participants at their locked full-cohort spec90 thresholds (`full_model_in_screened.py` and its output `.csv`; manuscript Section 2.9.1) |

## Figure files

The figure files keep the names written by `scripts/make_figures.py`. Their numbers in the manuscript are:

| File | Manuscript |
|---|---|
| `Fig1_flow_final.png` | Figure 1 |
| `Fig2_workflow_final.png` | Figure 2 |
| `Fig3_ROC_PR.png` to `Fig8_component_ablation.png` | Figures 3 to 8 |
| `FigS11_paired_differences.png` | Supplementary Figure S1 |
| `FigS4_decision_curve.png` | Supplementary Figure S2 |
| `FigS5_decision_curve_weighted.png` | Supplementary Figure S3 |
| `FigS6_referral.png` | Supplementary Figure S4 |
| `FigS3_group_ablation.png` | Supplementary Figure S5 |
| `FigS1_SHAP.png` | Supplementary Figure S6 |
| `FigS2_permutation.png` | Supplementary Figure S7 |
| `FigS7_seeds.png` | Supplementary Figure S8 |
| `FigS8_forward.png` | Supplementary Figure S9 |
| `FigS9_missingness.png` | Supplementary Figure S10 |
| `FigS10_distribution_shift.png` | Supplementary Figure S11 |

The result tables in `results/tables/` keep the numbering of the analysis run (T01 to T30); each Supplementary Table caption describes its content.

## Data

NHANES public-use data are available from the CDC National Center for Health Statistics (https://wwwn.cdc.gov/nchs/nhanes/). The files in `data/` are derived from those data and contain no directly identifiable information.

## Reproducing the analysis

The notebooks were run on Kaggle with an NVIDIA Tesla T4 GPU. The software versions are recorded in `results/audit/environment.json`, and the seeds and settings are in `results/audit/run_config.json`.

1. Run `notebooks/00_data_preparation.ipynb` on the NHANES XPT files to create `NHANES_TRAIN_GtoJ_RAW.csv` and `NHANES_VAL_L_RAW.csv`, or use the copies in `data/`. The cycle-L survey design frame `C04_full_survey_frame.csv`, which notebook 2 reads, is not written by this notebook and is provided in `data/`.
2. Run `notebooks/01_train.ipynb` for the development work on cycles G–J.
3. Run `notebooks/02_evaluate.ipynb`. It completes development, writes and verifies the lock file, and only then loads cycle L.
4. Optionally, run `python scripts/make_figures.py <run_dir> <out_dir>` to redraw the figures from the tables.
5. Optionally, run `python extra_analysis/full_model_in_screened.py results extra_analysis/full_model_in_screened.csv` for the post hoc analysis. It reads only the archived cycle-L predictions and the locked thresholds; nothing is refitted.

Edit the input paths at the top of each notebook to point to your copy of the data.

Fitted model files (about 316 MB) are not included because of their size. Their SHA-256 hashes are listed in `results/audit/PRE_CYCLE_L_LOCK.json`.

## Notes

Cycle L had been evaluated in earlier exploratory analyses of these data. In this run, every model and threshold was fitted and locked before cycle L was loaded. See `results/RUN_NOTES.md` and the manuscript (Sections 2.2, 2.4 and 4.7).

## Citation

Manuscript under review. Citation details will be added on publication.

Archived at Zenodo (all versions): https://doi.org/10.5281/zenodo.24798292

## License

MIT License (see `LICENSE`). The NHANES source data are public-use data from CDC/NCHS.
