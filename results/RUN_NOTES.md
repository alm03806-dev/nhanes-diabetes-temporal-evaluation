# Run notes (keep with the results)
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
