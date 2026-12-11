# Leakage patterns checklist

Go through every item. For each, answer *yes / no / can't tell* and cite the code.

## A. Preprocessing order (scanner: MS001–MS003, MS011)
- [ ] Every step that learns from data (scaling, imputation, PCA/ICA, encoders, vocabularies, feature selection, resampling, outlier removal, normalisation statistics, target/mean encoding) is fitted **after** the split, on training rows only.
- [ ] Inside cross-validation these steps are part of a `Pipeline` (or re-fitted inside the fold loop), not applied once before `cross_val_score`.
- [ ] "Per-subject normalisation" uses only that subject's *own* data, which is legitimate at test time only if the deployment also sees that subject's unlabeled data first. Say which.
- [ ] Augmentation is applied after the split (augmented copies of a test sample must not be in training).

## B. Split unit (scanner: MS006)
- [ ] Identify the deployment question: new rows of known entities, or **new entities** (patients, subjects, users, wells, sites, devices), or **the future**?
- [ ] The split matches it: `GroupKFold` / `LeaveOneGroupOut` / `StratifiedGroupKFold` for entities; `TimeSeriesSplit` or a forward-chaining split (with a gap/embargo ≥ the feature look-back window) for time.
- [ ] Sliding windows: overlapping windows from the same recording are never on both sides.
- [ ] Exact and near-duplicate rows were removed or kept within one split (hash rows / images; check augmentations, re-sampled recordings, repeated measurements).

## C. Test-set reuse (scanner: MS004, MS005)
- [ ] The test set is used exactly once, at the end.
- [ ] Early stopping, `ReduceLROnPlateau`, checkpoint selection, threshold tuning, hyperparameter search, model/architecture choice and feature choice all use a validation split carved from training data (or an inner CV).
- [ ] In leave-one-subject-out: the held-out subject is not used for early stopping; use another *training* subject (or inner GroupKFold) instead.
- [ ] Kaggle: repeatedly choosing submissions by public LB is test-set reuse; trust CV that agrees with LB, not LB alone.

## D. Target leakage
- [ ] No feature is computed from the label or from information only available after the prediction time (post-outcome lab values, "days_until_churn", future prices, the total of a period that includes the target day).
- [ ] Aggregates (rolling means, group statistics, frequency encodings) are computed without the row's own label and without future rows.
- [ ] IDs, file names, timestamps, scanner/hospital/site codes or image borders don't encode the class (check feature importances: a top feature that is an ID or a date is a red flag).
- [ ] For competitions: any "magic" feature (row order, leaked columns) is called out as such.

## E. Metrics and reporting (scanner: MS008–MS010)
- [ ] Every reported number and figure is computed on held-out predictions. Plots titled "CV"/"LOSO"/"test" are produced from the corresponding out-of-fold predictions, not from a final model trained on everything.
- [ ] No hand-typed result arrays; demo/synthetic figures are labelled as such.
- [ ] The decision threshold used in deployment is the one the metrics are reported at.
- [ ] Class imbalance: accuracy is accompanied by balanced accuracy, per-class recall, PR-AUC or similar.

## F. Hygiene (scanner: MS007)
- [ ] No credentials in code or notebook outputs (API keys, tunnel tokens, database URLs). If found: revoke, then remove from history.
- [ ] Seeds fixed and reported; results averaged over several seeds when differences are small.

## Typical magnitude (pure-noise demo in this repo, `examples/noise_demo.py`)
| Mistake | Leaky | Honest |
|---|---|---|
| Feature selection before CV (100 rows × 5000 features) | 85 % | 48 % |
| Random K-fold on per-subject data (20 subjects) | 100 % | 57 % |
| Best of 50 runs picked on test | 62 % | 51 % |
| Accuracy on training data | 100 % | 54 % |
