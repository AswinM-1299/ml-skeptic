# Choosing a validation scheme

Ask one question first: **what will be new at prediction time?** The validation split must make exactly that thing new.

| New at deployment | Split | scikit-learn |
|---|---|---|
| Nothing (i.i.d. rows, e.g. new transactions from the same population) | Stratified K-fold | `StratifiedKFold(shuffle=True)` |
| Person / subject / patient / user / device / well / site | Group K-fold, leave-one-group-out | `GroupKFold`, `StratifiedGroupKFold`, `LeaveOneGroupOut` |
| Time (forecasting, anything with drift) | Forward chaining with a gap | `TimeSeriesSplit(gap=...)`; purged/embargoed K-fold in finance |
| Both a new entity and the future | Group-aware time split | split by time, then drop training groups that appear in the test period |
| Spatial location | Spatial blocks / buffered leave-one-out | `GroupKFold` on spatial clusters or tiles |

## Practical rules
- **Count independent units, not rows.** 12 subjects × 400 windows is n = 12 for inference. Report mean ± sd across folds and per-fold results.
- **Nested CV for tuning:** inner loop selects hyperparameters on training groups; outer loop estimates performance. `GridSearchCV(..., cv=GroupKFold())` inside `cross_val_score(..., cv=LeaveOneGroupOut(), groups=..., params={"groups": groups})`.
- **Early stopping inside group CV:** hold out one or more *training* groups as the validation set for each outer fold.
- **Small number of groups (< 10):** leave-one-group-out estimates are high-variance; show the per-group table and avoid over-interpreting the mean.
- **CV ≠ leaderboard / production?** The split probably doesn't match the deployment question (distribution shift, groups, time). Diagnose with adversarial validation: train a classifier to tell train from test; if AUC ≫ 0.5, find the features that separate them.
- **Final model:** after choosing the protocol, retrain on all training data with the chosen hyperparameters (number of epochs/trees fixed from CV, not re-early-stopped on the test set).
