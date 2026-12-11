---
name: cv-design
description: Designs a leakage-free validation scheme (train/validation/test split, cross-validation, nested CV, early-stopping holdout) that matches how a model will be used, for grouped data (subjects, patients, users, sites), time series, spatial data and competitions. Use when the user is setting up model evaluation, choosing between KFold, GroupKFold, TimeSeriesSplit or leave-one-subject-out, or when cross-validation and leaderboard/production scores disagree.
license: MIT
metadata:
  author: AswinM-1299
  version: "0.1.0"
---

# CV Design

Produce a validation plan the user can paste into their code, and explain why it answers the question they actually care about.

## Steps

1. **Find the deployment question.** Ask (or infer from the data and code) what will be new when the model is used: new rows, new *entities* (subject, patient, user, device, well, site), the *future*, or a new location. If several apply, the split must make all of them new.
2. **Inspect the data for structure.** Look for ID-like columns, timestamps, recording/session/file columns, and overlapping windows. Count rows per entity and the number of entities. If more than one row belongs to an entity, a plain random split is almost certainly wrong.
3. **Pick the scheme** using this table:

   | New at deployment | Scheme |
   |---|---|
   | nothing (i.i.d.) | `StratifiedKFold(shuffle=True)` |
   | entity | `GroupKFold` / `StratifiedGroupKFold`; `LeaveOneGroupOut` if there are fewer than ~20 groups |
   | time | `TimeSeriesSplit(gap=<feature look-back>)` or a single forward holdout; purged/embargoed folds for overlapping labels |
   | entity + time | time-ordered split, then remove test-period entities from training |
   | location | group folds over spatial blocks |

4. **Place every data-dependent step inside the folds.** Wrap preprocessing, feature selection, encoders and resampling in a `Pipeline` (or `imblearn.pipeline.Pipeline` for SMOTE).
5. **Separate model selection from evaluation.** Use nested CV, or an inner validation split taken from the training groups only, for:
   - early stopping, LR schedules and checkpoint choice;
   - hyperparameters;
   - thresholds.

   For leave-one-subject-out deep learning: the validation subject for each fold is a *training* subject, never the test subject.
6. **Write the code.** Give a complete, minimal snippet for the user's stack (scikit-learn, PyTorch loop, LightGBM/XGBoost with `eval_set`, Keras). It should:
   - print per-fold scores and their mean ± sd;
   - report how many independent units (subjects, patients, sites) there are.
7. **Sanity checks to recommend.**
   - Shuffled-label run: performance should drop to chance.
   - Trivial baseline: majority class or last value.
   - If a separate test or leaderboard exists, compare CV with it; a large gap means the split doesn't match deployment.
   - Adversarial validation (a classifier that tells train rows from test rows) to detect distribution shift.

## Output
- The scheme, and one paragraph on why it matches deployment.
- The code snippet.
- The expected effect on the current scores. They usually go down, and that is the honest number.
- The checks to run.

If the repository also has the `ml-skeptic` skill, suggest running it after the change to confirm no leakage remains.
