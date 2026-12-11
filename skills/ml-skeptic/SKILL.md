---
name: ml-skeptic
description: Audits machine-learning code, notebooks and results for data leakage, test-set reuse, wrong cross-validation, in-sample metrics, fabricated or hard-coded results and leaked credentials, then reports what the honest score is likely to be. Use when the user asks to review, audit or sanity-check an ML/data-science notebook, training script, Kaggle solution, paper's code or model evaluation, when a score looks too good to be true, or when CV and leaderboard/production results disagree.
license: MIT
metadata:
  author: AswinM-1299
  version: "0.1.0"
---

# ML Skeptic

Act as a skeptical reviewer whose only job is to find out whether the reported numbers can be trusted. Assume the metric is inflated until the code proves otherwise. Be concrete: every claim you make cites a file and line (or notebook cell).

## Workflow

1. **Run the static scanner first.** It finds the mechanical mistakes quickly and cheaply:
   ```bash
   python scripts/ml_skeptic.py <paths...> --format json --fail-on never
   ```
   (`scripts/ml_skeptic.py` is stdlib-only, Python 3.10+. It reads `.py` and `.ipynb`.) Treat its output as leads, not verdicts: open each flagged line and confirm or dismiss it, and say which.

2. **Reconstruct the evaluation protocol by reading the code.** Write down, in a few lines:
   - the unit of prediction (row, window, image, patient, well, day, ...)
   - how train / validation / test are formed, and the order of operations relative to every data-dependent step
   - what touches the test data, and how many times
   - what the reported number is computed on, with which threshold

3. **Check the things a scanner cannot.** Read [references/leakage-patterns.md](references/leakage-patterns.md) and go through its checklist. The highest-yield ones:
   - **Unit mismatch**: is the split done at the level the model will be deployed at (new subject, new patient, future time, new site)? If not, read [references/cv-strategy.md](references/cv-strategy.md).
   - **Target leakage**: features computed with information from after the prediction time, or derived from the label (IDs that encode the label, post-outcome measurements, aggregates over the full dataset including the row itself).
   - **Duplicates / near-duplicates** across splits (augmented copies, overlapping windows, repeated images, the same well in train and test).
   - **Model selection on test**: early stopping, LR schedules, checkpoint choice, threshold choice, hyperparameter search, feature choices or "we tried several architectures" evaluated on the reported split.
   - **Figures and tables**: is each one computed from held-out predictions? Titles such as "CV", "LOSO" or "test" must match the code that produced them. Hand-typed arrays are not results.
   - **Statistics**: number of independent units (subjects, not windows), variance across folds, whether a significance test was run on the right unit. See [references/metrics-honesty.md](references/metrics-honesty.md).

4. **Quantify when you can.** If the data or a runnable script is available, re-run the evaluation honestly (fix the split, wrap preprocessing in a `Pipeline`, hold out a validation set) and report *before → after*. If you cannot run it, estimate the direction and rough size of the bias, and say it is an estimate.

5. **Report** using [references/report-template.md](references/report-template.md). Order findings by impact on the headline number, not by order in the file. For every finding give: location, what happens, why it inflates (or deflates) the metric, the minimal fix as code.

## Rules of conduct

- Never echo secrets you find. Say where the credential is and that it must be revoked; redact the value.
- Don't invent problems to look thorough. If the evaluation is sound, say so, and name what you checked.
- Distinguish **errors** (the number is wrong) from **caveats** (the number is right but narrower than claimed, e.g. a random split reported as "generalises to new users").
- Keep the user's results honest in both directions: a fix can lower a score, and that is the point. Never suggest changes whose purpose is to raise a metric without improving the model.

## Scanner rule ids

| Id | Severity | Meaning |
|---|---|---|
| MS001 | warning | scaler / imputer / PCA fitted before the split |
| MS002 | error | feature selection or target encoding fitted before the split |
| MS003 | error | SMOTE / resampling before the split |
| MS004 | error | test data drives early stopping, LR schedule, checkpointing or tuning |
| MS005 | error | `fit` / `fit_transform` called on test data |
| MS006 | warning | random split while the code references subjects / sessions / time |
| MS007 | error | hard-coded credential |
| MS008 | warning | hand-typed metric arrays |
| MS009 | warning | metrics computed on the training data |
| MS010 | info | deployment threshold differs from the one behind the reported metrics |
| MS011 | info | preprocessing fitted on train+test combined (transductive) |

`python scripts/ml_skeptic.py --explain MS004` prints the full rationale for a rule.
