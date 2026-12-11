# Honest metrics and claims

## Is the number computed correctly?
- Out-of-fold predictions only. Pool them for one overall metric *and* report per-fold mean ± sd.
- Thresholded metrics (accuracy, F1, sensitivity) depend on the cut-off. State it. If deployment uses 0.8, report sensitivity/specificity at 0.8.
- Imbalanced classes: report balanced accuracy / macro-F1 / PR-AUC next to accuracy; give the majority-class baseline.
- Always give a trivial baseline (majority class, last value, mean predictor). A 92 % accuracy against a 90 % baseline is a 2-point model.

## Is the comparison fair?
- Same folds, same preprocessing budget, same tuning effort for the baseline and the proposed model.
- Ablations retrain from scratch (don't just zero out a branch of a trained model).
- Significance on the right unit: paired test over folds/subjects (Wilcoxon signed-rank, paired t-test), not over windows. With few units, report effect size and confidence interval; p-values over 12 subjects are fragile.
- Multiple comparisons: if 20 variants were tried, the best one's p-value or score is optimistic.

## Do the words match the evidence?
- "Generalises to new subjects" needs a subject-wise split. "Real-time" needs measured latency on target hardware. "State of the art" needs the same protocol as the compared papers.
- Figure titles must match how they were computed (e.g. a ROC from a model trained on all data is in-sample, not "LOSO").
- Synthetic / illustrative figures must be labelled as such.
