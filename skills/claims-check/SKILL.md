---
name: claims-check
description: Checks whether the claims in an ML README, paper, report, thesis chapter, slide or model card are supported by the code, figures and statistics behind them, and rewrites overstated claims. Use when the user asks to review results before publishing, submitting or presenting, to check a paper's experiments, or to verify claims such as state of the art, generalises to new users, real-time or statistically significant.
license: MIT
metadata:
  author: AswinM-1299
  version: "0.1.0"
---

# Claims Check

Match every claim to the evidence that would support it, check that evidence exists in the code or results, and propose honest wording where it doesn't.

## Steps

1. **Extract the claims.** List every quantitative or generalisation claim: headline metrics, comparisons ("outperforms"), scope ("generalises to unseen subjects", "real-time", "robust"), and significance statements. Quote each one with its location.

2. **Find the evidence for each.** Locate the code or cell that produced the number or figure, and check that:
   - **The protocol matches the scope.**
     - "Unseen subjects" needs a subject-wise split.
     - "Future data" needs a temporal split.
     - "Real-time" needs measured latency on the target hardware.
   - **The figure was produced the way its title says.**
     - Plots labelled CV, LOSO or test must come from out-of-fold or held-out predictions, not from a final model trained on all data.
     - Hand-typed arrays and synthetic demo data must be labelled as such.
   - **The numbers in the text match the outputs.** Check for rounding, a different run, or a different seed.
   - **Comparisons are fair.** Same splits and the same tuning budget; baselines retrained, not copied from papers that used other protocols; ablations retrained from scratch.
   - **Statistics use the right unit.** Tests should be over subjects or folds, not windows or rows. Check the number of comparisons tried, and whether effect sizes or confidence intervals are given. With fewer than about 15 independent units, flag fragile p-values.
   - **The evaluation is leak-free.** If code is available, run the `ml-skeptic` skill or `scripts/ml_skeptic.py` from it, and fold its findings in.

3. **Grade each claim.**
   - **Supported**: the evidence matches the claim.
   - **Overstated**: the evidence is real but narrower than the claim.
   - **Unsupported**: no evidence found.
   - **Contradicted**: the evidence disagrees with the claim.

4. **Rewrite.** For every claim that isn't Supported, propose replacement wording that is true. Where possible, also give the extra experiment that would make the original claim true.

## Output format

| # | Claim (quoted) | Where | Evidence | Grade | Honest wording |
|---|---|---|---|---|---|

After the table:
- the three changes that matter most before publishing;
- a short list of what is solid, so the user knows what they can say with confidence.

Be direct but fair. The goal is a paper or README whose every sentence survives a hostile reviewer, not one with the results removed.
