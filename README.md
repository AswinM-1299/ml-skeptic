<div align="center">

# ml-skeptic

### Your 99% accuracy is probably a bug.

**Catch data leakage, test-set reuse and inflated metrics in ML code and notebooks before your reviewers, your leaderboard or production do.**

It's a static analyzer you can run in CI, plus [Agent Skills](https://agentskills.io) that turn Claude Code, Codex, Gemini CLI, Cursor and other skills-compatible agents into a skeptical ML reviewer.

[![ci](https://github.com/AswinM-1299/ml-skeptic/actions/workflows/ci.yml/badge.svg)](https://github.com/AswinM-1299/ml-skeptic/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![deps](https://img.shields.io/badge/dependencies-0-brightgreen)
![license](https://img.shields.io/badge/license-MIT-green)

<img src="docs/noise.svg" alt="Accuracy on pure random noise: leaky vs honest evaluation" width="820">

</div>

Every dataset in that chart is **random noise**. Four everyday mistakes turn it into a "model" with 62–100 % accuracy. They show up all the time in tutorials, Kaggle notebooks and published papers. One review found data leakage in **294 papers across 17 scientific fields** ([Kapoor & Narayanan, *Patterns* 2023](https://doi.org/10.1016/j.patter.2023.100804)). You can reproduce the chart in 3 seconds:

```bash
pip install scikit-learn && python examples/noise_demo.py
```

## Quick start

```bash
pip install git+https://github.com/AswinM-1299/ml-skeptic
ml-skeptic my_notebook.ipynb src/
```

<img src="docs/demo.svg" alt="ml-skeptic output on a leaky training script" width="820">

It has zero dependencies and is a single file. It reads `.py` and `.ipynb` (magics, `!pip` and top-level `await` included), and it never runs your code.

## What it catches

| Rule | Severity | The mistake | Why the score is wrong |
|---|---|---|---|
| **MS001** | warning | Scaler / imputer / PCA fitted before the split | Test-set statistics leak into training |
| **MS002** | error | Feature selection or target encoding before the split / CV | Uses test **labels**; 85 % on pure noise |
| **MS003** | error | SMOTE / oversampling before the split | Synthetic copies of test rows land in training |
| **MS004** | error | Test set drives early stopping, LR schedule, checkpoint or tuning | The test set has become a validation set |
| **MS005** | error | `fit` / `fit_transform` on test data | Learns from the test set directly |
| **MS006** | warning | Random split while the code references subjects / patients / sessions / time | Near-duplicates on both sides; 100 % on noise |
| **MS007** | error | Hard-coded API key or token | Not a metric bug, but it's in every notebook you share |
| **MS008** | warning | Hand-typed metric arrays | "Demo" numbers end up in figures and papers |
| **MS009** | warning | Metrics computed on the training data | Measures memorisation |
| **MS010** | info | Deployment threshold ≠ threshold behind the reported metrics | The reported sensitivity isn't what ships |
| **MS011** | info | Preprocessing fitted on train+test combined | Transductive: fine on Kaggle, unavailable in production |

`ml-skeptic --explain MS004` explains any rule. `--format json` gives machine-readable output, and `--format github` gives inline PR annotations.

**How it works:** the scanner parses your code into an AST and tracks which variables hold test data, including the outputs of `train_test_split`. It also follows values derived from test metrics within each function. So it catches this pattern from a real leave-one-subject-out EEG study:

```python
val_metrics = evaluate_model(model, test_loader)   # the held-out subject
val_loss = 1 - val_metrics["accuracy"]
scheduler.step(val_loss)                           # MS004: LR schedule tuned on the test subject
if stopper.step(val_loss, model):                  # MS004: early stopping on the test subject
```

Static analysis can't prove a pipeline is leak-free. Target leakage, duplicates and look-ahead features need someone to read the code. That's what the skills are for.

## Agent Skills: a skeptical reviewer inside your coding agent

| Skill | What your agent does with it |
|---|---|
| [`ml-skeptic`](skills/ml-skeptic/SKILL.md) | Runs the scanner, rebuilds the actual evaluation protocol from the code, works through a 22-point leakage checklist (target leakage, duplicates, look-ahead, figures titled "CV" that aren't), and writes a prioritised audit with fixes. It re-runs honestly when data is available. |
| [`cv-design`](skills/cv-design/SKILL.md) | Picks the split that matches deployment (new rows, new subjects, the future, new sites). It writes nested CV / group CV / early-stopping code for your stack. |
| [`claims-check`](skills/claims-check/SKILL.md) | Grades every claim in a README, paper or slide (supported, overstated, unsupported, contradicted) against the code and statistics, and suggests honest wording. |

**Install for Claude Code:**

```bash
git clone https://github.com/AswinM-1299/ml-skeptic
cp -r ml-skeptic/skills/* ~/.claude/skills/        # or .claude/skills/ inside one project
```

Then ask, for example:
- *"audit train.ipynb for leakage"*
- *"is this CV right for my patient data?"*
- *"check the claims in my paper draft against the code"*

**Other agents:** the skills follow the open [Agent Skills spec](https://agentskills.io/specification), so any compatible agent can load the folders in `skills/`. See your agent's docs for where skills live. The scanner is bundled inside the skill (`skills/ml-skeptic/scripts/ml_skeptic.py`), so it needs no install.

## Use it in CI

```yaml
# .github/workflows/ml-skeptic.yml
on: [pull_request]
jobs:
  ml-skeptic:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: AswinM-1299/ml-skeptic@main
        with:
          paths: notebooks/ src/
          fail-on: error          # or warning
```

Findings appear as annotations on the pull request. Or use pre-commit / any CI: `ml-skeptic . --fail-on warning`. The exit code is 1 when findings reach the threshold.

## It found real bugs on day one

Before release, ml-skeptic was pointed at the author's own projects. These were real notebooks with real reported results, and the problems had gone unnoticed:

- **An EEG drowsiness study** (leave-one-subject-out, 82 % reported):
  - early stopping and the LR scheduler ran on the held-out test subject (MS004 ×2);
  - the "demo" figures were drawn from hand-typed accuracy arrays (MS008 ×2).
- **A FastAPI model service:**
  - a live ngrok auth token was hard-coded in the notebook (MS007);
  - the API flagged at a 0.80 threshold, while the reported accuracy assumed 0.5 (MS010).
- **A Kaggle competition pipeline:** clean. It also stayed quiet on all of scikit-learn's library code: 1 finding across 671 files, outside its test suite.

## FAQ

**Will it flag my correct code?** It's tuned for few false positives:
- it knows `X_val` from `X_test`;
- it treats `Pipeline` + `cross_val_score` as correct;
- it ignores predictions made in a different function from the fit.

If it's wrong, [open a false-positive issue](../../issues/new?template=false-positive.md). Every rule has a test for its correct counterpart.

**Does it send my code anywhere?** No. It's a local AST scan using the standard library only.

**Kaggle: isn't fitting on train+test allowed?** Often, yes. That's why it's MS011 at *info* level, not an error.

## Contributing

The most valuable contribution is **a new leakage pattern**: minimal wrong code, correct code, and where you met it. [Open an issue](../../issues/new?template=new-leakage-pattern.md). Rules live in one file (`src/ml_skeptic/scanner.py`). Tests are in `tests/test_rules.py`, one bad and one good example per rule.

```bash
pip install -e ".[dev]" && pytest
cp src/ml_skeptic/scanner.py skills/ml-skeptic/scripts/ml_skeptic.py   # keep the bundled copy in sync (a test checks it)
```

## License

MIT. If ml-skeptic saved a paper, a thesis or a leaderboard spot, a ⭐ helps others find it.
