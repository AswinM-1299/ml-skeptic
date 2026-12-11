# Report template

```markdown
## ML Skeptic audit: <project / file>

**Verdict:** <Trustworthy | Inflated | Not supported by the code> — <one sentence: what the headline number really measures>.

**Evaluation protocol as implemented:** <unit of prediction; how splits are formed; what touches the test set; what the reported metric is computed on>.

### Findings (most impact first)
| # | Severity | Location | Problem | Effect on reported metric |
|---|---|---|---|---|
| 1 | error | `train.py:42` | … | inflated, likely large |

For each finding:
**1. <title>** (`file:line`, rule MSxxx if the scanner found it)
- What happens: …
- Why it inflates the metric: …
- Fix:
  ```python
  # minimal corrected code
  ```

### What I checked and found sound
- …

### Re-run (if done)
| Metric | Reported | Honest |
|---|---|---|

### Next steps
1. …
```
