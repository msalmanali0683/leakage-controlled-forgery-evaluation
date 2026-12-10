# Tools

## `ci_from_confusion.py`

Confidence intervals and significance tests computed from confusion matrices
and counts, for results where per-image predictions do not exist (the runs of
the first version of the paper).

- Accuracy and per-class recall: Wilson 95% interval and a percentile
  bootstrap (10,000 resamples).
- Macro-F1: bootstrap over images (needs the full confusion matrix).
- Differences between runs: unpaired two-proportion test with a Newcombe
  interval. McNemar's test needs paired per-image predictions, so it is not
  used here; the unpaired test is conservative on a shared test set.

The confusion matrices are written at the top of the script (`CM_MAIN`,
`CM_RES`, `CM_DEFACTO`, `ACC_ONLY`); replace them with your own.

```bash
python tools/ci_from_confusion.py
```

Writes `ci_results.csv`, `diff_tests.csv` and `ci_results.md` next to the script.

For runs of this repository, use `03_in_distribution_training/analyze_step1.py`
instead: it works from per-image predictions and gives paired tests.
