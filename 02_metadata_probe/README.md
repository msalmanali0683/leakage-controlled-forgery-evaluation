# 02 Metadata probe

**Question:** how well can the three classes be told apart **without looking
at any pixel**, only from the file format and image size?

If a classifier that sees only `.jpg / .png / .tif`, width and height scores
high, then an image model can reach a high score by learning those properties
instead of forgery traces.

## What the script does (`metadata_probe.py`)

- Features: one-hot file format; width, height, log area, aspect ratio.
- Feature sets: format only, size only, format + size.
- Classifiers: logistic regression, decision tree (depth 4), gradient boosting.
- Trained on the `train` split and scored on the `test` split of
  `benchmark_splits.csv`, exactly like the image models.
- Reports accuracy with Wilson 95% intervals, macro-F1, per-class recall and the
  share of each format per class.

## How to run (local, seconds)

```bash
# after downloading the step 01 output to 01_clean_benchmark/output/
python 02_metadata_probe/metadata_probe.py
# or with an explicit path
python 02_metadata_probe/metadata_probe.py path/to/benchmark_splits.csv
```

## Outputs (written next to the script)

| file | content |
|---|---|
| `metadata_probe.md` | results tables (Markdown) |
| `metadata_probe.csv` | one row per feature set and classifier |
