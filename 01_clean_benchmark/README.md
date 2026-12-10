# 01 Clean benchmark (step 0)

Builds `benchmark_splits.csv`, the single train / validation / test split used
by every later step.

## What the script does (`build_benchmark.py`)

1. **Collect originals only.** Authentic images from CASIA v2.0 `Au`, spliced
   images from `Tp` whose name starts with `Tp_D`, AI-generated images from
   `train/fake` of the AI dataset. No augmented copies.
2. **Lineage control.** Every `Tp_D` file name contains host and donor IDs
   (for example `ani00057`). Authentic images whose ID is used by any splice are
   removed, so a test splice never has its source photo in training.
3. **Grouping.** Splices that share a host image form one group. A union-find
   over host and donor IDs is also computed and reported; it collapses into one
   giant component, so it is not usable as the split unit, and donor IDs that
   cross splits are reported as a residual.
4. **Near-duplicates.** A 64-bit DCT pHash is computed for every image; pairs
   within Hamming distance 10 inside a class are merged into one group.
5. **Exact duplicates.** MD5 over all classes.
6. **Class sizes (option A).** All clean authentic images, the same number of
   AI images (random, seed 42), all `Tp_D` splices.
7. **Grouped split.** Groups (not files) are assigned 70 / 15 / 15 to train /
   val / test within each class, seed 42.

## Inputs

| source | type |
|---|---|
| `divg07/casia-20-image-tampering-detection-dataset` | dataset |
| `tristanzhang32/ai-generated-images-vs-real-images` | dataset |

## How to run

```bash
kaggle kernels push -p 01_clean_benchmark          # CPU only, no internet
kaggle kernels status YOUR_KAGGLE_USERNAME/lcfe-step0-clean-benchmark
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step0-clean-benchmark -p 01_clean_benchmark/output
```

The last command puts `benchmark_splits.csv` where `02_metadata_probe`
expects it.

## Outputs

| file | content |
|---|---|
| `benchmark_splits.csv` | one row per image; columns in `docs/OUTPUT_FORMATS.md` |
| `build_report.txt` | counts after each filter, group statistics, duplicate and residual checks |

Expected class counts:

| split | authentic | AI | spliced |
|---|---|---|---|
| train | 4,450 | 4,450 | 1,293 |
| val | 954 | 954 | 278 |
| test | 954 | 954 | 278 |

## Settings you may change

| variable | default | meaning |
|---|---|---|
| `SEED` | 42 | AI sampling and split |
| `PHASH_T` | 10 | pHash Hamming distance treated as a near-duplicate |

Changing them gives a different benchmark; keep them to reproduce the paper.
