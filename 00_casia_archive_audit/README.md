# 00 CASIA archive audit

**Question:** many CASIA v2 forgery papers train on a derived Kaggle archive,
not the official release. Does that archive contain extra copies of images, so
that near-identical images end up in both the training and test sets?

## What the script does

`casia_audit.py` compares the derived archive (kernel output
`harishsinghbhadauria/casia`) with the official CASIA v2.0 release
(`divg07/casia-20-image-tampering-detection-dataset`):

1. **File counts** per folder (`Au`, `Tp`) in both archives.
2. **Variant structure:** finds files named `<stem>.0.jpg` and `<stem>.1.jpg`,
   which are two colour-shifted copies (albumentations `RGBShift`, p = 0.2) of
   every original image, and counts how many copies each original has.
3. **Similarity of copies to their original** for 300 random splices: pixel
   difference and pHash Hamming distance. Near-zero values mean a random
   train / test split of the derived archive puts copies of the same image on
   both sides: train-test leakage.

## Inputs

| source | type |
|---|---|
| `divg07/casia-20-image-tampering-detection-dataset` | dataset |
| `harishsinghbhadauria/casia` | kernel output |

## How to run

```bash
kaggle kernels push -p 00_casia_archive_audit      # CPU only, no internet
kaggle kernels status YOUR_KAGGLE_USERNAME/lcfe-casia-archive-audit
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-casia-archive-audit -p results/00
```

## Outputs

| file | content |
|---|---|
| `casia_audit_report.txt` | the full report (counts, copies per original, similarity statistics) |
| `counts.csv` | number of files per archive and folder |
| `copy_similarity.csv` | per sampled splice: copy index, pixel difference, pHash distance |

## Why it matters

This audit is the reason step 01 builds the benchmark from the **official**
release, uses originals only, and splits by groups instead of by files.
