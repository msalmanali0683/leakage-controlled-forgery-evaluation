# 04 Forward transfer: CASIA to IMD2020 (step 2)

**Question:** do the step 1 models, trained only on the CASIA benchmark, still
detect manipulation on a different dataset?

No training happens here. The ten step 1 checkpoints are evaluated on a
balanced IMD2020 sample.

## Step-by-step

### 1. Put the step 1 checkpoints on Kaggle (local, once)

Download all step 1 kernel outputs (with checkpoints) under `step1_results/`
in the repository root (see folder 03), then:

```bash
# from the repository root
python 04_forward_transfer_imd2020/make_ckpt_dataset.py            # check: lists found / missing files
python 04_forward_transfer_imd2020/make_ckpt_dataset.py --upload   # create or update the dataset
```

The script copies `A0_s42.pt` ... `B_s46.pt` (smoke checkpoints skipped) into
`04_forward_transfer_imd2020/ckpt_upload/` and uploads them as a **private**
dataset `<you>/lcfe-step1-checkpoints` with your normal Kaggle credentials
(set `SLUG` at the top of the script). The upload is about 2 GB.

### 2. Run the evaluation

```bash
kaggle kernels push -p 04_forward_transfer_imd2020 --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step2-imd2020-forward -p results/step2
```

It also runs on CPU (set `enable_gpu` to `false`); that is slower but uses no
GPU quota.

## What the script does (`eval_step2.py`)

1. **Builds the IMD2020 sample:** all authentic images from
   `IMD2020/Authentic/`; manipulated images from `IMD2020/img/` grouped by their
   5-digit image ID, one image drawn for each of 414 randomly chosen IDs
   (seed 42).
2. **Removes overlap with the benchmark:** exact MD5 matches and pHash
   near-duplicates (Hamming distance 10 or less) against every benchmark image
   are dropped and listed.
3. **Evaluates every checkpoint** in one pass that gives plain and hflip-TTA
   probabilities.
4. **Maps three classes to two** (Mapping 1 and 2, `docs/OUTPUT_FORMATS.md`)
   and computes accuracy, macro-F1, AUC, ECE and the confusion matrix, and how
   often each of the three classes is predicted for authentic and manipulated
   images.

## Inputs

| source | type |
|---|---|
| `saikotahmed/imd2020` | dataset |
| `<you>/lcfe-step1-checkpoints` | your private dataset (step 1 above) |
| `<you>/lcfe-step0-clean-benchmark` | kernel output (`benchmark_splits.csv`) |

## Outputs

| file | content |
|---|---|
| `imd2020_sample.csv` | the evaluated images (`rel_path, label, md5, phash_hex, width, height, ext`); **steps 06, 07 and 08 read this file** |
| `overlap_phash.csv` | dropped IMD2020 images and the benchmark image each was close to |
| `preds/{A0,B}_s{seed}_{plain,tta}.csv` | per-image probabilities |
| `results.jsonl` | metrics per checkpoint (see `docs/OUTPUT_FORMATS.md`) |
| `eval_report.txt` | the log |

## Local test

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out N_PER_CLASS=20 NUM_WORKERS=0 \
    python 04_forward_transfer_imd2020/eval_step2.py
```
