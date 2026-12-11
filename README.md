# Leakage-controlled evaluation of image forgery detectors

Code, split list and per-image predictions for the paper *Evaluating Image Forgery
Detectors Reliably Using a Leakage Controlled Evaluation Framework* (under review; the citation will be added on acceptance).

The repository is a complete, step-by-step pipeline that asks one question:
**when a forgery detector scores about 98% on CASIA v2, what has it actually
learned?** It builds a clean benchmark without duplicate leakage, trains
detectors on it, and then checks the result from every side: transfer to another
dataset in both directions, removal of file-format and image-size cues, two
published detectors trained under the same protocol, a training-time remedy, and
permuted-label and patch-shuffle controls.

Every step lives in its own numbered folder with its own `README.md`
(purpose, inputs, how to run, outputs, run time). Run the folders in order.

---

## Contents

| Folder | Step | What it does | Hardware | Measured run time |
|---|---|---|---|---|
| [`00_casia_archive_audit`](00_casia_archive_audit) | audit | Compares a widely used derived CASIA archive with the official release and finds the augmented copies that cause leakage | Kaggle CPU | minutes |
| [`01_clean_benchmark`](01_clean_benchmark) | step 0 | Builds the clean, originals-only, grouped 70/15/15 benchmark (authentic, AI-generated, spliced) | Kaggle CPU | CPU only |
| [`02_metadata_probe`](02_metadata_probe) | probe | Trains classifiers on file metadata only (format, width, height) to measure how much the classes leak without looking at pixels | local CPU | seconds |
| [`03_in_distribution_training`](03_in_distribution_training) | step 1 | Trains model A0 (ConvNeXt-V2-base) and model B (A0 + SRM noise branch), 5 seeds each, and analyses them | Kaggle T4 GPU | A0 about 144 min, B about 197 min per seed |
| [`04_forward_transfer_imd2020`](04_forward_transfer_imd2020) | step 2 | Tests the step 1 models on IMD2020 (CASIA to IMD2020) | Kaggle T4 GPU | about 15 min |
| [`05_reverse_transfer_imd2020`](05_reverse_transfer_imd2020) | step 3 | Trains on IMD2020 and tests on CASIA (IMD2020 to CASIA) | Kaggle T4 GPU | about 3 h |
| [`06_shortcut_tests`](06_shortcut_tests) | steps 4-5 | Re-tests the step 1 models after JPEG re-compression and resizing, which remove the format and size differences between classes | Kaggle T4 GPU | about 2.3 h |
| [`07_published_baselines`](07_published_baselines) | step 7 | Re-implements ELA-CNN and the Bayar-Stamm constrained CNN, trains them under the same protocol and runs the same tests | Kaggle T4 GPU | about 1.4 h |
| [`08_cue_augmentation`](08_cue_augmentation) | step 9 | Retrains A0 with random resizing and JPEG re-saving, and tests it on held-out codecs and on IMD2020 | Kaggle T4 x2 GPU | about 6 h (estimate) |
| [`09_shortcut_controls`](09_shortcut_controls) | step 10 | Permuted-label training and patch-shuffle evaluation (4x4, 8x8, 16x16 grids) of A0 and B | Kaggle T4 x2 GPU | about 3.5 h |
| [`10_defacto_audit`](10_defacto_audit) | step 8 | Rebuilds the DEFACTO-vs-COCO pairing with lineage control and tests whether the classifier uses the file-format cue (metadata probes, matched re-encoding) | Kaggle T4 x2 GPU | about 2 h |
| [`splits`](splits) | - | The exact split list used in the paper, with MD5 and SHA-256 | - | - |
| [`predictions`](predictions) | - | Per-image test probabilities of every run in the paper | - | - |
| [`tools`](tools) | - | Confidence intervals and tests computed from confusion matrices | local CPU | seconds |
| [`docs`](docs) | - | Dataset sources, Kaggle guide, output file formats | - | - |

The internal step numbers (step 0, step 1, ..., step 10) are kept in file names
and log lines so they match the paper. Step 6 was planned but not run; step 8 is in folder 10.

## Pipeline

```mermaid
flowchart TD
    A[00 CASIA archive audit] -.motivates.-> B[01 clean benchmark<br/>benchmark_splits.csv]
    B --> P[02 metadata probe]
    B --> C[03 train A0 and B<br/>10 checkpoints]
    C --> D[upload checkpoints<br/>as a Kaggle dataset]
    D --> E[04 forward transfer<br/>imd2020_sample.csv]
    B --> F[05 reverse transfer]
    D --> G[06 shortcut tests]
    E --> G
    B --> H[07 published baselines]
    E --> H
    D --> I[08 cue augmentation]
    E --> I
    D --> J[09 permuted labels<br/>and patch shuffle]
    K[10 DEFACTO vs COCO audit]
```

## Quick start

1. **Read the guides once.** [`docs/DATASETS.md`](docs/DATASETS.md) lists the
   three public Kaggle datasets. [`docs/KAGGLE_GUIDE.md`](docs/KAGGLE_GUIDE.md)
   explains how each folder is pushed as a Kaggle kernel and how outputs are
   downloaded.
2. **Install the local tools** (only needed for the CLI, the analysis scripts
   and local tests; training runs on Kaggle):
   ```bash
   pip install -r requirements.txt
   ```
3. **Replace the placeholder.** Every `kernel-metadata.json` uses
   `YOUR_KAGGLE_USERNAME`. Replace it with your Kaggle user name in all folders:
   ```bash
   # Linux / macOS / Git Bash
   grep -rl YOUR_KAGGLE_USERNAME . | xargs sed -i 's/YOUR_KAGGLE_USERNAME/<your-name>/g'
   ```
   ```powershell
   # Windows PowerShell
   Get-ChildItem -Recurse -Include *.json,*.py | ForEach-Object {
     (Get-Content $_) -replace 'YOUR_KAGGLE_USERNAME','<your-name>' | Set-Content $_ }
   ```
4. **Run the folders in order**, following each folder's README. The short version:
   ```bash
   kaggle kernels push -p 01_clean_benchmark                                  # CPU
   kaggle kernels push -p 03_in_distribution_training --accelerator NvidiaTeslaT4
   # download the step 1 outputs, then upload the checkpoints (folder 04 README)
   python 04_forward_transfer_imd2020/make_ckpt_dataset.py --upload
   kaggle kernels push -p 04_forward_transfer_imd2020 --accelerator NvidiaTeslaT4
   kaggle kernels push -p 05_reverse_transfer_imd2020 --accelerator NvidiaTeslaT4
   kaggle kernels push -p 06_shortcut_tests            --accelerator NvidiaTeslaT4
   kaggle kernels push -p 07_published_baselines       --accelerator NvidiaTeslaT4
   kaggle kernels push -p 08_cue_augmentation          --accelerator NvidiaTeslaT4
   kaggle kernels push -p 09_shortcut_controls         --accelerator NvidiaTeslaT4
   kaggle kernels push -p 10_defacto_audit             --accelerator NvidiaTeslaT4
   ```

## Design rules used in every step

- **One fixed split.** Every model is trained, validated and tested on the same
  `benchmark_splits.csv` from step 0. Groups of related images (an original, its
  splices, near-duplicates) never cross the train / validation / test boundary.
- **Seeds 42 to 46.** Every trained model is run with five seeds and reported as
  mean and standard deviation; comparisons are paired by seed.
- **Model selection on validation only.** The best epoch is chosen by validation
  macro-F1. The test split is used once, at the end.
- **Same test-time setting.** Predictions are softmax probabilities averaged over
  the image and its horizontal mirror (hflip TTA). Both plain and TTA
  predictions are saved where training happens.
- **Per-image predictions are saved.** Every step writes one CSV of probabilities
  per model and condition, so all tables can be recomputed without a GPU.
- **Smoke test first.** Every GPU script trains for one short epoch on a few
  images before the real runs, so a crash shows up in minutes, not hours.
- **Local test switches.** Every script reads `INPUT_ROOT` and `OUT_DIR` (and
  usually `N_LIMIT`, `EPOCHS`, `NUM_WORKERS`), so it can be run on a small
  folder of images on a laptop before it is pushed.

## Classes and label codes

| label | class | source |
|---|---|---|
| 0 | authentic | CASIA v2.0 `Au` (images used by no splice) |
| 1 | AI-generated | `tristanzhang32/ai-generated-images-vs-real-images`, `train/fake` |
| 2 | spliced | CASIA v2.0 `Tp`, files starting with `Tp_D` |

For two-class test sets such as IMD2020, the three-class output is mapped to one
score (see [`docs/OUTPUT_FORMATS.md`](docs/OUTPUT_FORMATS.md)):

- **Mapping 1 (authentic vs spliced):** `p_spl / (p_auth + p_spl)`
- **Mapping 2 (authentic vs not authentic):** `p_ai + p_spl`

## Repository layout

```
.
├── README.md                     this file
├── requirements.txt              local Python packages
├── LICENSE                       MIT (code only; datasets keep their own licences)
├── docs/
│   ├── DATASETS.md               the three datasets, versions, licences
│   ├── KAGGLE_GUIDE.md           push, monitor, download, quotas, troubleshooting
│   └── OUTPUT_FORMATS.md         every CSV / JSONL column explained
├── 00_casia_archive_audit/       casia_audit.py
├── 01_clean_benchmark/           build_benchmark.py
├── 02_metadata_probe/            metadata_probe.py
├── 03_in_distribution_training/  train_step1.py, analyze_step1.py
├── 04_forward_transfer_imd2020/  eval_step2.py, make_ckpt_dataset.py
├── 05_reverse_transfer_imd2020/  train_step3.py
├── 06_shortcut_tests/            eval_step45.py
├── 07_published_baselines/       train_step7.py
├── 08_cue_augmentation/          train_step9.py
├── 09_shortcut_controls/         train_step10.py
├── 10_defacto_audit/             train_step8.py
├── splits/                       benchmark_splits.csv, defacto_coco_splits.csv, checksums
├── predictions/                  per-image probabilities, one folder per step
└── tools/                        ci_from_confusion.py, imd2020_error_examples.py
```

Each step folder also holds a `kernel-metadata.json` (the Kaggle kernel
definition: datasets, upstream kernels, GPU, internet).

## What is not in the repository

- **No images.** All data comes from public Kaggle datasets; see
  [`docs/DATASETS.md`](docs/DATASETS.md).
- **No trained weights in git.** Each checkpoint is about 200 MB. The ten step 1
  checkpoints (A0 and B, seeds 42 to 46) used for every test in the paper are
  attached to the release
  [`v1.0-checkpoints`](https://github.com/msalmanali0683/leakage-controlled-forgery-evaluation/releases/tag/v1.0-checkpoints),
  with SHA-256 checksums and loading instructions. Other steps write their weights
  to the kernel output (`ckpt/`).

## Split list and predictions

- [`splits/benchmark_splits.csv`](splits) is the exact split of the paper
  (MD5 `35f847c34f4da3d417c1f10fd866c9b4`). Your step 01 run should reproduce it.
- [`predictions/`](predictions) holds the per-image test probabilities of every
  run, so every table can be recomputed without a GPU.

## Licence

The code is released under the MIT licence (see [`LICENSE`](LICENSE)). CASIA
v2.0, IMD2020 and the AI-generated image set are third-party datasets with their
own terms of use. This repository does not redistribute them.
