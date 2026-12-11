# 09 Permuted-label and patch-shuffle controls (step 10)

**Question:** does the in-distribution result depend on the training labels, and
does the model use global image structure (such as splice boundaries) or only
local statistics?

## 1. Patch shuffle (evaluation only)

The ten step 1 checkpoints (A0 and B, seeds 42 to 46) are evaluated on the CASIA
test split after the 384 x 384 input is cut into an n x n grid of patches that
are put back in random order. The order is fixed per image and is the same for
the flipped TTA copy.

| grid | patch size |
|---|---|
| 0 (no shuffle, check against step 03) | - |
| 4 x 4 | 96 px |
| 8 x 8 | 48 px |
| 16 x 16 | 24 px |

Shuffling keeps local statistics (texture, noise, compression blocks inside each
patch) and destroys global structure.

## 2. Permuted labels (training)

A0 and B are retrained with the step 03 recipe, but the **training** labels are
randomly permuted (class counts kept). The model of the **last epoch** is tested
on the real test labels: choosing an epoch by validation F1 would let the real
validation labels into the choice. Default: seed 42 for both models, one per GPU.

The test set is unbalanced (954 / 954 / 278), so chance level is about 40 to 44 %
accuracy and 0.33 macro-F1, not 33 % accuracy.

## Inputs

| input | content |
|---|---|
| `divg07/casia-20-image-tampering-detection-dataset` | CASIA v2 |
| `tristanzhang32/ai-generated-images-vs-real-images` | AI-generated class |
| `<you>/lcfe-step1-checkpoints` | the ten step 1 checkpoints |
| kernel `<you>/lcfe-step0-clean-benchmark` | `benchmark_splits.csv` |

Internet on (ImageNet weights for the permuted-label training).

## How to run

```bash
kaggle kernels push -p 09_shortcut_controls --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step10-controls -p results/step10 \
    --file-pattern '^[^/]*\.(jsonl|csv|txt|log)$'
```

Run time on Kaggle "T4 x2": about 3.5 h (patch shuffle about 50 min, permuted
training about 2.5 to 3 h for the two models in parallel).

## Outputs

| file | content |
|---|---|
| `results.jsonl` | one line per model, labels, seed and grid: accuracy, macro-F1, per-class recall, AUC, confusion matrix |
| `summary.csv`, `eval_report.txt` | means and standard deviations over seeds |
| `train_results.jsonl` | permuted-label training: share of labels unchanged, minutes, loss and validation F1 per epoch |
| `preds/<model>_<labels>_s<seed>_<cond>.csv` | per-image probabilities |

## Local test (CPU, tiny backbones, about 2 min)

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out N_LIMIT=6 EPOCHS=1 SHUFFLE_SEEDS=42 PERM_SEEDS=42 \
    BACKBONE=convnextv2_atto SRM_BACKBONE=convnextv2_atto PRETRAINED=0 NUM_WORKERS=0 \
    python 09_shortcut_controls/train_step10.py
```

The input folder then needs `A0_s42.pt` and `B_s42.pt` made with the same small
backbones.
