# 08 Cue-randomising augmentation (step 9)

**Question:** if the format and size cues are randomised during training, does
the model stop relying on them, and does it then transfer better to IMD2020?

## What changes compared with step 03

A0 is retrained with exactly the step 1 recipe and one addition. Every
**training** image has its cues randomised before the usual 384 x 384 resize:

| augmentation | probability | setting |
|---|---|---|
| random rescale | 0.5 | short side log-uniform in [256, 1024], aspect kept, filter bilinear / bicubic / Lanczos at random |
| JPEG re-save | 0.5 (after the rescale) | quality uniform in [50, 100] |

Validation images are unchanged, so model selection works as in step 03.

## Evaluation

| models | conditions | test sets |
|---|---|---|
| `A0aug` (new, 4 seeds) | the six step 06 conditions + `webp80` + `casia_size_webp80` | CASIA test split, IMD2020 sample |
| `A0` (step 1 checkpoints, same seeds) | `original`, `webp80`, `casia_size_webp80` | same |

The JPEG and resize conditions overlap with the augmentation, so gains there
are expected. The fair tests are:

- **WebP**, a codec never seen in training;
- **IMD2020**, a different dataset;
- in-distribution accuracy on `original` (does it fall once the shortcut is removed?).

A0 on the six step 06 conditions is already in the step 06 output (same
checkpoints, deterministic), so it is not repeated.

## Two GPUs

Kaggle's "T4 x2" machine has two GPUs. The script starts one worker process per
GPU (`CUDA_VISIBLE_DEVICES`), so two seeds train at the same time, and it splits
the evaluation the same way. With one GPU it runs everything one after another.

## Inputs

Same as step 06 (including the checkpoint dataset). Internet on (ImageNet weights).

## How to run

```bash
kaggle kernels push -p 08_cue_augmentation --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step9-augment -p results/step9 \
    --file-pattern '^[^/]*\.(jsonl|csv|txt|log)$'
```

Estimated run time: training about 2.5 to 3 h per pair of seeds (4 seeds, 2
rounds), evaluation about 50 min, about 6 h in total. Set `SEEDS` to run more
or fewer seeds (each extra pair adds about 2.5 to 3 h).

## Outputs

| file | content |
|---|---|
| `train_results.jsonl` | per seed: best validation macro-F1, minutes, history |
| `results.jsonl`, `summary.csv`, `preds/`, `eval_report.txt` | as in step 06, models `A0aug` and `A0` |
| `ckpt/A0aug_s{seed}.pt` | weights, float16 |

## Local test (CPU, tiny backbone, about 3 min)

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out N_LIMIT=6 EPOCHS=1 SEEDS=42,43 NUM_WORKERS=0 \
    BACKBONE=convnextv2_atto PRETRAINED=0 python 08_cue_augmentation/train_step9.py
```

For the local test, the input folder needs an `A0_s42.pt` made with the same
small backbone if the baseline evaluation is to run.
