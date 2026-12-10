# 07 Published detectors under the same protocol (step 7)

**Question:** are the shortcuts found in step 06 specific to our models, or do
published forgery detectors show them too?

Released weights of CAT-Net, MVSS-Net or TruFor are **not** used: they were
trained on CASIA v2 (TruFor also on IMD2020), so they would have seen the test
images. Instead, two well-known image-level detectors are re-implemented from
their papers and trained from scratch on the same benchmark split.

## Detectors

| | ELA-CNN | Constrained CNN |
|---|---|---|
| paper | Ali et al., *Image forgery detection using deep learning by recompressing images*, Electronics 11(3):403, 2022 | Bayar and Stamm, *Constrained convolutional neural networks: a new approach towards general purpose image manipulation detection*, IEEE TIFS 13(11):2691, 2018 |
| input | error level: abs(image - JPEG90(image)), scaled to 0-255, resized to 128 x 128 | grayscale 256 x 256 centre crop at native resolution (short side below 256 enlarged first) |
| network | Conv 32 5x5, Conv 32 5x5, max-pool, dropout 0.25, Dense 256, dropout 0.5, Dense 3 | constrained 5x5 layer (3 filters, centre -1, other weights sum to 1, re-imposed after every update), Conv 96 7x7 s2, Conv 64 5x5, Conv 64 5x5, Conv 128 1x1 (BN, TanH, pooling), FC 200, FC 200, FC 3 |
| optimiser | Adam, lr 1e-4, batch 32 | SGD momentum 0.95, lr 1e-3 halved every 4 epochs, weight decay 5e-4, batch 64 |
| parameters | 29.5 M | 1.6 M |

Both are trained for 30 epochs with horizontal-flip augmentation, the best
epoch is chosen by validation macro-F1, seeds 42-46, and hflip-TTA is used at
test time. The published settings were used without tuning.

## What the script does (`train_step7.py`)

1. Preprocesses all training and validation images once (ELA and crop inputs,
   in parallel worker processes) and keeps them in memory as uint8 tensors.
2. Runs a smoke test (one epoch on 48 images) for each detector.
3. Trains 2 detectors x 5 seeds.
4. For each of the six step 06 conditions, preprocesses the CASIA test split
   and the IMD2020 sample once and evaluates all ten models.
5. Writes the same files and metrics as step 06, so the tables line up.

## Inputs

Same as step 06, without the checkpoint dataset. Internet off.

## How to run

```bash
kaggle kernels push -p 07_published_baselines --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step7-baselines -p results/step7 \
    --file-pattern '^[^/]*\.(jsonl|csv|txt|log)$'
```

About 85 min on a T4: input preparation about 6 min, ELA about 5 min per seed,
constrained CNN about 9.5 min per seed, evaluation about 15 min.

## Outputs

| file | content |
|---|---|
| `train_log.jsonl` | per detector and seed: best validation macro-F1, minutes, history |
| `results.jsonl`, `summary.csv`, `preds/`, `eval_report.txt` | as in step 06, models `ELA` and `BAYAR` |

## Local test (CPU, a few minutes)

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out N_LIMIT=40 EPOCHS=2 SEEDS=42 NUM_WORKERS=2 \
    CONDITIONS=original,jpeg75 python 07_published_baselines/train_step7.py
```
