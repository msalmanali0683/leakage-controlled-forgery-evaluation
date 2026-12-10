# 03 In-distribution training (step 1)

Trains the two image models on the clean benchmark and tests them on its test
split. These ten checkpoints are reused by steps 04, 06 and 08.

## Models

| name | architecture | loss |
|---|---|---|
| **A0** | ConvNeXt-V2-base (ImageNet weights, `timm`) + MLP head (Linear 512, GELU, dropout 0.4, Linear 3) | cross-entropy |
| **B** | A0's RGB backbone + a ConvNeXt-V2-nano on fixed SRM noise residuals (three 5x5 high-pass filters); features concatenated, Linear 384, LayerNorm, GELU, Linear 3 | cross-entropy + 0.5 x pair penalty (probability of "spliced" on authentic images plus probability of "authentic" on spliced images) |

## Training recipe (identical for every run)

| setting | value |
|---|---|
| input | 384 x 384 resize, ImageNet normalisation |
| augmentation | horizontal flip, ColorJitter(0.1, 0.1, 0.1) |
| optimiser | AdamW, lr 2e-5, weight decay 1e-2 |
| schedule | cosine over 10 epochs, per step |
| batch | 8, mixed precision (AMP) |
| model selection | epoch with the best validation macro-F1 |
| seeds | 42, 43, 44, 45, 46 |
| test | plain and hflip-TTA predictions on the test split |

## Step-by-step

1. Make sure `01_clean_benchmark` has finished (its output is mounted through
   `kernel_sources`).
2. Choose the runs of this kernel by editing line 24 of `train_step1.py`:
   ```python
   JOBS = [("A0", 42), ("B", 42)]   # (model, seed) pairs
   ```
   One A0 run takes about 144 min and one B run about 197 min on a T4. A
   kernel stops after 12 h, so put at most three runs in one kernel. The split
   we used is in `docs/KAGGLE_GUIDE.md`, section 6.
3. Give the kernel a unique `id` in `kernel-metadata.json` if you run several.
4. Push it with a GPU:
   ```bash
   kaggle kernels push -p 03_in_distribution_training --accelerator NvidiaTeslaT4
   ```
   The script first runs a smoke test (one epoch on 24 images per class) for
   each model type, then the real runs. It skips a run that would not finish
   before the time limit (`TIME_LIMIT_H = 11`).
5. When the status is `COMPLETE`, download each kernel's output into its own
   folder:
   ```bash
   kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step1-train -p step1_results/k1
   ```

## Outputs

| file | content |
|---|---|
| `ckpt/{A0,B}_s{seed}.pt` | best-epoch weights, float16 |
| `preds/{A0,B}_s{seed}_{plain,tta}.csv` | per-image test probabilities |
| `results.jsonl` | one line per run: validation history, test accuracy, macro-F1, confusion matrix |
| `*_smoke.*` | smoke-test files; ignore them |

## Analysis (`analyze_step1.py`, local)

```bash
python 03_in_distribution_training/analyze_step1.py step1_results/k1 step1_results/k2 \
       step1_results/k3 step1_results/k4 --tag tta --out step1_analysis
```

It searches the folders for `preds/{A0,B}_s{seed}_{tag}.csv` and writes:

| file | content |
|---|---|
| `per_run.csv` | per model and seed: accuracy (Wilson CI), macro-F1, authentic-spliced confusions, per-class precision / recall / F1, one-vs-rest AUC, ECE |
| `summary.md` | mean and std per model, bootstrap CIs, McNemar test per seed, paired t-test over seeds |
| `latex_snippets.tex` | LaTeX table rows |
| `fig_confusion_*.png/.pdf`, `fig_roc_*.png/.pdf` | figures for the median seed of each model |

## Next step

Upload the ten checkpoints as a private Kaggle dataset, as described in
`04_forward_transfer_imd2020/README.md`, step 1.
