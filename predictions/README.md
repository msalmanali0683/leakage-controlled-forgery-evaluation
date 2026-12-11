# Per-image test predictions

These are the per-image probabilities behind every table in the paper, copied
from the `preds/` output of each Kaggle run. With them, every accuracy, F1, AUC,
confusion matrix and paired test in the paper can be recomputed on a laptop,
without a GPU.

| folder | step | runs |
|---|---|---|
| `03_in_distribution_training` | 1 | A0 and B, seeds 42 to 46, plain and TTA, CASIA test split |
| `04_forward_transfer_imd2020` | 2 | the same models on IMD2020 |
| `05_reverse_transfer_imd2020` | 3 | models trained on IMD2020: `home_` = IMD2020 test, `casia_` = CASIA test |
| `06_shortcut_tests` | 4-5 | step 1 models after JPEG re-compression and resizing (CASIA test split and IMD2020 sample; 120 files) |
| `07_published_baselines` | 7 | ELA-CNN and Bayar-Stamm CNN under the same protocol and tests |
| `08_cue_augmentation` | 9 | A0 trained with cue-randomising augmentation (`A0aug`), and A0 on the new conditions |
| `09_shortcut_controls` | 10 | patch shuffle (5 seeds) and permuted-label training (seed 42) |
| `10_defacto_audit` | 8 | DEFACTO vs COCO, two classes: `A0_<trained on>_s42_<tested on>.csv`, native or matched (re-encoded) files; columns `uid, cls, label, p_auth, p_spl` |

Columns: `rel_path` (image path inside its source dataset), `label` (0 authentic,
1 AI-generated, 2 spliced; for IMD2020 0 authentic, 1 manipulated) and
`p_auth, p_ai, p_spl` (softmax probabilities). Some steps add `cls`,
`group_id`, `pred` or `ext`; file names and extra columns are listed in
[`docs/OUTPUT_FORMATS.md`](../docs/OUTPUT_FORMATS.md).

Example: accuracy of one run

```python
import pandas as pd
d = pd.read_csv("predictions/03_in_distribution_training/B_s42_tta.csv")
pred = d[["p_auth", "p_ai", "p_spl"]].values.argmax(1)
print((pred == d.label).mean())
```

`rel_path` can be joined with `splits/benchmark_splits.csv` to recover the
lineage group of each CASIA test image.

## Note on `06_shortcut_tests`

The IMD2020 files of model B (seeds 42-46) and of A0 seed 46 were not kept in the
original step 4-5 output. They were regenerated with the same evaluation code
(`06_shortcut_tests/eval_step45.py`, IMD2020 set only) from the released checkpoints
(release `v1.0-checkpoints`). As a check, A0 seed 42 was re-run in the same job: its
six files are identical to the original ones (largest probability difference 0), and
every regenerated file reproduces the accuracy, AUC and authentic-to-AI share logged
by the original run to within 0.0005.

