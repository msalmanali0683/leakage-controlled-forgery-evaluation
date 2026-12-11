# Output files

All kernels write to `/kaggle/working` (the kernel output). File names and
columns are the same across steps, so one analysis script can read any of them.

## Label codes and probability columns

| column | meaning |
|---|---|
| `label` | true class: 0 authentic, 1 AI-generated, 2 spliced. For IMD2020: 0 authentic, 1 manipulated |
| `p_auth`, `p_ai`, `p_spl` | softmax probabilities of the three classes (sum to 1) |
| `pred` | `argmax` of the three probabilities (where saved) |
| `cls` | class name (`authentic`, `ai`, `spliced`, `manipulated`) |
| `ext` | original file extension (`.jpg`, `.png`, `.tif`, `.bmp`) |
| `rel_path` | path relative to the dataset root, the key for joining files |

## Two-class scores

| name | score | used for |
|---|---|---|
| Mapping 1 (M1) | `p_spl / (p_auth + p_spl)` | authentic vs spliced: CASIA authentic + spliced rows, and IMD2020 |
| Mapping 2 (M2) | `p_ai + p_spl` | authentic vs anything not authentic (IMD2020) |

The decision threshold is 0.5.

## `benchmark_splits.csv` (step 01)

`path, rel_path, cls, label, base_group, md5, phash_hex, width, height, ext, group_id, split`

- `base_group`: the lineage key (for example `au_ani00002`); images of one
  source share it.
- `group_id`: the final group after union-find over lineage and pHash
  near-duplicates; a group never crosses splits.
- `split`: `train`, `val` or `test`.
- `md5`, `phash_hex`: exact and perceptual hashes (64-bit DCT pHash).

## `preds/*.csv`

| step | file name | extra columns |
|---|---|---|
| 03 | `preds/{A0,B}_s{seed}_{plain,tta}.csv` | `group_id`, `pred` |
| 04 | `preds/{A0,B}_s{seed}_{plain,tta}.csv` | none |
| 05 | `preds/{home,casia}_{A0,B}_s{seed}_{plain,tta}.csv` | none |
| 06, 07, 08 | `preds/{casia,imd}_{model}_s{seed}_{condition}.csv` | `ext` |
| 09 | `preds/{A0,B}_{real,permuted}_s{seed}_{original,shuffle4,shuffle8,shuffle16}.csv` | none |

## `results.jsonl`

One JSON object per line.

- **Step 03:** `model, seed, best_val_f1, minutes, n_train, n_val, n_test, history`
  (validation macro-F1 per epoch), and for `plain` and `tta`: `acc, f1, e12`
  (authentic-spliced confusions), `cm`.
- **Step 04:** `model, seed`, and for `plain` and `tta`: `mapping1` and
  `mapping2` (each `acc, f1, auc, ece, best_thr_acc, cm`) and `predicted_share`
  (how often each class is predicted for authentic and manipulated images).
  `best_thr_acc` uses a threshold chosen on the test set: a diagnostic, never a result.
- **Steps 06, 07, 08:** `model, seed, cond, set` and, for `set = casia`:
  `acc3, f1_3, cm3, recall_auth, recall_ai, recall_spl, as_acc, as_auc, ai_auc,
  auth_to_ai, recall_spl.tif, recall_spl.jpg`; for `set = imd`:
  `as_acc, as_f1, as_auc, m2_auc, auth_to_ai, manip_to_ai`.

| metric | meaning |
|---|---|
| `acc3`, `f1_3` | three-class accuracy and macro-F1 |
| `recall_*` | per-class recall |
| `as_acc`, `as_auc`, `as_f1` | authentic vs spliced (Mapping 1) |
| `ai_auc` | AI vs rest, score `p_ai` |
| `m2_auc` | Mapping 2 AUC |
| `auth_to_ai` | share of authentic images predicted "AI-generated" |
| `manip_to_ai` | share of manipulated IMD2020 images predicted "AI-generated" |
| `recall_spl.tif`, `recall_spl.jpg` | spliced recall split by original file format |

## `summary.csv` (steps 06, 07, 08)

Mean and standard deviation over seeds of every metric above, one row per
`set, model, cond`; columns are `<metric>_mean` and `<metric>_std`.

## Checkpoints

`ckpt/<model>_s<seed>.pt`: the model `state_dict` in float16 (about 200 MB for
ConvNeXt-V2-base). Load with
`model.load_state_dict({k: v.float() for k, v in torch.load(path).items()})`.
