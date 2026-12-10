# 06 Format and resolution shortcut tests (steps 4 and 5)

**Question:** in the benchmark the classes differ in file format and size
(authentic: JPEG 384 x 256; spliced: JPEG or TIFF 384 x 256; AI: JPEG or PNG
1024 x 1024). Do the step 1 models rely on these differences?

The test: pass **every** test image through the same processing, so format and
size no longer differ between classes, and see how much accuracy is left.
No retraining.

## Conditions

| condition | processing applied to every test image |
|---|---|
| `original` | none (must reproduce steps 03 and 04 exactly; a built-in check) |
| `jpeg95`, `jpeg75`, `jpeg50` | re-encode as JPEG at quality 95 / 75 / 50 (step 4) |
| `casia_size` | resize to 384 x 256 (landscape) or 256 x 384 (portrait), bicubic, lossless (step 5) |
| `casia_size_jpeg75` | resize as above, then JPEG quality 75 (both cues removed) |

JPEG encoding happens in memory; no files are written.

## Test sets

- `casia`: the benchmark test split (954 / 954 / 278);
- `imd`: the step 04 IMD2020 sample (412 + 412).

## Inputs

| source | type |
|---|---|
| CASIA v2.0, AI dataset, IMD2020 | datasets |
| `<you>/lcfe-step1-checkpoints` | the ten step 1 checkpoints |
| `<you>/lcfe-step0-clean-benchmark` | kernel output (`benchmark_splits.csv`) |
| `<you>/lcfe-step2-imd2020-forward` | kernel output (`imd2020_sample.csv`) |

## How to run

```bash
kaggle kernels push -p 06_shortcut_tests --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step45-shortcut -p results/step45 \
    --file-pattern '^[^/]*\.(jsonl|csv|txt|log)$'      # summaries only
```

About 2.3 h for 10 checkpoints x 6 conditions x 2 test sets. Use the
`CONDITIONS` environment variable in a local test to run fewer conditions.

## Outputs

| file | content |
|---|---|
| `results.jsonl` | one line per model, seed, condition and test set (metrics in `docs/OUTPUT_FORMATS.md`) |
| `summary.csv` | mean and std over seeds |
| `preds/{casia,imd}_{A0,B}_s{seed}_{cond}.csv` | per-image probabilities (120 files) |
| `eval_report.txt` | the log, ending with mean tables |

## How to read it

- A large drop in spliced recall after a single `jpeg95` re-save means the model
  used compression traces of the source files, not splicing artefacts.
- `recall_spl.tif` vs `recall_spl.jpg` shows whether the drop is limited to
  TIFF (lossless) splices.
- AI recall after `casia_size` and `casia_size_jpeg75` shows whether "AI" means
  "large PNG / JPEG image".
- `auth_to_ai` on `imd` shows how many genuine photos are called AI-generated.

## Local test

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out N_LIMIT=10 NUM_WORKERS=0 \
    CONDITIONS=original,jpeg75 python 06_shortcut_tests/eval_step45.py
```
