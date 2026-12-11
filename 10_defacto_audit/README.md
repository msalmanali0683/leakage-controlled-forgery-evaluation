# 10 DEFACTO-vs-COCO audit (step 8)

**Question:** a classifier separates DEFACTO spliced images from COCO authentic
images almost perfectly. Is that a shortcut (file format, compression) or does
the network see the splices?

## Data

| class | source | files |
|---|---|---|
| authentic | COCO 2017 validation (`xthink/coco-2017-val-images`) | JPEG |
| spliced | DEFACTO splicing, part 1 (`defactodataset/defactosplicing`) | TIFF |

4,500 images per class, split 70/15/15 per class. Forgeries are grouped by their
background photograph (the COCO id in the DEFACTO file name). COCO images whose id
appears in a DEFACTO file name or annotation file would be removed (none are:
DEFACTO uses COCO 2014 training photographs). DEFACTO reuses photographs heavily,
so the script reports how many test forgeries share a donor or background
photograph with a training forgery. The split is in
[`splits/defacto_coco_splits.csv`](../splits).

## Probes

1. **File statistics per class:** format, colour mode, size, bytes per pixel, JPEG
   quality (from the quantisation table), chroma subsampling.
2. **Metadata-only classifiers** (logistic regression, random forest) on these
   statistics, no pixels: all statistics, and width and height only; on the native
   files and on the re-encoded files of probe 3.
3. **A0 with a two-class head**, step 03 recipe, seed 42, trained twice in parallel:
   on the native files, and on files re-saved (both classes) as JPEG quality 75,
   4:2:0, at their own size. Each model is tested on native and re-encoded test images.

## How to run

```bash
kaggle kernels push -p 10_defacto_audit --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step8-defacto -p results/step8 \
    --file-pattern '^[^/]*\.(jsonl|csv|txt|log|json)$'
```

Run time on Kaggle "T4 x2": about 2 h (building the set and the probes about
20 min, mostly reading the DEFACTO annotation files; the two trainings about
1.5 h in parallel).

## Outputs

| file | content |
|---|---|
| `defacto_coco_splits.csv` | the split: file, COCO ids, class, label, uid, group, split |
| `meta.csv` | probe 1 statistics per image, native and re-encoded |
| `probe_metadata.json` | probe 2 results |
| `results.jsonl`, `summary.csv`, `eval_report.txt` | probe 3: accuracy, F1, AUC, recall, confusion matrix |
| `train_results.jsonl` | per training: best validation F1, minutes, history |
| `preds/A0_{native,matched}_s42_{native,matched}.csv` | per-image probabilities (trained on / tested on) |

## Local test (CPU, tiny backbone, about 2 min)

Make a folder with `.../splicing_1_img/img/<n>_<12-digit id>.tif` and
`.../val2017/<12-digit id>.jpg`, then:

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out REENC_DIR=out/reenc N_PER_CLASS=30 EPOCHS=1 \
    NUM_WORKERS=0 BACKBONE=convnextv2_atto PRETRAINED=0 python 10_defacto_audit/train_step8.py
```
