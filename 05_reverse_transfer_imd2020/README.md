# 05 Reverse transfer: IMD2020 to CASIA (step 3)

**Question:** if the models are trained on IMD2020 instead, do they detect
splicing on the CASIA benchmark? This is the opposite direction of step 04, and
it also gives an in-distribution result on IMD2020 ("home").

## What the script does (`train_step3.py`)

1. **Builds a three-class IMD2020-home set**, 414 images per class:
   - authentic: all 414 IMD2020 originals;
   - manipulated (in place of "spliced"): one manipulated image per image ID,
     first the IDs whose original is present, then other IDs at random;
     IMD2020 mixes splicing, copy-move and inpainting;
   - AI-generated: 414 images from the AI pool that are not in the CASIA
     benchmark.
2. **Removes any image within pHash distance 10 of a benchmark image**, so
   nothing in training is near the CASIA test set.
3. **Groups** an original with its manipulated copies (shared 5-digit ID) and
   merges pHash near-duplicates (union-find), then splits groups 70 / 15 / 15
   (seed 42).
4. **Trains A0 and B** with exactly the step 1 recipe (folder 03), five seeds
   each (10 runs).
5. **Tests each run** on (a) the IMD2020-home test split and (b) the CASIA
   benchmark test split (954 authentic, 954 AI, 278 spliced).

## Inputs

| source | type |
|---|---|
| `divg07/casia-20-image-tampering-detection-dataset` | dataset |
| `tristanzhang32/ai-generated-images-vs-real-images` | dataset |
| `saikotahmed/imd2020` | dataset |
| `<you>/lcfe-step0-clean-benchmark` | kernel output |

Internet is on (ImageNet weights).

## How to run

```bash
kaggle kernels push -p 05_reverse_transfer_imd2020 --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/lcfe-step3-imd2020-reverse -p results/step3 \
    --file-pattern '\.(jsonl|csv|txt|log)$'
```

All ten runs fit in one kernel (about 3 h), because the training set is small.

## Outputs

| file | content |
|---|---|
| `home_splits.csv` | the IMD2020-home set and its split |
| `preds/{home,casia}_{A0,B}_s{seed}_{plain,tta}.csv` | per-image probabilities on both test sets |
| `results.jsonl` | three-class metrics, authentic-vs-spliced metrics (Mapping 1), per-class recall, AUC, ECE |
| `ckpt/rev_{A0,B}_s{seed}.pt` | weights |
| `report.txt` | the log |

## Local test

```bash
INPUT_ROOT=/path/to/small/input OUT_DIR=out PRETRAINED=0 EPOCHS=1 NUM_WORKERS=0 \
    BENCH_TEST_PER_CLASS=10 python 05_reverse_transfer_imd2020/train_step3.py
```

Set `JOBS_ENV="A0:42,B:42"` to run only some (model:seed) pairs; by default all ten runs (A0 and B, seeds 42-46) are done.
