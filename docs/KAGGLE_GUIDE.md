# Running the steps on Kaggle

Every step folder is a Kaggle **script kernel**: one Python file plus a
`kernel-metadata.json`. You push the folder with the Kaggle CLI, Kaggle runs it
on its own machine, and you download the outputs.

## 1. One-time setup

1. Create a Kaggle account and **verify your phone number** (needed for GPU and
   internet access in kernels).
2. Create an API token: Kaggle, *Settings*, *API*, *Create New Token*. Save
   `kaggle.json` to `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`),
   or set the `KAGGLE_API_TOKEN` environment variable. Never commit this file.
3. Install the CLI: `pip install kaggle`, then check it with `kaggle kernels list --mine`.
4. Replace `YOUR_KAGGLE_USERNAME` in all `kernel-metadata.json` files (and in
   `04_forward_transfer_imd2020/make_ckpt_dataset.py`) with your user name.
   The kernel IDs (`lcfe-step0-clean-benchmark`, ...) can stay as they are;
   later steps refer to earlier ones by these IDs.

## 2. What `kernel-metadata.json` controls

| field | meaning |
|---|---|
| `id` | `<user>/<kernel-slug>`; later steps use it in `kernel_sources` |
| `code_file` | the script Kaggle runs |
| `is_private` | `true`: only you can see the kernel and its output |
| `enable_gpu` | `true` for training and evaluation steps |
| `enable_internet` | `true` only where ImageNet weights are downloaded (steps 03, 05, 08) |
| `dataset_sources` | Kaggle datasets mounted under `/kaggle/input` |
| `kernel_sources` | outputs of earlier kernels mounted under `/kaggle/input` (for example `benchmark_splits.csv`) |

## 3. Push, monitor, download

```bash
# push (creates the kernel or a new version) and start it
kaggle kernels push -p 03_in_distribution_training --accelerator NvidiaTeslaT4

# status: QUEUED, RUNNING, COMPLETE, ERROR or CANCEL_ACKNOWLEDGED
kaggle kernels status <user>/lcfe-step1-train

# download outputs when COMPLETE (logs, CSV, JSONL, checkpoints)
kaggle kernels output <user>/lcfe-step1-train -p step1_results/k1

# skip the 200 MB checkpoints if you only need numbers
kaggle kernels output <user>/lcfe-step1-train -p step1_results/k1 \
    --file-pattern '\.(jsonl|csv|txt|log|json)$'
```

While a kernel runs, the live log is visible on its Kaggle page (*Logs* tab).
The CLI cannot show it until the run ends.

## 4. Order and dependencies

```
01 clean benchmark --+--> 03 train --> checkpoint dataset --+--> 04 forward --+--> 06 shortcut tests
                     |                                      |                +--> 07 baselines
                     |                                      +----------------+--> 08 augmentation
                     +--> 05 reverse
```

A kernel can only start once every kernel in its `kernel_sources` has finished
at least once.

## 5. Quotas and limits

- GPU time is limited per account and week (about 30 h at the time of writing).
  The longest steps are 03 (about 29 h for all 10 runs, so it is split across
  several kernels) and 08 (about 6 h).
- One kernel run stops after 12 h. Step 03 therefore runs at most three seeds
  per kernel; its script also skips a run that would not finish in time.
- Pushing a new version while the old one is queued cancels the old one.

## 6. Splitting step 03 across kernels

`train_step1.py` reads its runs from the `JOBS` list (line 24). We used four
kernels:

| kernel | `JOBS` | time |
|---|---|---|
| 1 | `[("B", 42), ("B", 43), ("B", 44)]` | about 10 h |
| 2 | `[("B", 45), ("B", 46), ("A0", 42)]` | about 9 h |
| 3 | `[("A0", 43), ("A0", 44), ("A0", 45)]` | about 7.5 h |
| 4 | `[("A0", 46)]` | about 2.5 h |

Give each kernel its own `id` (for example `lcfe-step1-k1` ... `lcfe-step1-k4`)
and push them one after another (copy the folder four times, or edit, push,
edit, push).

## 7. Troubleshooting

| problem | what to do |
|---|---|
| Kernel stays `QUEUED` for a long time | Stop other running sessions of the account in the Kaggle web UI (including interactive notebooks), then push again. |
| `FileNotFoundError` at the start | A dataset or upstream kernel is missing from `kernel-metadata.json`, or the upstream kernel has not finished. |
| `files not found` assertion | The dataset version changed. Check the folder names listed in `docs/DATASETS.md`. |
| Pretrained weights fail to download | `enable_internet` must be `true` (steps 03, 05, 08) and the phone number must be verified. |
| Out of GPU memory | Do not raise the batch size; the scripts use batch 8 at 384 x 384 on a 16 GB T4. |
| Push fails with a connection error | Kaggle's API is busy. Wait a minute, check `kaggle kernels status`, push again. |
