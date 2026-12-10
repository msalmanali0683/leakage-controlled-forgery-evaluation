"""Collect the step 1 checkpoints and upload them as a private Kaggle dataset
(YOUR_KAGGLE_USERNAME/lcfe-step1-checkpoints), the input of step 2.

Run from the repository root after all step 1 kernel outputs are downloaded into
step1_results/<kernel>/:
    python 04_forward_transfer_imd2020/make_ckpt_dataset.py          # check only
    python 04_forward_transfer_imd2020/make_ckpt_dataset.py --upload # create or new version
Smoke checkpoints are skipped, so the upload holds only A0_sN.pt / B_sN.pt.
"""
import os, re, sys, glob, json, shutil, subprocess

SLUG = "YOUR_KAGGLE_USERNAME/lcfe-step1-checkpoints"
STAGE = os.path.join("04_forward_transfer_imd2020", "ckpt_upload")
EXPECTED = {f"{k}_s{s}.pt" for k in ("A0", "B") for s in range(42, 47)}

found = {}
for p in glob.glob(os.path.join("step1_results", "**", "*.pt"), recursive=True):
    n = os.path.basename(p)
    if re.fullmatch(r"(A0|B)_s\d+\.pt", n):
        found.setdefault(n, p)
print("found:", sorted(found))
print("missing:", sorted(EXPECTED - set(found)) or "none")
if "--upload" not in sys.argv:
    sys.exit(0)

os.makedirs(STAGE, exist_ok=True)
for n, p in found.items():
    dst = os.path.join(STAGE, n)
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(p):
        shutil.copy2(p, dst)
with open(os.path.join(STAGE, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": "LCFE Step1 Checkpoints", "id": SLUG, "licenses": [{"name": "CC0-1.0"}]}, fh)

env = dict(os.environ)  # uses your normal Kaggle API credentials (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN)
kg = [sys.executable, "-m", "kaggle.cli", "datasets"]
exists = subprocess.run(kg + ["files", SLUG], env=env, capture_output=True, text=True).returncode == 0
cmd = kg + (["version", "-p", STAGE, "-m", "step 1 checkpoints", "-r", "skip"] if exists
            else ["create", "-p", STAGE, "-r", "skip"])  # new datasets are private by default
print(" ".join(cmd[2:]))
subprocess.run(cmd, env=env, check=True)
