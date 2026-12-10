"""Steps 4 and 5: format and resolution shortcut tests.

No training. The ten step 1 checkpoints (A0 and B, seeds 42-46, trained on the
clean CASIA benchmark) are evaluated after every test image has been passed
through the SAME processing, so that file format and image size no longer
differ between classes.

Why: on the benchmark test split the classes differ in format and size.
  authentic: JPEG (951) / BMP (3), median 384x256
  spliced:   JPEG (170) / TIFF (108), median 384x256
  AI:        JPEG (637) / PNG (317), median 1024x1024
If accuracy depends on these differences, it falls when they are removed.

Conditions (applied to every image before the usual 384x384 model input):
  original       no change (must reproduce the step 1 / step 2 numbers)
  jpeg95/75/50   re-encode as JPEG at quality 95 / 75 / 50          (step 4)
  casia_size     resize to 384x256 (landscape) or 256x384 (portrait),
                 lossless, so every image has the CASIA resolution   (step 5)
  casia_size_jpeg75  both: resize as above, then JPEG quality 75

Test sets:
  casia  the step 0 benchmark test split (954 authentic, 954 AI, 278 spliced)
  imd    the step 2 IMD2020 sample (412 authentic, 412 manipulated)

Outputs: results.jsonl (one row per model, seed, condition, test set),
summary.csv (mean and std over seeds), preds/<set>_<model>_s<seed>_<cond>.csv
(hflip-TTA probabilities), eval_report.txt.
Local test: INPUT_ROOT, OUT_DIR, N_LIMIT (images per class), CONDITIONS.
"""
import os, io, glob, json, re, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
N_LIMIT = int(os.environ.get("N_LIMIT", "0"))  # 0 = all images
ALL_CONDS = ["original", "jpeg95", "jpeg75", "jpeg50", "casia_size", "casia_size_jpeg75"]
CONDS = [c for c in os.environ.get("CONDITIONS", ",".join(ALL_CONDS)).split(",") if c]
SIZE = 384
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "4"))
os.makedirs(f"{OUT}/preds", exist_ok=True)
T0 = time.time()


def log(s):
    print(s, flush=True)
    with open(f"{OUT}/eval_report.txt", "a", encoding="utf8") as fh:
        fh.write(s + "\n")


def walk_find(pred):
    for root, dirs, files in os.walk(INPUT):
        r = pred(root.replace("\\", "/"), dirs, files)
        if r:
            return r
    raise FileNotFoundError


# ------------------------------------------------------------ 1. test sets
CSV = walk_find(lambda r, d, f: os.path.join(r, "benchmark_splits.csv") if "benchmark_splits.csv" in f else None)
CASIA_PARENT = walk_find(lambda r, d, f: r if "CASIA2" in d and os.path.isdir(os.path.join(r, "CASIA2", "Tp")) else None)
AI_DIR = walk_find(lambda r, d, f: r if r.endswith("/train/fake") else None)
IMD = walk_find(lambda r, d, f: r if "Authentic" in d and "img" in d else None)
IMD_CSV = walk_find(lambda r, d, f: os.path.join(r, "imd2020_sample.csv") if "imd2020_sample.csv" in f else None)
log(f"benchmark csv: {CSV}\ncasia: {CASIA_PARENT}\nai: {AI_DIR}\nimd2020: {IMD}\nimd sample: {IMD_CSV}")

bm = pd.read_csv(CSV)
ca = bm[bm.split == "test"].copy()
ca["file"] = [os.path.join(CASIA_PARENT, r) if r.startswith("CASIA2/") else os.path.join(AI_DIR, os.path.basename(r))
              for r in ca.rel_path]
ca = ca[["file", "rel_path", "cls", "label", "ext", "width", "height"]].reset_index(drop=True)

imd = pd.read_csv(IMD_CSV)
imd["file"] = [os.path.join(IMD, r) for r in imd.rel_path]
imd["cls"] = np.where(imd.label == 0, "authentic", "manipulated")
imd = imd[["file", "rel_path", "cls", "label", "ext", "width", "height"]].reset_index(drop=True)

if N_LIMIT:
    ca = ca.groupby("cls", group_keys=False).head(N_LIMIT).reset_index(drop=True)
    imd = imd.groupby("cls", group_keys=False).head(N_LIMIT).reset_index(drop=True)
missing = [f for f in pd.concat([ca.file, imd.file]) if not os.path.exists(f)]
assert not missing, f"{len(missing)} test files not found, e.g. {missing[:3]}"
log(f"casia test: {ca.cls.value_counts().to_dict()}; formats {ca.groupby('cls').ext.value_counts().to_dict()}")
log(f"imd2020 sample: {imd.cls.value_counts().to_dict()}; formats {imd.groupby('cls').ext.value_counts().to_dict()}")
log(f"conditions: {CONDS}")
SETS = {"casia": ca, "imd": imd}

# ------------------------------------------------------------ 2. models (same definitions as steps 1 and 2)
SRM = torch.tensor([
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, -2, 4, -2, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0]],
], dtype=torch.float32) / 4.0
SRM = SRM.unsqueeze(1).repeat(1, 3, 1, 1)


def srm_residual(x):
    return F.conv2d(x, SRM.to(x.device, x.dtype), padding=2)


class ConfigB(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.rgb = timm.create_model("convnextv2_base", pretrained=False, num_classes=0)
        self.srm = timm.create_model("convnextv2_nano", pretrained=False, num_classes=0, in_chans=3)
        self.fuse = nn.Sequential(nn.Linear(self.rgb.num_features + self.srm.num_features, 384),
                                  nn.LayerNorm(384), nn.GELU())
        self.head = nn.Linear(384, k)

    def forward(self, rgb, raw):
        return self.head(self.fuse(torch.cat([self.rgb(rgb), self.srm(srm_residual(raw))], 1)))


class ConfigA0(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.rgb = timm.create_model("convnextv2_base", pretrained=False, num_classes=0)
        self.head1 = nn.Linear(self.rgb.num_features, 512)
        self.head2 = nn.Linear(512, k)
        self.drop = nn.Dropout(0.4)

    def forward(self, rgb, raw):
        return self.head2(self.drop(F.gelu(self.head1(self.drop(self.rgb(rgb))))))


# ------------------------------------------------------------ 3. processing conditions
def jpeg(im, q):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def casia_size(im):
    w, h = im.size
    return im.resize((384, 256) if w >= h else (256, 384), Image.BICUBIC)


def apply_cond(im, cond):
    if cond == "original":
        return im
    if cond.startswith("jpeg"):
        return jpeg(im, int(cond[4:]))
    if cond == "casia_size":
        return casia_size(im)
    if cond == "casia_size_jpeg75":
        return jpeg(casia_size(im), 75)
    raise ValueError(cond)


class DS(Dataset):
    def __init__(self, files, cond):
        self.f, self.cond = files, cond
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])
        self.n = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = apply_cond(Image.open(self.f[i]).convert("RGB"), self.cond)
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        raw = self.t(im)
        return self.n(raw), raw


@torch.no_grad()
def predict(model, dl):
    """hflip-TTA probabilities (mean of the logits of the image and its mirror)."""
    model.eval()
    out = []
    for rgb, raw in dl:
        rgb, raw = rgb.to(DEVICE), raw.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            lo = (model(rgb, raw).float() + model(rgb.flip(3), raw.flip(3)).float()) / 2
        out.append(F.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------ 4. metrics
def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def metrics(name, df, p):
    arg = p.argmax(1)
    y = df.label.values
    pm = p[:, 2] / (p[:, 0] + p[:, 2] + 1e-9)  # mapping 1: authentic vs spliced
    r = {}
    if name == "casia":
        r["acc3"] = float((arg == y).mean())
        r["f1_3"] = float(f1_score(y, arg, average="macro"))
        r["cm3"] = confusion_matrix(y, arg, labels=[0, 1, 2]).tolist()
        for k, c in enumerate(["auth", "ai", "spl"]):
            r[f"recall_{c}"] = float((arg[y == k] == k).mean())
        m = np.isin(y, [0, 2])
        yb = (y[m] == 2).astype(int)
        r["as_acc"] = float(((pm[m] >= 0.5).astype(int) == yb).mean())
        r["as_auc"] = safe_auc(yb, pm[m])
        r["ai_auc"] = safe_auc((y == 1).astype(int), p[:, 1])
        r["auth_to_ai"] = float((arg[y == 0] == 1).mean())
        # spliced recall split by the original file format (TIFF is lossless, JPEG is not)
        ext = df.ext.values
        for e in [".tif", ".jpg"]:
            s = (y == 2) & (ext == e)
            r[f"recall_spl{e}"] = float((arg[s] == 2).mean()) if s.any() else float("nan")
    else:
        yp = (pm >= 0.5).astype(int)
        r["as_acc"] = float((yp == y).mean())
        r["as_f1"] = float(f1_score(y, yp, average="macro"))
        r["as_auc"] = safe_auc(y, pm)
        r["m2_auc"] = safe_auc(y, p[:, 1] + p[:, 2])
        r["auth_to_ai"] = float((arg[y == 0] == 1).mean())
        r["manip_to_ai"] = float((arg[y == 1] == 1).mean())
    return r


# ------------------------------------------------------------ 5. run
ckpts = sorted(p for p in glob.glob(f"{INPUT}/**/*.pt", recursive=True)
               if re.fullmatch(r"(A0|B)_s\d+\.pt", os.path.basename(p)))
log(f"checkpoints found: {[os.path.basename(p) for p in ckpts]}")
assert ckpts, "no step 1 checkpoints in the input"
rows = []
for path in ckpts:
    kind, seed = re.match(r"(A0|B)_s(\d+)\.pt$", os.path.basename(path)).groups()
    seed = int(seed)
    model = ConfigB() if kind == "B" else ConfigA0()
    sd = torch.load(path, map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.to(DEVICE)
    for cond in CONDS:
        for name, df in SETS.items():
            dl = DataLoader(DS(df.file.tolist(), cond), 32, num_workers=NUM_WORKERS,
                            pin_memory=DEVICE.type == "cuda")
            p = predict(model, dl)
            pd.DataFrame(dict(rel_path=df.rel_path, cls=df.cls, label=df.label, ext=df.ext,
                              p_auth=p[:, 0], p_ai=p[:, 1], p_spl=p[:, 2])
                         ).to_csv(f"{OUT}/preds/{name}_{kind}_s{seed}_{cond}.csv", index=False)
            r = dict(model=kind, seed=seed, cond=cond, set=name, **metrics(name, df, p))
            rows.append(r)
            with open(f"{OUT}/results.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            if name == "casia":
                log(f"[{kind} s{seed}] {cond:18s} casia acc3 {r['acc3']:.4f} auth-vs-spl acc {r['as_acc']:.4f} "
                    f"auc {r['as_auc']:.4f} | recall auth {r['recall_auth']:.3f} ai {r['recall_ai']:.3f} "
                    f"spl {r['recall_spl']:.3f} (tif {r['recall_spl.tif']:.3f} jpg {r['recall_spl.jpg']:.3f}) "
                    f"| auth->ai {r['auth_to_ai']:.3f}  ({(time.time() - T0) / 60:.1f} min)")
            else:
                log(f"[{kind} s{seed}] {cond:18s} imd   auth-vs-spl acc {r['as_acc']:.4f} auc {r['as_auc']:.4f} "
                    f"m2 auc {r['m2_auc']:.4f} | auth->ai {r['auth_to_ai']:.3f} manip->ai {r['manip_to_ai']:.3f}")
    del model, sd
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ------------------------------------------------------------ 6. summary over seeds
res = pd.DataFrame(rows).drop(columns=["cm3"], errors="ignore")
num = [c for c in res.columns if c not in ("model", "seed", "cond", "set")]
summ = res.groupby(["set", "model", "cond"], sort=False)[num].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reset_index()
summ.to_csv(f"{OUT}/summary.csv", index=False)
for name in SETS:
    keep = ["acc3", "as_acc", "as_auc", "recall_ai", "recall_spl", "recall_spl.tif", "recall_spl.jpg", "auth_to_ai"] \
        if name == "casia" else ["as_acc", "as_auc", "m2_auc", "auth_to_ai", "manip_to_ai"]
    t = summ[summ.set == name][["model", "cond"] + [f"{k}_mean" for k in keep]]
    log(f"\n== {name}: mean over seeds ==\n" + t.round(4).to_string(index=False))
log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
