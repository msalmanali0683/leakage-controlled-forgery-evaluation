"""Step 2: forward cross-dataset test, CASIA benchmark -> IMD2020.

No training. The A0 and B checkpoints saved by step 1 (trained on the clean
option-A benchmark, five seeds each) are evaluated on a balanced IMD2020
sample, so in-distribution and cross-dataset numbers come from the same models.

IMD2020 test set: all authentic images (414) and an equal random sample of
manipulated images (seed 42). The sample list with MD5 and pHash is saved.
Overlap with every benchmark image (train/val/test) is checked by exact MD5
and by pHash Hamming distance <= 10, using the same pHash as step 0.

Binary decisions from the three-class output (Section 4 of the paper):
  Mapping 1: p_manip = p_spl / (p_auth + p_spl)   (authentic vs spliced)
  Mapping 2: p_manip = p_ai + p_spl               (authentic vs non-authentic)
threshold 0.5. Reported per checkpoint, plain and hflip-TTA: accuracy,
macro-F1, confusion matrix, ROC-AUC, ECE, the best-threshold accuracy
(diagnostic only, chosen on the test set), and how often each of the three
classes is predicted.

Inputs (Kaggle): saikotahmed/imd2020, the step 0 kernel output
(benchmark_splits.csv) and a dataset holding the step 1 checkpoints (*.pt).
For a local test set INPUT_ROOT, OUT_DIR and N_PER_CLASS.
"""
import os, glob, json, random, hashlib, re, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from scipy.fftpack import dct
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
N_PER_CLASS = int(os.environ.get("N_PER_CLASS", "414"))
SEED, SIZE, PHASH_T = 42, 384, 10
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


# ------------------------------------------------------------ 1. IMD2020 files
# same layout as step 3: originals in Authentic/, manipulated copies in img/ (file name starts with the 5-digit id)
IMD = walk_find(lambda r, d, f: r if "Authentic" in d and "img" in d else None)
auth = sorted(p.replace("\\", "/") for p in glob.glob(f"{IMD}/Authentic/*") if os.path.splitext(p)[1].lower() in IMG_EXT)
fakes = {}
for p in sorted(glob.glob(f"{IMD}/img/*")):
    if os.path.splitext(p)[1].lower() in IMG_EXT:
        fakes.setdefault(os.path.basename(p)[:5], []).append(p.replace("\\", "/"))
log(f"IMD2020 root: {IMD}")
log(f"authentic files {len(auth)}, ids with a manipulated copy {len(fakes)}, "
    f"manipulated files {sum(len(v) for v in fakes.values())}")
assert len(auth) >= N_PER_CLASS and len(fakes) >= N_PER_CLASS, "unexpected IMD2020 layout"
rng = random.Random(SEED)
auth_s = auth if len(auth) == N_PER_CLASS else sorted(rng.sample(auth, N_PER_CLASS))
# one manipulated image per id (random id, random copy), so no id contributes twice
manip_s = sorted(rng.choice(fakes[i]) for i in rng.sample(sorted(fakes), N_PER_CLASS))


def phash(path):
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    d = dct(dct(np.asarray(im, dtype=np.float32), axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    v = 0
    for b in (d > np.median(d)).flatten():
        v = (v << 1) | int(b)
    return v


rows = []
for lab, lst in [(0, auth_s), (1, manip_s)]:
    for p in lst:
        with open(p, "rb") as fh:
            md5 = hashlib.md5(fh.read()).hexdigest()
        with Image.open(p) as im:
            w, h = im.size
        rows.append(dict(file=p, rel_path=os.path.relpath(p, IMD).replace("\\", "/"), label=lab,
                         md5=md5, phash_hex=f"{phash(p):016x}", width=w, height=h,
                         ext=os.path.splitext(p)[1].lower()))
te = pd.DataFrame(rows)
te.drop(columns="file").to_csv(f"{OUT}/imd2020_sample.csv", index=False)
log(f"sample: {int((te.label == 0).sum())} authentic + {int((te.label == 1).sum())} manipulated (seed {SEED})")
log(f"formats: {te.groupby('label').ext.value_counts().to_dict()}")
log(f"median size authentic {te[te.label == 0][['width', 'height']].median().tolist()}, "
    f"manipulated {te[te.label == 1][['width', 'height']].median().tolist()}")

# ------------------------------------------------------------ 2. overlap with the benchmark
CSV = walk_find(lambda r, d, f: os.path.join(r, "benchmark_splits.csv") if "benchmark_splits.csv" in f else None)
bm = pd.read_csv(CSV)
exact = te.md5.isin(set(bm.md5))
H_bm = np.array([int(h, 16) for h in bm.phash_hex], dtype=np.uint64)
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
near = []
for i, h in enumerate(te.phash_hex):
    x = np.uint64(int(h, 16)) ^ H_bm
    d = POP8[x.view(np.uint8)].reshape(-1, 8).sum(1)
    j = int(d.argmin())
    if d[j] <= PHASH_T:
        near.append(dict(imd=te.rel_path[i], benchmark=bm.rel_path[j], split=bm.split[j], hamming=int(d[j])))
pd.DataFrame(near, columns=["imd", "benchmark", "split", "hamming"]).to_csv(f"{OUT}/overlap_phash.csv", index=False)
log(f"overlap with benchmark ({len(bm)} images): exact MD5 {int(exact.sum())}, pHash<={PHASH_T} {len(near)}")
drop = exact | te.rel_path.isin({r["imd"] for r in near})
te = te[~drop].reset_index(drop=True)
log(f"dropped {int(drop.sum())} overlapping images; evaluated: {int((te.label == 0).sum())} authentic + "
    f"{int((te.label == 1).sum())} manipulated")
te.drop(columns="file").to_csv(f"{OUT}/imd2020_sample.csv", index=False)

# ------------------------------------------------------------ 3. models (same definitions as step 1)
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


class DS(Dataset):
    def __init__(self, files):
        self.f = files
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])
        self.n = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = Image.open(self.f[i]).convert("RGB")
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        raw = self.t(im)
        return self.n(raw), raw


@torch.no_grad()
def predict(model, dl):
    """One pass over the data: plain probabilities and hflip-TTA probabilities (mean of the two logits)."""
    model.eval()
    plain, tta = [], []
    for rgb, raw in dl:
        rgb, raw = rgb.to(DEVICE), raw.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            lo = model(rgb, raw).float()
            lf = model(rgb.flip(3), raw.flip(3)).float()
        plain.append(F.softmax(lo, 1).cpu().numpy())
        tta.append(F.softmax((lo + lf) / 2, 1).cpu().numpy())
    return {"plain": np.concatenate(plain), "tta": np.concatenate(tta)}


def ece(y, p, bins=15):
    conf = np.where(p >= 0.5, p, 1 - p)
    corr = ((p >= 0.5).astype(int) == y)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def binary_metrics(y, pm):
    yp = (pm >= 0.5).astype(int)
    cm = confusion_matrix(y, yp, labels=[0, 1])
    best = max(((pm >= t).astype(int) == y).mean() for t in np.unique(np.r_[pm, 0.5]))
    return dict(acc=float((yp == y).mean()), f1=float(f1_score(y, yp, average="macro")),
                auc=float(roc_auc_score(y, pm)), ece=ece(y, pm), best_thr_acc=float(best), cm=cm.tolist())


ckpts = sorted(p for p in glob.glob(f"{INPUT}/**/*.pt", recursive=True) if "smoke" not in os.path.basename(p))
log(f"checkpoints found: {[os.path.basename(p) for p in ckpts]}")
assert ckpts, "no step 1 checkpoints in the input"
dl = DataLoader(DS(te.file.tolist()), 32, num_workers=int(os.environ.get("NUM_WORKERS", "2")),
                pin_memory=DEVICE.type == "cuda")
y = te.label.values
for path in ckpts:
    m = re.match(r"(A0|B)_s(\d+)\.pt$", os.path.basename(path))
    if not m:
        log(f"skip {path}: name not A0_sN.pt or B_sN.pt")
        continue
    kind, seed = m.group(1), int(m.group(2))
    model = (ConfigB() if kind == "B" else ConfigA0())
    sd = torch.load(path, map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.to(DEVICE)
    rec = dict(model=kind, seed=seed)
    probs = predict(model, dl)
    for tag in ("plain", "tta"):
        p = probs[tag]
        pd.DataFrame(dict(rel_path=te.rel_path, label=y, p_auth=p[:, 0], p_ai=p[:, 1], p_spl=p[:, 2])
                     ).to_csv(f"{OUT}/preds/{kind}_s{seed}_{tag}.csv", index=False)
        m1 = p[:, 2] / (p[:, 0] + p[:, 2] + 1e-9)
        m2 = p[:, 1] + p[:, 2]
        arg = p.argmax(1)
        rec[tag] = dict(mapping1=binary_metrics(y, m1), mapping2=binary_metrics(y, m2),
                        predicted_share={c: {n: float((arg[y == c] == k).mean()) for k, n in
                                             enumerate(["auth", "ai", "spl"])} for c in (0, 1)})
    with open(f"{OUT}/results.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    r = rec["tta"]
    log(f"[{kind} s{seed}] ({(time.time() - T0) / 60:.1f} min) TTA  M1 acc {r['mapping1']['acc']:.4f} f1 {r['mapping1']['f1']:.4f} "
        f"auc {r['mapping1']['auc']:.4f} cm {r['mapping1']['cm']} | M2 acc {r['mapping2']['acc']:.4f} "
        f"auc {r['mapping2']['auc']:.4f} | pred share auth-imgs {r['predicted_share'][0]} "
        f"manip-imgs {r['predicted_share'][1]}")
    del model, sd
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
