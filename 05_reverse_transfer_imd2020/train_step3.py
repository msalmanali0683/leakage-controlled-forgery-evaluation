"""Step 3: reverse cross-dataset test, IMD2020 -> CASIA benchmark,
plus the IMD2020-home in-distribution result from the same runs.

IMD2020-home set (three classes, 414 each):
  authentic : all 414 IMD2020 originals (Authentic/NNNNN_orig.*)
  spliced   : 414 manipulated images (img/NNNNN_fake*.*), one per id: first the ids whose
              original is in Authentic/ (only a few dozen in this copy), then other ids
              at random; IMD2020 mixes splicing, copy-move and inpainting, so this class
              is "manipulated", used in the place of the spliced class
  ai        : 414 images from the AI pool that are not in the CASIA benchmark
Grouping: an original and its manipulated copy share a group (the 5-digit id);
AI images and any pHash (Hamming <= 10) near-duplicates are merged with union-find.
Groups are split 70/15/15 (seed 42). Images within pHash 10 of any benchmark
image are dropped first, so nothing in training is near the CASIA test set.

Models and training: exactly as step 1 (A0 and B, 384x384, batch 8, AdamW 2e-5,
cosine, 10 epochs, AMP, best epoch by val macro-F1), five seeds each.
Each run is tested on (a) the IMD2020-home test split and (b) the held-out
CASIA benchmark test split (954 authentic, 954 AI, 278 spliced). Saved:
per-image probabilities (plain and hflip-TTA), three-class metrics,
authentic-vs-spliced metrics (Mapping 1), per-class recall, AUC and ECE.

For a local test set INPUT_ROOT, OUT_DIR, PRETRAINED=0, EPOCHS, JOBS_ENV,
BENCH_TEST_PER_CLASS and NUM_WORKERS=0.
"""
import os, gc, re, time, random, json, glob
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
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
EPOCHS = int(os.environ.get("EPOCHS", "10"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "4"))
BENCH_TEST_PER_CLASS = int(os.environ.get("BENCH_TEST_PER_CLASS", "0"))  # 0 = full test split
JOBS = [("A0", s) for s in range(42, 47)] + [("B", s) for s in range(42, 47)]
if os.environ.get("JOBS_ENV"):
    JOBS = [(j.split(":")[0], int(j.split(":")[1])) for j in os.environ["JOBS_ENV"].split(",")]
BS, LR, SIZE, LAM, SEED, PHASH_T, N_HOME = 8, 2e-5, 384, 0.5, 42, 10, 414
TIME_LIMIT_H = 11.0
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
os.makedirs(f"{OUT}/preds", exist_ok=True)
os.makedirs(f"{OUT}/ckpt", exist_ok=True)
T0 = time.time()


def log(s):
    print(s, flush=True)
    with open(f"{OUT}/report.txt", "a", encoding="utf8") as fh:
        fh.write(s + "\n")


def walk_find(pred):
    for root, dirs, files in os.walk(INPUT):
        r = pred(root.replace("\\", "/"), dirs, files)
        if r:
            return r
    raise FileNotFoundError


def phash(path):
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    d = dct(dct(np.asarray(im, dtype=np.float32), axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    v = 0
    for b in (d > np.median(d)).flatten():
        v = (v << 1) | int(b)
    return v


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_to(h, H):
    x = np.uint64(h) ^ H
    return POP8[x.view(np.uint8)].reshape(-1, 8).sum(1)


# ------------------------------------------------------------ 1. inputs
CSV = walk_find(lambda r, d, f: os.path.join(r, "benchmark_splits.csv") if "benchmark_splits.csv" in f else None)
CASIA_PARENT = walk_find(lambda r, d, f: r if "CASIA2" in d and os.path.isdir(os.path.join(r, "CASIA2", "Tp")) else None)
AI_DIR = walk_find(lambda r, d, f: r if r.endswith("/train/fake") else None)
IMD = walk_find(lambda r, d, f: r if "Authentic" in d and "img" in d else None)
log(f"csv: {CSV}\ncasia: {CASIA_PARENT}\nai: {AI_DIR}\nimd2020: {IMD}")

bm = pd.read_csv(CSV)
bm["file"] = [os.path.join(CASIA_PARENT, r) if r.startswith("CASIA2/") else os.path.join(AI_DIR, os.path.basename(r))
              for r in bm.rel_path]
H_bm = np.array([int(h, 16) for h in bm.phash_hex], dtype=np.uint64)

# ------------------------------------------------------------ 2. IMD2020-home set
rng = random.Random(SEED)
auth = sorted(glob.glob(f"{IMD}/Authentic/*"))
fakes = {}
for p in sorted(glob.glob(f"{IMD}/img/*")):
    if os.path.splitext(p)[1].lower() in IMG_EXT:
        fakes.setdefault(os.path.basename(p)[:5], []).append(p)
rows, auth_ids = [], set()
for p in auth:
    if os.path.splitext(p)[1].lower() not in IMG_EXT:
        continue
    i = os.path.basename(p)[:5]
    auth_ids.add(i)
    rows.append(dict(file=p, source="imd2020", cls="authentic", label=0, base=f"imd_{i}"))
# manipulated class: first the fakes whose original is in Authentic/ (grouped with it),
# then one fake from each of the other ids, at random, until the class has N_HOME images
matched = sorted(i for i in fakes if i in auth_ids)
others = sorted(i for i in fakes if i not in auth_ids)
rng.shuffle(others)
for i in (matched + others)[:N_HOME]:
    rows.append(dict(file=rng.choice(fakes[i]), source="imd2020", cls="spliced", label=2, base=f"imd_{i}"))
log(f"manipulated images: {min(len(matched), N_HOME)} paired with an original in Authentic/, "
    f"{max(0, min(N_HOME, len(matched) + len(others)) - len(matched))} from other ids")
bm_ai = set(os.path.basename(r) for r in bm.rel_path[bm.cls == "ai"])
ai_pool = sorted(f for f in os.listdir(AI_DIR) if os.path.splitext(f)[1].lower() in IMG_EXT and f not in bm_ai)
log(f"IMD2020 originals {len(auth)}, ids with a manipulated copy {len(fakes)}, AI pool outside benchmark {len(ai_pool)}")

# AI candidates in shuffled order; take 414 that are not near any benchmark image
cand = ai_pool[:]
random.Random(SEED).shuffle(cand)
home = pd.DataFrame(rows)
home["ph"] = [phash(p) for p in home.file]
drop_imd = np.array([hamming_to(h, H_bm).min() <= PHASH_T for h in home.ph])
log(f"IMD2020 images within pHash {PHASH_T} of a benchmark image (dropped): {int(drop_imd.sum())}")
home = home[~drop_imd]
ai_rows, near_ai = [], 0
for f in cand:
    if len(ai_rows) == N_HOME:
        break
    p = os.path.join(AI_DIR, f)
    try:
        h = phash(p)
    except Exception:
        continue
    if hamming_to(h, H_bm).min() <= PHASH_T:
        near_ai += 1
        continue
    ai_rows.append(dict(file=p, source="ai_pool", cls="ai", label=1, base=f"ai_{f}", ph=h))
log(f"AI candidates skipped as near a benchmark image: {near_ai}")
home = pd.concat([home, pd.DataFrame(ai_rows)], ignore_index=True)

# union-find over shared base id and pHash near-duplicates
par = list(range(len(home)))


def gf(i):
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


first = {}
for i, b in enumerate(home.base):
    if b in first:
        par[gf(i)] = gf(first[b])
    else:
        first[b] = i
H_home = np.array(home.ph.tolist(), dtype=np.uint64)
for i in range(len(home)):
    for j in np.nonzero(hamming_to(H_home[i], H_home) <= PHASH_T)[0]:
        if j > i:
            par[gf(i)] = gf(j)
home["group_id"] = [f"h{gf(i)}" for i in range(len(home))]
groups = sorted(home.group_id.unique())
random.Random(SEED).shuffle(groups)
n = len(groups)
gsplit = {g: ("train" if k < 0.70 * n else "val" if k < 0.85 * n else "test") for k, g in enumerate(groups)}
home["split"] = home.group_id.map(gsplit)
home["rel_path"] = [os.path.relpath(p, IMD if s == "imd2020" else AI_DIR).replace("\\", "/")
                    for p, s in zip(home.file, home.source)]
home["phash_hex"] = [f"{int(h):016x}" for h in home.ph]
home.drop(columns=["file", "ph"]).to_csv(f"{OUT}/home_splits.csv", index=False)
log("IMD2020-home composition:\n" + str(pd.crosstab(home.split, home.cls)))

bm_test = bm[bm.split == "test"].reset_index(drop=True)
if BENCH_TEST_PER_CLASS:
    bm_test = bm_test.groupby("label").head(BENCH_TEST_PER_CLASS).reset_index(drop=True)
assert bm_test.file.map(os.path.exists).all(), "missing CASIA benchmark test files"
log(f"CASIA benchmark test: {bm_test.cls.value_counts().to_dict()}")

# ------------------------------------------------------------ 3. models (as step 1)
SRM = torch.tensor([
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, -2, 4, -2, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0]],
], dtype=torch.float32) / 4.0
SRM = SRM.unsqueeze(1).repeat(1, 3, 1, 1)


def srm_residual(x):
    return F.conv2d(x, SRM.to(x.device, x.dtype), padding=2)


class DS(Dataset):
    def __init__(self, d, train):
        self.f, self.y = d["file"].tolist(), d["label"].tolist()
        aug = [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1, 0.1)] if train else []
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE))] + aug + [transforms.ToTensor()])
        self.n = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = Image.open(self.f[i]).convert("RGB")
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        raw = self.t(im)
        return self.n(raw), raw, self.y[i]


class ConfigB(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.rgb = timm.create_model("convnextv2_base", pretrained=PRETRAINED, num_classes=0)
        self.srm = timm.create_model("convnextv2_nano", pretrained=PRETRAINED, num_classes=0, in_chans=3)
        self.fuse = nn.Sequential(nn.Linear(self.rgb.num_features + self.srm.num_features, 384),
                                  nn.LayerNorm(384), nn.GELU())
        self.head = nn.Linear(384, k)

    def forward(self, rgb, raw):
        return self.head(self.fuse(torch.cat([self.rgb(rgb), self.srm(srm_residual(raw))], 1)))


class ConfigA0(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.rgb = timm.create_model("convnextv2_base", pretrained=PRETRAINED, num_classes=0)
        self.head1 = nn.Linear(self.rgb.num_features, 512)
        self.head2 = nn.Linear(512, k)
        self.drop = nn.Dropout(0.4)

    def forward(self, rgb, raw):
        return self.head2(self.drop(F.gelu(self.head1(self.drop(self.rgb(rgb))))))


def loss_fn(kind, logits, y):
    ce = F.cross_entropy(logits, y)
    if kind != "B":
        return ce
    p = F.softmax(logits.float(), 1)
    pen = ((y == 0).float() * p[:, 2] + (y == 2).float() * p[:, 0]).mean()
    return ce + LAM * pen


@torch.no_grad()
def predict(model, dl, tta=False):
    model.eval()
    out = []
    for rgb, raw, _ in dl:
        rgb, raw = rgb.to(DEVICE), raw.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=AMP):
            lo = model(rgb, raw).float()
            if tta:
                lo = (lo + model(rgb.flip(3), raw.flip(3)).float()) / 2
        out.append(F.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


def ece_top(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metrics(y, p):
    yp = p.argmax(1)
    cm = confusion_matrix(y, yp, labels=[0, 1, 2])
    rec = {n: float(cm[k, k] / max(cm[k].sum(), 1)) for k, n in enumerate(["auth", "ai", "spl"])}
    m = (y == 0) | (y == 2)
    pm = p[m, 2] / (p[m, 0] + p[m, 2] + 1e-9)
    yb = (y[m] == 2).astype(int)
    ybp = (pm >= 0.5).astype(int)
    return dict(acc=float((yp == y).mean()), f1=float(f1_score(y, yp, average="macro")),
                e12=int(cm[0, 2] + cm[2, 0]), recall=rec, ece=ece_top(y, p), cm=cm.tolist(),
                auth_vs_spl=dict(acc=float((ybp == yb).mean()), f1=float(f1_score(yb, ybp, average="macro")),
                                 auc=float(roc_auc_score(yb, pm)) if len(set(yb)) == 2 else None))


def loader(d, train, g=None):
    return DataLoader(DS(d, train), BS if train else 32, shuffle=train, num_workers=NUM_WORKERS,
                      drop_last=train, generator=g, pin_memory=AMP)


def run(kind, seed, smoke=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if AMP:
        torch.cuda.manual_seed_all(seed)
    g = torch.Generator(); g.manual_seed(seed)
    tr, va, te = (home[home.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    bt = bm_test
    if smoke:
        tr, va, te, bt = (x.groupby("label").head(8).reset_index(drop=True) for x in (tr, va, te, bm_test))
    tl, vl = loader(tr, True, g), loader(va, False)
    model = (ConfigB() if kind == "B" else ConfigA0()).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, EPOCHS * len(tl)))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    best, best_state, hist, t_run = -1, None, [], time.time()
    for ep in range(1 if smoke else EPOCHS):
        model.train()
        for rgb, raw, y in tl:
            rgb, raw, y = rgb.to(DEVICE), raw.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=AMP):
                loss = loss_fn(kind, model(rgb, raw), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        f1 = f1_score(va.label, predict(model, vl).argmax(1), average="macro")
        hist.append(dict(epoch=ep + 1, val_f1=f1, minutes=(time.time() - t_run) / 60))
        log(f"[{kind} s{seed}{' smoke' if smoke else ''}] epoch {ep+1} val macro-F1 {f1:.4f}  "
            f"{(time.time()-t_run)/60:.1f} min")
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    sfx = "_smoke" if smoke else ""
    if not smoke:
        torch.save({k: v.half() for k, v in best_state.items()}, f"{OUT}/ckpt/rev_{kind}_s{seed}.pt")
    rec = dict(model=kind, seed=seed, best_val_f1=best, n_train=len(tr), n_val=len(va), history=hist)
    for name, d in [("home", te), ("casia", bt)]:
        dl = loader(d, False)
        y = d.label.values
        for tag, tta in [("plain", False), ("tta", True)]:
            p = predict(model, dl, tta)
            pd.DataFrame(dict(rel_path=d.rel_path, cls=d.cls, label=y, p_auth=p[:, 0], p_ai=p[:, 1],
                              p_spl=p[:, 2])).to_csv(f"{OUT}/preds/{name}_{kind}_s{seed}_{tag}{sfx}.csv", index=False)
            rec[f"{name}_{tag}"] = metrics(y, p)
    rec["minutes"] = (time.time() - t_run) / 60
    with open(f"{OUT}/results{sfx}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    for name in ("home", "casia"):
        r = rec[f"{name}_tta"]
        log(f"[{kind} s{seed}{' smoke' if smoke else ''}] {name.upper()} TTA acc {r['acc']:.4f} f1 {r['f1']:.4f} "
            f"auth-vs-spl acc {r['auth_vs_spl']['acc']:.4f} auc {r['auth_vs_spl']['auc']} cm {r['cm']}")
    del model, opt; gc.collect()
    if AMP:
        torch.cuda.empty_cache()
    return rec["minutes"]


for kind in sorted({k for k, _ in JOBS}):
    run(kind, 0, smoke=True)
    log(f"smoke test {kind} OK")

last = 0
for kind, seed in JOBS:
    elapsed_h = (time.time() - T0) / 3600
    if elapsed_h + 1.15 * last / 60 > TIME_LIMIT_H:
        log(f"skip {kind} s{seed}: not enough time left ({elapsed_h:.1f} h used)")
        continue
    last = run(kind, seed)
log("ALL DONE")
