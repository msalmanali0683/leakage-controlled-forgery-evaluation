"""Step 9: does cue-randomising augmentation remove the shortcut?

A0 (ConvNeXt-V2-base RGB + MLP head) is retrained with exactly the step 1
recipe (384x384, batch 8, AdamW lr 2e-5 wd 1e-2, cosine, 10 epochs, AMP,
hflip + ColorJitter(0.1), best epoch by validation macro-F1, same clean split)
plus one change: every TRAINING image has its format and size cues randomised
before the usual 384x384 resize:
  * with p = 0.5, rescale so the short side is log-uniform in [256, 1024]
    (aspect kept, filter chosen at random: bilinear / bicubic / Lanczos)
  * with p = 0.5, then re-encode as JPEG with quality uniform in [50, 100]
Validation images are not changed.

Evaluation (hflip-TTA), new models "A0aug" and, for the new conditions, the
step 1 "A0" checkpoints of the same seeds:
  test sets   CASIA benchmark test split; step 2 IMD2020 sample
  conditions  the six step 4-5 conditions, plus two held-out ones that use a
              codec never seen in training: webp80, casia_size_webp80
The step 4-5 conditions overlap with the augmentation (JPEG, resizing), so the
fair tests are IMD2020 (other dataset) and the WebP conditions (other codec).
A0 on the six step 4-5 conditions is already in the step 4-5 output (same
checkpoints, deterministic), so it is not repeated here.

Two T4 GPUs: two seeds train at the same time, one per GPU (sub-processes).
Outputs: train_results.jsonl, results.jsonl, summary.csv, eval_report.txt,
preds/<set>_<model>_s<seed>_<cond>.csv, ckpt/A0aug_s<seed>.pt (fp16).
Local test: INPUT_ROOT, OUT_DIR, N_LIMIT, EPOCHS, SEEDS, CONDITIONS,
BACKBONE, PRETRAINED, NUM_WORKERS.
"""
import os, io, sys, gc, glob, json, math, random, re, subprocess, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from PIL import Image, ImageFile, features

ImageFile.LOAD_TRUNCATED_IMAGES = True
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
N_LIMIT = int(os.environ.get("N_LIMIT", "0"))
EPOCHS = int(os.environ.get("EPOCHS", "10"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45").split(",")]
OLD_CONDS = ["original", "jpeg95", "jpeg75", "jpeg50", "casia_size", "casia_size_jpeg75"]
NEW_CONDS = ["webp80", "casia_size_webp80"]
CONDS = [c for c in os.environ.get("CONDITIONS", ",".join(OLD_CONDS + NEW_CONDS)).split(",") if c]
BACKBONE = os.environ.get("BACKBONE", "convnextv2_base")
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
NW = int(os.environ.get("NUM_WORKERS", "3"))
BS, LR, SIZE = 8, 2e-5, 384
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAG = os.environ.get("WORKER_TAG", "main")
T0 = time.time()
os.makedirs(f"{OUT}/preds", exist_ok=True)
os.makedirs(f"{OUT}/ckpt", exist_ok=True)


def log(s):
    s = f"[{TAG}] {s}"
    print(s, flush=True)
    with open(f"{OUT}/eval_report.txt", "a", encoding="utf8") as fh:
        fh.write(s + "\n")


def walk_find(pred):
    for root, dirs, files in os.walk(INPUT):
        r = pred(root.replace("\\", "/"), dirs, files)
        if r:
            return r
    raise FileNotFoundError


# ------------------------------------------------------------ data
def load_data():
    csv = walk_find(lambda r, d, f: os.path.join(r, "benchmark_splits.csv") if "benchmark_splits.csv" in f else None)
    casia = walk_find(lambda r, d, f: r if "CASIA2" in d and os.path.isdir(os.path.join(r, "CASIA2", "Tp")) else None)
    ai = walk_find(lambda r, d, f: r if r.endswith("/train/fake") else None)
    imd_dir = walk_find(lambda r, d, f: r if "Authentic" in d and "img" in d else None)
    imd_csv = walk_find(lambda r, d, f: os.path.join(r, "imd2020_sample.csv") if "imd2020_sample.csv" in f else None)
    bm = pd.read_csv(csv)
    bm["file"] = [os.path.join(casia, r) if r.startswith("CASIA2/") else os.path.join(ai, os.path.basename(r))
                  for r in bm.rel_path]
    tr, va, te = (bm[bm.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    imd = pd.read_csv(imd_csv)
    imd["file"] = [os.path.join(imd_dir, r) for r in imd.rel_path]
    imd["cls"] = np.where(imd.label == 0, "authentic", "manipulated")
    if N_LIMIT:
        tr, va, te, imd = (x.groupby("cls", group_keys=False).head(N_LIMIT).reset_index(drop=True)
                           for x in (tr, va, te, imd))
    return dict(csv=csv, casia=casia, ai=ai, imd_dir=imd_dir, imd_csv=imd_csv), tr, va, te, imd


# ------------------------------------------------------------ image processing
def encode(im, fmt, q):
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def casia_size(im):
    w, h = im.size
    return im.resize((384, 256) if w >= h else (256, 384), Image.BICUBIC)


def apply_cond(im, cond):
    if cond == "original":
        return im
    if cond.startswith("jpeg"):
        return encode(im, "JPEG", int(cond[4:]))
    if cond.startswith("webp"):
        return encode(im, "WEBP", int(cond[4:]))
    if cond == "casia_size":
        return casia_size(im)
    if cond == "casia_size_jpeg75":
        return encode(casia_size(im), "JPEG", 75)
    if cond == "casia_size_webp80":
        return encode(casia_size(im), "WEBP", 80)
    raise ValueError(cond)


FILTERS = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS]


def cue_aug(im):
    """Randomise the size and compression cues of a training image."""
    if random.random() < 0.5:
        w, h = im.size
        s = math.exp(random.uniform(math.log(256), math.log(1024))) / min(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), random.choice(FILTERS))
    if random.random() < 0.5:
        im = encode(im, "JPEG", random.randint(50, 100))
    return im


NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class TrainDS(Dataset):
    def __init__(self, d, train, aug):
        self.f, self.y, self.aug = d["file"].tolist(), d["label"].tolist(), aug
        extra = [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1, 0.1)] if train else []
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE))] + extra + [transforms.ToTensor()])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = Image.open(self.f[i]).convert("RGB")
            if self.aug:
                im = cue_aug(im)
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        return NORM(self.t(im)), self.y[i]


class CondDS(Dataset):
    def __init__(self, files, cond):
        self.f, self.cond = files, cond
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor()])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = apply_cond(Image.open(self.f[i]).convert("RGB"), self.cond)
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        return NORM(self.t(im)), 0


# ------------------------------------------------------------ model (same as step 1 A0)
class ConfigA0(nn.Module):
    def __init__(self, pretrained, k=3):
        super().__init__()
        self.rgb = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.head1 = nn.Linear(self.rgb.num_features, 512)
        self.head2 = nn.Linear(512, k)
        self.drop = nn.Dropout(0.4)

    def forward(self, x):
        return self.head2(self.drop(F.gelu(self.head1(self.drop(self.rgb(x))))))


def load_model(path):
    m = ConfigA0(pretrained=False)
    m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    return m.to(DEVICE)


@torch.no_grad()
def predict(model, dl, tta=True):
    model.eval()
    out = []
    for x, _ in dl:
        x = x.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            lo = model(x).float()
            if tta:
                lo = (lo + model(x.flip(3)).float()) / 2
        out.append(F.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


def loader(ds, bs, shuffle=False, g=None, drop_last=False):
    return DataLoader(ds, bs, shuffle=shuffle, generator=g, drop_last=drop_last, num_workers=NW,
                      pin_memory=DEVICE.type == "cuda", persistent_workers=NW > 0)


# ------------------------------------------------------------ training (one seed per process)
def train(seed, tr, va, epochs, tag="A0aug", smoke=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    g = torch.Generator(); g.manual_seed(seed)
    tl = loader(TrainDS(tr, True, aug=True), BS, shuffle=True, g=g, drop_last=True)
    vl = loader(TrainDS(va, False, aug=False), 32)
    model = ConfigA0(pretrained=PRETRAINED).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tl))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    best, best_state, hist, t = -1.0, None, [], time.time()
    for ep in range(epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        f1 = f1_score(va.label, predict(model, vl, tta=False).argmax(1), average="macro")
        hist.append(dict(epoch=ep + 1, val_f1=float(f1), minutes=(time.time() - t) / 60))
        log(f"[{tag} s{seed}] epoch {ep + 1} val macro-F1 {f1:.4f}  {(time.time() - t) / 60:.0f} min")
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    path = f"{OUT}/ckpt/{tag}_s{seed}{'_smoke' if smoke else ''}.pt"
    torch.save({k: v.half() for k, v in best_state.items()}, path)
    if not smoke:
        with open(f"{OUT}/train_results.jsonl", "a") as fh:
            fh.write(json.dumps(dict(model=tag, seed=seed, best_val_f1=float(best),
                                     minutes=(time.time() - t) / 60, history=hist)) + "\n")
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return path


# ------------------------------------------------------------ metrics (as in steps 4-5)
def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def metrics(name, df, p):
    arg, y = p.argmax(1), df.label.values
    pm = p[:, 2] / (p[:, 0] + p[:, 2] + 1e-9)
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
        for e in [".tif", ".jpg"]:
            s = (y == 2) & (df.ext.values == e)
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


def evaluate(jobs, sets):
    """jobs: list of (model_tag, seed, ckpt_path, [conditions])."""
    for tag, seed, path, conds in jobs:
        model = load_model(path)
        for cond in conds:
            for name, df in sets.items():
                p = predict(model, loader(CondDS(df.file.tolist(), cond), 32))
                pd.DataFrame(dict(rel_path=df.rel_path, cls=df.cls, label=df.label, ext=df.ext,
                                  p_auth=p[:, 0], p_ai=p[:, 1], p_spl=p[:, 2])
                             ).to_csv(f"{OUT}/preds/{name}_{tag}_s{seed}_{cond}.csv", index=False)
                r = dict(model=tag, seed=seed, cond=cond, set=name, **metrics(name, df, p))
                with open(f"{OUT}/results.jsonl", "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                if name == "casia":
                    log(f"[{tag} s{seed}] {cond:18s} casia acc3 {r['acc3']:.4f} auc {r['as_auc']:.4f} | recall auth "
                        f"{r['recall_auth']:.3f} ai {r['recall_ai']:.3f} spl {r['recall_spl']:.3f} | auth->ai "
                        f"{r['auth_to_ai']:.3f}  ({(time.time() - T0) / 60:.0f} min)")
                else:
                    log(f"[{tag} s{seed}] {cond:18s} imd   acc {r['as_acc']:.4f} auc {r['as_auc']:.4f} "
                        f"m2 auc {r['m2_auc']:.4f} | auth->ai {r['auth_to_ai']:.3f}")
        del model
        gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------ worker entry points
def worker():
    mode, arg = sys.argv[1], sys.argv[2]
    _, tr, va, te, imd = load_data()
    if mode == "train":
        train(int(arg), tr, va, EPOCHS)
    else:
        evaluate(json.loads(arg), {"casia": te, "imd": imd})


def run_parallel(argsets, n_gpu):
    """Run worker sub-processes, at most one per GPU at a time."""
    queue, running = list(argsets), []
    while queue or running:
        free = [g for g in range(max(n_gpu, 1)) if g not in [r[0] for r in running]]
        while queue and free:
            g = free.pop(0)
            a = queue.pop(0)
            env = dict(os.environ, WORKER_TAG=f"gpu{g}")
            if n_gpu:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
            running.append((g, a, subprocess.Popen([sys.executable, os.path.abspath(__file__)] + a, env=env)))
        time.sleep(5)
        for item in list(running):
            if item[2].poll() is not None:
                running.remove(item)
                if item[2].returncode != 0:
                    raise RuntimeError(f"worker {item[1][:2]} failed with code {item[2].returncode}")


def main():
    paths, tr, va, te, imd = load_data()
    log("\n".join(f"{k}: {v}" for k, v in paths.items()))
    missing = [f for f in pd.concat([tr.file, va.file, te.file, imd.file]) if not os.path.exists(f)]
    assert not missing, f"{len(missing)} files not found, e.g. {missing[:3]}"
    log(f"train {tr.cls.value_counts().to_dict()}, val {va.cls.value_counts().to_dict()}, "
        f"test {te.cls.value_counts().to_dict()}, imd {imd.cls.value_counts().to_dict()}")
    conds = list(CONDS)
    if not features.check("webp"):
        conds = [c for c in conds if "webp" not in c]
        log("WARNING: Pillow has no WebP support, WebP conditions dropped")
    n_gpu = torch.cuda.device_count()
    log(f"GPUs {n_gpu}, backbone {BACKBONE}, epochs {EPOCHS}, seeds {SEEDS}, conditions {conds}")
    base = {int(re.search(r"_s(\d+)\.pt$", p).group(1)): p
            for p in glob.glob(f"{INPUT}/**/A0_s*.pt", recursive=True) if re.search(r"A0_s\d+\.pt$", p)}
    log(f"step 1 A0 checkpoints found for seeds {sorted(base)}")

    # smoke test in this process: downloads the pretrained weights once, catches crashes early
    sm = tr.groupby("cls").head(8).reset_index(drop=True)
    p = train(0, sm, va.groupby("cls").head(4).reset_index(drop=True), 1, smoke=True)
    evaluate([("A0aug_smoke", 0, p, conds[-1:])], {"casia": te.head(16), "imd": imd.head(16)})
    os.remove(p)
    for f in glob.glob(f"{OUT}/preds/*_A0aug_smoke_*"):
        os.remove(f)
    with open(f"{OUT}/results.jsonl", "w"):
        pass
    log(f"smoke test OK ({(time.time() - T0) / 60:.1f} min)")

    run_parallel([["train", str(s)] for s in SEEDS], n_gpu)
    log(f"training done ({(time.time() - T0) / 60:.0f} min)")

    jobs = [("A0aug", s, f"{OUT}/ckpt/A0aug_s{s}.pt", conds) for s in SEEDS]
    base_conds = [c for c in conds if c in NEW_CONDS + ["original"]]
    jobs += [("A0", s, base[s], base_conds) for s in SEEDS if s in base and base_conds]
    jobs.sort(key=lambda j: -len(j[3]))
    k = max(n_gpu, 1)
    shards = [jobs[i::k] for i in range(k)]
    run_parallel([["eval", json.dumps(sh)] for sh in shards if sh], n_gpu)

    res = pd.DataFrame(map(json.loads, open(f"{OUT}/results.jsonl"))).drop(columns=["cm3"], errors="ignore")
    num = [c for c in res.columns if c not in ("model", "seed", "cond", "set")]
    summ = res.groupby(["set", "model", "cond"], sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(f"{OUT}/summary.csv", index=False)
    for name in ["casia", "imd"]:
        keep = ["acc3", "f1_3", "as_auc", "recall_auth", "recall_ai", "recall_spl", "auth_to_ai"] \
            if name == "casia" else ["as_acc", "as_auc", "m2_auc", "auth_to_ai", "manip_to_ai"]
        tb = summ[summ.set == name][["model", "cond"] + [f"{c}_mean" for c in keep]]
        log(f"\n== {name}: mean over seeds ==\n" + tb.round(4).to_string(index=False))
    log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        worker()
    else:
        main()
