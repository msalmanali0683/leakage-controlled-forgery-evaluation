"""Step 10: permuted-label and patch-shuffle controls on the clean benchmark.

An earlier version of the paper ran both controls on the old (leaky) CASIA archive, single
seed. This script reruns them on the clean benchmark of step 0 with the step 1
models and recipe.

1. Patch shuffle (evaluation only, no training)
   The step 1 checkpoints (A0 and B, seeds 42-46) are evaluated on the CASIA
   test split after the 384x384 input is cut into an n x n grid of patches and
   the patches are put back in random order (fixed per image, same order for
   the flipped TTA copy). n = 4, 8 (the grid of the earlier version) and 16.
   The unshuffled condition is evaluated too, as a check against step 1.
   Shuffling keeps local statistics (texture, noise, compression blocks
   inside each patch) and destroys global structure (splice boundaries,
   object layout).

2. Permuted labels (training)
   A0 and B are retrained with the step 1 recipe (384x384, batch 8, AdamW
   lr 2e-5 wd 1e-2, cosine, 10 epochs, AMP, hflip + ColorJitter(0.1); B with
   pair-penalty lambda 0.5) but the TRAINING labels are randomly permuted
   (class counts kept). The model of the last epoch is tested on the real
   test labels; selecting an epoch by validation F1 would let the real
   validation labels leak into the choice. Expected result: chance level.
   Default: seed 42 for both models, one per GPU, at the same time.

Two T4 GPUs: work is split over sub-processes, one per GPU.
Outputs: results.jsonl, train_results.jsonl, summary.csv, eval_report.txt,
preds/<model>_<labels>_s<seed>_<cond>.csv.
Local test: INPUT_ROOT, OUT_DIR, N_LIMIT, EPOCHS, SHUFFLE_SEEDS, PERM_SEEDS,
PERM_MODELS, GRIDS, BACKBONE, SRM_BACKBONE, PRETRAINED, NUM_WORKERS.
"""
import os, sys, gc, glob, json, random, re, subprocess, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
N_LIMIT = int(os.environ.get("N_LIMIT", "0"))
EPOCHS = int(os.environ.get("EPOCHS", "10"))
SHUFFLE_SEEDS = [int(s) for s in os.environ.get("SHUFFLE_SEEDS", "42,43,44,45,46").split(",") if s]
PERM_SEEDS = [int(s) for s in os.environ.get("PERM_SEEDS", "42").split(",") if s]
PERM_MODELS = [m for m in os.environ.get("PERM_MODELS", "B,A0").split(",") if m]
GRIDS = [int(g) for g in os.environ.get("GRIDS", "4,8,16").split(",") if g]
BACKBONE = os.environ.get("BACKBONE", "convnextv2_base")
SRM_BACKBONE = os.environ.get("SRM_BACKBONE", "convnextv2_nano")
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
NW = int(os.environ.get("NUM_WORKERS", "3"))
BS, LR, SIZE, LAM = 8, 2e-5, 384, 0.5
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
    bm = pd.read_csv(csv)
    bm["file"] = [os.path.join(casia, r) if r.startswith("CASIA2/") else os.path.join(ai, os.path.basename(r))
                  for r in bm.rel_path]
    tr, va, te = (bm[bm.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    if N_LIMIT:
        tr, va, te = (x.groupby("cls", group_keys=False).head(N_LIMIT).reset_index(drop=True) for x in (tr, va, te))
    return dict(csv=csv, casia=casia, ai=ai), tr, va, te


def shuffle_patches(x, n, rng):
    """x: C x H x W tensor; cut into an n x n grid and reorder the patches."""
    c, h, w = x.shape
    ph, pw = h // n, w // n
    p = x.reshape(c, n, ph, n, pw).permute(1, 3, 0, 2, 4).reshape(n * n, c, ph, pw)
    p = p[torch.from_numpy(rng.permutation(n * n))]
    return p.reshape(n, n, c, ph, pw).permute(2, 0, 3, 1, 4).reshape(c, h, w)


NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class DS(Dataset):
    """Returns (normalised RGB, raw RGB in [0, 1], label), as in step 1."""

    def __init__(self, d, train=False, labels=None, grid=0):
        self.f = d["file"].tolist()
        self.y = list(d["label"]) if labels is None else list(labels)
        self.grid = grid
        aug = [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1, 0.1)] if train else []
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE))] + aug + [transforms.ToTensor()])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = Image.open(self.f[i]).convert("RGB")
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        raw = self.t(im)
        if self.grid:
            raw = shuffle_patches(raw, self.grid, np.random.default_rng(100003 * self.grid + i))
        return NORM(raw), raw, int(self.y[i])


# ------------------------------------------------------------ models (as in step 1)
SRM = torch.tensor([
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, -2, 4, -2, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0]],
], dtype=torch.float32) / 4.0
SRM = SRM.unsqueeze(1).repeat(1, 3, 1, 1)


def srm_residual(x):
    return F.conv2d(x, SRM.to(x.device, x.dtype), padding=2)


class ConfigB(nn.Module):
    def __init__(self, pretrained, k=3):
        super().__init__()
        self.rgb = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.srm = timm.create_model(SRM_BACKBONE, pretrained=pretrained, num_classes=0, in_chans=3)
        self.fuse = nn.Sequential(nn.Linear(self.rgb.num_features + self.srm.num_features, 384),
                                  nn.LayerNorm(384), nn.GELU())
        self.head = nn.Linear(384, k)

    def forward(self, rgb, raw):
        return self.head(self.fuse(torch.cat([self.rgb(rgb), self.srm(srm_residual(raw))], 1)))


class ConfigA0(nn.Module):
    def __init__(self, pretrained, k=3):
        super().__init__()
        self.rgb = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.head1 = nn.Linear(self.rgb.num_features, 512)
        self.head2 = nn.Linear(512, k)
        self.drop = nn.Dropout(0.4)

    def forward(self, rgb, raw):
        return self.head2(self.drop(F.gelu(self.head1(self.drop(self.rgb(rgb))))))


def build(kind, pretrained):
    return (ConfigB if kind == "B" else ConfigA0)(pretrained)


def load_model(kind, path):
    m = build(kind, pretrained=False)
    m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    return m.to(DEVICE)


def loss_fn(kind, logits, y):
    ce = F.cross_entropy(logits, y)
    if kind != "B":
        return ce
    p = F.softmax(logits.float(), 1)
    return ce + LAM * ((y == 0).float() * p[:, 2] + (y == 2).float() * p[:, 0]).mean()


def loader(ds, bs, shuffle=False, g=None, drop_last=False):
    return DataLoader(ds, bs, shuffle=shuffle, generator=g, drop_last=drop_last, num_workers=NW,
                      pin_memory=DEVICE.type == "cuda", persistent_workers=NW > 0)


@torch.no_grad()
def predict(model, dl, tta=True):
    model.eval()
    out = []
    for rgb, raw, _ in dl:
        rgb, raw = rgb.to(DEVICE), raw.to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            lo = model(rgb, raw).float()
            if tta:
                lo = (lo + model(rgb.flip(3), raw.flip(3)).float()) / 2
        out.append(F.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------ permuted-label training
def train_permuted(kind, seed, tr, va, epochs, smoke=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    g = torch.Generator(); g.manual_seed(seed)
    perm_labels = np.random.default_rng(seed).permutation(tr.label.values)
    kept = float((perm_labels == tr.label.values).mean())
    tl = loader(DS(tr, train=True, labels=perm_labels), BS, shuffle=True, g=g, drop_last=True)
    vl = loader(DS(va), 32)
    model = build(kind, PRETRAINED).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tl))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    hist, t = [], time.time()
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for rgb, raw, y in tl:
            rgb, raw, y = rgb.to(DEVICE), raw.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = loss_fn(kind, model(rgb, raw), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item(); nb += 1
        f1 = f1_score(va.label, predict(model, vl, tta=False).argmax(1), average="macro")
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(nb, 1), val_f1_real=float(f1),
                         minutes=(time.time() - t) / 60))
        log(f"[{kind}perm s{seed}] epoch {ep + 1} train loss {tot / max(nb, 1):.4f} | val macro-F1 (real labels) "
            f"{f1:.4f}  {(time.time() - t) / 60:.0f} min")
    path = f"{OUT}/ckpt/{kind}perm_s{seed}{'_smoke' if smoke else ''}.pt"
    torch.save({k: v.detach().cpu().half() for k, v in model.state_dict().items()}, path)
    if not smoke:
        with open(f"{OUT}/train_results.jsonl", "a") as fh:
            fh.write(json.dumps(dict(model=kind, labels="permuted", seed=seed, labels_unchanged_share=kept,
                                     minutes=(time.time() - t) / 60, history=hist)) + "\n")
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return path


# ------------------------------------------------------------ evaluation
def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def metrics(df, p):
    arg, y = p.argmax(1), df.label.values
    cm = confusion_matrix(y, arg, labels=[0, 1, 2])
    r = dict(acc3=float((arg == y).mean()), f1_3=float(f1_score(y, arg, average="macro")),
             e12=int(cm[0, 2] + cm[2, 0]), cm3=cm.tolist())
    for k, c in enumerate(["auth", "ai", "spl"]):
        r[f"recall_{c}"] = float((arg[y == k] == k).mean()) if (y == k).any() else float("nan")
    m = np.isin(y, [0, 2])
    pm = p[:, 2] / (p[:, 0] + p[:, 2] + 1e-9)
    r["as_auc"] = safe_auc((y[m] == 2).astype(int), pm[m])
    r["pred_share"] = [float((arg == k).mean()) for k in range(3)]
    return r


def cond_name(grid):
    return f"shuffle{grid}" if grid else "original"


def evaluate(jobs, te):
    """jobs: list of [kind, labels, seed, ckpt_path, [grids]]."""
    for kind, labels, seed, path, grids in jobs:
        model = load_model(kind, path)
        for grid in grids:
            cond = cond_name(grid)
            p = predict(model, loader(DS(te, grid=grid), 32))
            pd.DataFrame(dict(rel_path=te.rel_path, cls=te.cls, label=te.label,
                              p_auth=p[:, 0], p_ai=p[:, 1], p_spl=p[:, 2])
                         ).to_csv(f"{OUT}/preds/{kind}_{labels}_s{seed}_{cond}.csv", index=False)
            r = dict(model=kind, labels=labels, seed=seed, cond=cond, **metrics(te, p))
            with open(f"{OUT}/results.jsonl", "a") as fh:
                fh.write(json.dumps(r) + "\n")
            log(f"[{kind} {labels} s{seed}] {cond:9s} acc3 {r['acc3']:.4f} f1 {r['f1_3']:.4f} auc(auth-spl) "
                f"{r['as_auc']:.4f} | recall auth {r['recall_auth']:.3f} ai {r['recall_ai']:.3f} spl "
                f"{r['recall_spl']:.3f} | E12 {r['e12']}  ({(time.time() - T0) / 60:.0f} min)")
        del model
        gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------ sub-process plumbing
def worker():
    mode, arg = sys.argv[1], sys.argv[2]
    _, tr, va, te = load_data()
    if mode == "train":
        kind, seed = arg.split(":")
        train_permuted(kind, int(seed), tr, va, EPOCHS)
    else:
        evaluate(json.loads(arg), te)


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


def shards(jobs, k):
    jobs = sorted(jobs, key=lambda j: (j[0] != "B", -len(j[4])))
    return [jobs[i::k] for i in range(k) if jobs[i::k]]


def find_ckpt(kind, seed):
    hits = [p for p in glob.glob(f"{INPUT}/**/{kind}_s{seed}.pt", recursive=True)]
    return hits[0] if hits else None


def main():
    paths, tr, va, te = load_data()
    log("\n".join(f"{k}: {v}" for k, v in paths.items()))
    missing = [f for f in pd.concat([tr.file, va.file, te.file]) if not os.path.exists(f)]
    assert not missing, f"{len(missing)} files not found, e.g. {missing[:3]}"
    log(f"train {tr.cls.value_counts().to_dict()}, val {va.cls.value_counts().to_dict()}, "
        f"test {te.cls.value_counts().to_dict()}")
    n_gpu = torch.cuda.device_count()
    k = max(n_gpu, 1)
    log(f"GPUs {n_gpu}, backbones {BACKBONE} / {SRM_BACKBONE}, epochs {EPOCHS}, grids {GRIDS}, "
        f"shuffle seeds {SHUFFLE_SEEDS}, permuted-label runs {PERM_MODELS} x {PERM_SEEDS}")

    ck = {(m, s): find_ckpt(m, s) for m in ["A0", "B"] for s in SHUFFLE_SEEDS}
    absent = [key for key, v in ck.items() if v is None]
    log(f"step 1 checkpoints found: {len(ck) - len(absent)} of {len(ck)}" + (f", missing {absent}" if absent else ""))

    # smoke test in this process: downloads pretrained weights once, catches crashes early
    sm_tr = tr.groupby("cls").head(8).reset_index(drop=True)
    sm_va = va.groupby("cls").head(4).reset_index(drop=True)
    sm_te = te.groupby("cls").head(4).reset_index(drop=True)
    for kind in sorted(set(PERM_MODELS) | {"B"}):
        p = train_permuted(kind, 0, sm_tr, sm_va, 1, smoke=True)
        evaluate([[kind, "smoke", 0, p, [0, GRIDS[0] if GRIDS else 0]]], sm_te)
        os.remove(p)
    for f in glob.glob(f"{OUT}/preds/*_smoke_*"):
        os.remove(f)
    with open(f"{OUT}/results.jsonl", "w"):
        pass
    log(f"smoke test OK ({(time.time() - T0) / 60:.1f} min)")

    # 1. patch shuffle on the step 1 checkpoints (fast, so it runs first)
    grids = [0] + GRIDS
    jobs = [[m, "real", s, v, grids] for (m, s), v in ck.items() if v]
    if jobs:
        run_parallel([["eval", json.dumps(sh)] for sh in shards(jobs, k)], n_gpu)
    log(f"patch-shuffle evaluation done ({(time.time() - T0) / 60:.0f} min)")

    # 2. permuted-label training, one run per GPU at a time
    runs = [f"{m}:{s}" for s in PERM_SEEDS for m in PERM_MODELS]
    run_parallel([["train", r] for r in runs], n_gpu)
    log(f"permuted-label training done ({(time.time() - T0) / 60:.0f} min)")
    jobs = [[m, "permuted", int(s), f"{OUT}/ckpt/{m}perm_s{s}.pt", sorted({0, 8 if 8 in GRIDS else 0})]
            for m, s in (r.split(":") for r in runs)]
    if jobs:
        run_parallel([["eval", json.dumps(sh)] for sh in shards(jobs, k)], n_gpu)

    # summary
    res = pd.DataFrame(map(json.loads, open(f"{OUT}/results.jsonl")))
    flat = res.drop(columns=["cm3", "pred_share"], errors="ignore")
    num = [c for c in flat.columns if c not in ("model", "labels", "seed", "cond")]
    summ = flat.groupby(["model", "labels", "cond"], sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.insert(0, "n_seeds", flat.groupby(["model", "labels", "cond"], sort=False).size().values)
    summ = summ.reset_index()
    summ.to_csv(f"{OUT}/summary.csv", index=False)
    keep = ["acc3", "f1_3", "as_auc", "recall_auth", "recall_ai", "recall_spl", "e12"]
    log("\n== mean over seeds ==\n" + summ[["model", "labels", "cond", "n_seeds"] + [f"{c}_mean" for c in keep]]
        .round(4).to_string(index=False))
    for kind in ["A0", "B"]:
        base = flat[(flat.model == kind) & (flat.labels == "real") & (flat.cond == "original")].set_index("seed").acc3
        for g in GRIDS:
            sh = flat[(flat.model == kind) & (flat.labels == "real") & (flat.cond == f"shuffle{g}")].set_index("seed").acc3
            d = (base - sh).dropna() * 100
            if len(d):
                log(f"{kind}: accuracy drop original -> shuffle{g}: {d.mean():.2f} +- "
                    f"{d.std(ddof=1) if len(d) > 1 else 0:.2f} points over {len(d)} seeds")
    log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        worker()
    else:
        main()
