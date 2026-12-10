"""Step 7: published forgery detectors under the same protocol.

Two image-level detectors from the literature are re-implemented, trained from
scratch on the clean CASIA benchmark of step 0 (same train / val / test split as
step 1, three classes: authentic, AI-generated, spliced), and then put through
the same checks as A0 and B:
  * in-distribution test (CASIA benchmark test split)
  * forward transfer (the step 2 IMD2020 sample)
  * format and resolution shortcut conditions of steps 4-5
Pretrained weights of CAT-Net, MVSS-Net or TruFor are not used: they were
trained on CASIA v2 (TruFor also on IMD2020), so they would see test images.

ELA   Error-level-analysis CNN after Ali et al. (2022), Electronics 11(3) 403:
      input |image - JPEG90(image)| scaled to 0-255, resized to 128x128;
      Conv(32,5) ReLU, Conv(32,5) ReLU, MaxPool 2, Dropout 0.25,
      Dense 256 ReLU, Dropout 0.5, Dense 3; Adam lr 1e-4, batch 32.
BAYAR Constrained CNN after Bayar and Stamm (2018), IEEE TIFS 13(11) 2691:
      grayscale 256x256 centre crop at native resolution (images with a short
      side below 256 are first enlarged to 256); constrained 5x5 layer
      (3 filters, centre -1, other weights sum to 1, re-imposed after every
      update), Conv(96,7,s2) Conv(64,5) Conv(64,5) Conv(128,1) with BN, TanH
      and pooling, FC 200, FC 200, FC 3; SGD momentum 0.95, lr 1e-3 halved
      every 4 epochs, weight decay 5e-4, batch 64.
Both: 30 epochs, best epoch by validation macro-F1, horizontal-flip training
augmentation and hflip-TTA at test time, seeds 42-46.

Outputs: results.jsonl (one row per model, seed, condition, test set),
train_log.jsonl, summary.csv, preds/<set>_<model>_s<seed>_<cond>.csv,
eval_report.txt.  Local test: INPUT_ROOT, OUT_DIR, N_LIMIT, EPOCHS, SEEDS,
CONDITIONS, SKIP_SMOKE.
"""
import os, io, gc, glob, json, random, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
N_LIMIT = int(os.environ.get("N_LIMIT", "0"))
EPOCHS = int(os.environ.get("EPOCHS", "30"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,43,44,45,46").split(",")]
ALL_CONDS = ["original", "jpeg95", "jpeg75", "jpeg50", "casia_size", "casia_size_jpeg75"]
CONDS = [c for c in os.environ.get("CONDITIONS", ",".join(ALL_CONDS)).split(",") if c]
WORKERS = int(os.environ.get("NUM_WORKERS", "4"))
KINDS = ["ELA", "BAYAR"]
ELA_Q, ELA_SIZE, BAY_SIZE = 90, 128, 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


# ------------------------------------------------------------ image processing (run in worker processes)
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


def ela_input(im):
    a = np.asarray(im, dtype=np.int16)
    d = np.abs(a - np.asarray(jpeg(im, ELA_Q), dtype=np.int16)).astype(np.float32)
    d = d * (255.0 / max(float(d.max()), 1.0))
    e = Image.fromarray(d.clip(0, 255).astype(np.uint8)).resize((ELA_SIZE, ELA_SIZE), Image.BILINEAR)
    return np.asarray(e, dtype=np.uint8)


def bayar_input(im):
    g = im.convert("L")
    w, h = g.size
    if min(w, h) < BAY_SIZE:
        s = BAY_SIZE / min(w, h)
        g = g.resize((max(BAY_SIZE, round(w * s)), max(BAY_SIZE, round(h * s))), Image.BICUBIC)
        w, h = g.size
    l, t = (w - BAY_SIZE) // 2, (h - BAY_SIZE) // 2
    return np.asarray(g.crop((l, t, l + BAY_SIZE, t + BAY_SIZE)), dtype=np.uint8)


def prep_one(args):
    path, cond = args
    try:
        im = apply_cond(Image.open(path).convert("RGB"), cond)
    except Exception:
        im = Image.new("RGB", (BAY_SIZE, BAY_SIZE))
    return ela_input(im), bayar_input(im)


def prep(files, cond):
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(prep_one, [(f, cond) for f in files], chunksize=32))
    ela = torch.from_numpy(np.stack([o[0] for o in out])).permute(0, 3, 1, 2).contiguous()  # N,3,128,128 uint8
    bay = torch.from_numpy(np.stack([o[1] for o in out])).unsqueeze(1).contiguous()          # N,1,256,256 uint8
    return {"ELA": ela, "BAYAR": bay}


# ------------------------------------------------------------ models
class ELACNN(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(3, 32, 5), nn.Conv2d(32, 32, 5)
        n = 32 * ((ELA_SIZE - 8) // 2) ** 2
        self.fc1, self.fc2 = nn.Linear(n, 256), nn.Linear(256, k)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c2(F.relu(self.c1(x)))), 2)
        x = F.dropout(x, 0.25, self.training).flatten(1)
        return self.fc2(F.dropout(F.relu(self.fc1(x)), 0.5, self.training))


class BayarCNN(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.const = nn.Conv2d(1, 3, 5, padding=2, bias=False)

        def blk(i, o, ks, st, pool):
            return nn.Sequential(nn.Conv2d(i, o, ks, st, ks // 2), nn.BatchNorm2d(o), nn.Tanh(), pool)

        self.f = nn.Sequential(blk(3, 96, 7, 2, nn.MaxPool2d(3, 2)), blk(96, 64, 5, 1, nn.MaxPool2d(3, 2)),
                               blk(64, 64, 5, 1, nn.MaxPool2d(3, 2)), blk(64, 128, 1, 1, nn.AvgPool2d(3, 2)))
        with torch.no_grad():
            n = self.f(torch.zeros(1, 3, BAY_SIZE, BAY_SIZE)).numel()
        self.fc = nn.Sequential(nn.Linear(n, 200), nn.Tanh(), nn.Linear(200, 200), nn.Tanh(), nn.Linear(200, k))
        self.constrain()

    @torch.no_grad()
    def constrain(self):
        w = self.const.weight  # 3,1,5,5
        w[:, :, 2, 2] = 0
        s = w.sum(dim=(1, 2, 3), keepdim=True)
        w.div_(torch.where(s.abs() < 1e-8, torch.full_like(s, 1e-8), s))
        w[:, :, 2, 2] = -1

    def forward(self, x):
        return self.fc(self.f(self.const(x)).flatten(1))


def make(kind):
    return ELACNN() if kind == "ELA" else BayarCNN()


def to_input(kind, xb):
    return xb.to(DEVICE, non_blocking=True).float() / 255.0


@torch.no_grad()
def predict(model, kind, X, bs=128):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = to_input(kind, X[i:i + bs])
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            lo = (model(x).float() + model(x.flip(3)).float()) / 2
        out.append(F.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


def train(kind, seed, Xtr, ytr, Xva, yva, epochs, tag=""):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = make(kind).to(DEVICE)
    if kind == "ELA":
        bs, opt = 32, torch.optim.Adam(model.parameters(), lr=1e-4)
        sch = None
    else:
        bs = 64
        opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.95, weight_decay=5e-4)
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    g = torch.Generator().manual_seed(seed)
    ytr_t = torch.as_tensor(ytr)
    best, best_state, hist, t = -1.0, None, [], time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm) - bs + 1, bs):
            idx = perm[i:i + bs]
            x, y = to_input(kind, Xtr[idx]), ytr_t[idx].to(DEVICE)
            flip = torch.rand(len(idx), device=DEVICE) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if kind == "BAYAR":
                model.constrain()
        if sch:
            sch.step()
        f1 = f1_score(yva, predict(model, kind, Xva).argmax(1), average="macro")
        hist.append(dict(epoch=ep + 1, val_f1=float(f1)))
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            log(f"[{kind} s{seed}{tag}] epoch {ep + 1} val macro-F1 {f1:.4f} (best {best:.4f}) "
                f"{(time.time() - t) / 60:.1f} min")
    with open(f"{OUT}/train_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(model=kind, seed=seed, tag=tag, best_val_f1=float(best),
                                 minutes=(time.time() - t) / 60, history=hist)) + "\n")
    del model, opt
    return best_state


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


def fmt(kind, seed, cond, name, r):
    if name == "casia":
        return (f"[{kind} s{seed}] {cond:18s} casia acc3 {r['acc3']:.4f} auth-vs-spl acc {r['as_acc']:.4f} "
                f"auc {r['as_auc']:.4f} | recall auth {r['recall_auth']:.3f} ai {r['recall_ai']:.3f} "
                f"spl {r['recall_spl']:.3f} (tif {r['recall_spl.tif']:.3f} jpg {r['recall_spl.jpg']:.3f}) "
                f"| auth->ai {r['auth_to_ai']:.3f}")
    return (f"[{kind} s{seed}] {cond:18s} imd   auth-vs-spl acc {r['as_acc']:.4f} auc {r['as_auc']:.4f} "
            f"m2 auc {r['m2_auc']:.4f} | auth->ai {r['auth_to_ai']:.3f} manip->ai {r['manip_to_ai']:.3f}")


# ------------------------------------------------------------ main
def main():
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    CSV = walk_find(lambda r, d, f: os.path.join(r, "benchmark_splits.csv") if "benchmark_splits.csv" in f else None)
    CASIA_PARENT = walk_find(lambda r, d, f: r if "CASIA2" in d and os.path.isdir(os.path.join(r, "CASIA2", "Tp")) else None)
    AI_DIR = walk_find(lambda r, d, f: r if r.endswith("/train/fake") else None)
    IMD = walk_find(lambda r, d, f: r if "Authentic" in d and "img" in d else None)
    IMD_CSV = walk_find(lambda r, d, f: os.path.join(r, "imd2020_sample.csv") if "imd2020_sample.csv" in f else None)
    log(f"benchmark csv: {CSV}\ncasia: {CASIA_PARENT}\nai: {AI_DIR}\nimd2020: {IMD}\nimd sample: {IMD_CSV}")
    log(f"device {DEVICE}, epochs {EPOCHS}, seeds {SEEDS}, conditions {CONDS}")

    bm = pd.read_csv(CSV)
    bm["file"] = [os.path.join(CASIA_PARENT, r) if r.startswith("CASIA2/") else os.path.join(AI_DIR, os.path.basename(r))
                  for r in bm.rel_path]
    tr, va, te = (bm[bm.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    imd = pd.read_csv(IMD_CSV)
    imd["file"] = [os.path.join(IMD, r) for r in imd.rel_path]
    imd["cls"] = np.where(imd.label == 0, "authentic", "manipulated")
    if N_LIMIT:
        tr, va, te, imd = (x.groupby("cls", group_keys=False).head(N_LIMIT).reset_index(drop=True)
                           for x in (tr, va, te, imd))
    missing = [f for f in pd.concat([tr.file, va.file, te.file, imd.file]) if not os.path.exists(f)]
    assert not missing, f"{len(missing)} files not found, e.g. {missing[:3]}"
    log(f"train {tr.cls.value_counts().to_dict()}, val {va.cls.value_counts().to_dict()}, "
        f"test {te.cls.value_counts().to_dict()}, imd {imd.cls.value_counts().to_dict()}")
    SETS = {"casia": te, "imd": imd}

    t = time.time()
    Xtr, Xva = prep(tr.file.tolist(), "original"), prep(va.file.tolist(), "original")
    ytr, yva = tr.label.values, va.label.values
    log(f"train/val inputs ready in {(time.time() - t) / 60:.1f} min")

    # smoke test: one epoch on a small subset, then predict, so a crash shows up in minutes
    if os.environ.get("SKIP_SMOKE") != "1":
        sm = tr.groupby("cls").head(16).index.values
        for kind in KINDS:
            st = train(kind, 0, Xtr[kind][sm], ytr[sm], Xva[kind][:64], yva[:64], 1, tag=" smoke")
            m = make(kind).to(DEVICE); m.load_state_dict(st)
            predict(m, kind, Xva[kind][:8])
            log(f"smoke test {kind} OK")

    states = {}
    for kind in KINDS:
        for seed in SEEDS:
            states[(kind, seed)] = train(kind, seed, Xtr[kind], ytr, Xva[kind], yva, EPOCHS)
            gc.collect(); torch.cuda.empty_cache()
    del Xtr, Xva; gc.collect()

    rows = []
    for cond in CONDS:
        t = time.time()
        X = {name: prep(df.file.tolist(), cond) for name, df in SETS.items()}
        log(f"--- condition {cond}: inputs ready in {(time.time() - t) / 60:.1f} min")
        for (kind, seed), st in states.items():
            model = make(kind).to(DEVICE); model.load_state_dict(st)
            for name, df in SETS.items():
                p = predict(model, kind, X[name][kind])
                pd.DataFrame(dict(rel_path=df.rel_path, cls=df.cls, label=df.label, ext=df.ext,
                                  p_auth=p[:, 0], p_ai=p[:, 1], p_spl=p[:, 2])
                             ).to_csv(f"{OUT}/preds/{name}_{kind}_s{seed}_{cond}.csv", index=False)
                r = dict(model=kind, seed=seed, cond=cond, set=name, **metrics(name, df, p))
                rows.append(r)
                with open(f"{OUT}/results.jsonl", "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                log(fmt(kind, seed, cond, name, r))
            del model
        del X; gc.collect()

    res = pd.DataFrame(rows).drop(columns=["cm3"], errors="ignore")
    num = [c for c in res.columns if c not in ("model", "seed", "cond", "set")]
    summ = res.groupby(["set", "model", "cond"], sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(f"{OUT}/summary.csv", index=False)
    for name in SETS:
        keep = ["acc3", "f1_3", "as_auc", "recall_ai", "recall_spl", "recall_spl.tif", "recall_spl.jpg", "auth_to_ai"] \
            if name == "casia" else ["as_acc", "as_auc", "m2_auc", "auth_to_ai", "manip_to_ai"]
        tb = summ[summ.set == name][["model", "cond"] + [f"{k}_mean" for k in keep]]
        log(f"\n== {name}: mean over seeds ==\n" + tb.round(4).to_string(index=False))
    log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
