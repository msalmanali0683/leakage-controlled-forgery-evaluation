"""Step 8: DEFACTO-vs-COCO shortcut audit, rebuilt with lineage control and three probes.

An earlier version of the paper reported a classifier that separated DEFACTO
spliced images from COCO authentic images with 98.52% accuracy, without any
control of format or processing history. That code was not kept, so the
experiment is rebuilt here from the same two Kaggle datasets and the same
design (4,500 images per class, 70/15/15 split), and three probes ask what the
classifier uses.

Data
  spliced   : DEFACTO splicing part 1 (`*_img/img/<index>_<coco id>.tif`)
  authentic : COCO 2017 validation images (`val2017/<coco id>.jpg`)
  Lineage control: DEFACTO builds its forgeries from COCO photographs. Every
  12-digit COCO id found in a DEFACTO file name (and, if present, in its
  annotation files) is collected; COCO images with one of these ids are not
  used as authentic images. The 70/15/15 split is done per class and grouped by
  the background photograph of each forgery; the number of test forgeries that
  share a donor or background photograph with a training forgery is reported.

Probe 1  File statistics per class: container format, colour mode, width,
         height, bytes per pixel, JPEG quality (from the quantisation table)
         and chroma subsampling.
Probe 2  Metadata-only classifiers (logistic regression and random forest) on
         those statistics, no pixels: (a) all features, (b) width and height
         only. Also on the re-encoded files of probe 3.
Probe 3  A0 (as in step 1, two classes) trained twice, seed 42:
           native  : the files as they are (the setting of the earlier version)
           matched : every image, both classes, re-saved as JPEG quality 75,
                     4:2:0, at its own size, so format and compression history
                     are the same for both classes
         Each model is tested on native and on matched test images.

Two T4 GPUs: the two trainings run in parallel, one per GPU.
Outputs: defacto_coco_splits.csv, meta.csv, probe_metadata.json, results.jsonl,
train_results.jsonl, summary.csv, eval_report.txt, preds/<model>_s<seed>_<test>.csv, ckpt/.
Local test: INPUT_ROOT, OUT_DIR, REENC_DIR, N_PER_CLASS, EPOCHS, SEEDS,
BACKBONE, PRETRAINED, NUM_WORKERS.
"""
import os, sys, gc, glob, json, random, re, subprocess, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from PIL import Image, ImageFile, JpegImagePlugin

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
REENC = os.environ.get("REENC_DIR", "/tmp/reenc")
N_PER_CLASS = int(os.environ.get("N_PER_CLASS", "4500"))
EPOCHS = int(os.environ.get("EPOCHS", "10"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",") if s]
BACKBONE = os.environ.get("BACKBONE", "convnextv2_base")
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
NW = int(os.environ.get("NUM_WORKERS", "3"))
BS, LR, SIZE, REENC_Q, SPLIT_SEED = 8, 2e-5, 384, 75, 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAG = os.environ.get("WORKER_TAG", "main")
T0 = time.time()
for d in (f"{OUT}/preds", f"{OUT}/ckpt", REENC):
    os.makedirs(d, exist_ok=True)
COCO_ID = re.compile(r"(?<!\d)(\d{12})(?!\d)")
DEFACTO_NAME = re.compile(r"^\d+_(\d{12})\.tif$", re.I)


def log(s):
    s = f"[{TAG}] {s}"
    print(s, flush=True)
    with open(f"{OUT}/eval_report.txt", "a", encoding="utf8") as fh:
        fh.write(s + "\n")


# ------------------------------------------------------------ data
def find_dirs():
    defacto_img, defacto_ann, coco = [], [], None
    for root, dirs, files in os.walk(INPUT):
        r = root.replace("\\", "/")
        low = r.lower()
        if "defacto" in low and "splicing_1" in low:
            if r.endswith("/img") and "_img" in low:
                defacto_img.append(r)
            elif "annotation" in low and any(f.lower().endswith(".json") for f in files[:50]):
                defacto_ann.append(r)
        if r.endswith("/val2017") and coco is None and any(f.endswith(".jpg") for f in files[:50]):
            coco = r
    assert defacto_img, "DEFACTO splicing_1 image folder not found"
    assert coco, "COCO val2017 folder not found"
    return defacto_img, defacto_ann, coco


def build_set():
    defacto_img, defacto_ann, coco = find_dirs()
    log(f"DEFACTO image folders: {defacto_img}\nDEFACTO annotation folders with json: {defacto_ann}\nCOCO: {coco}")
    sp = []
    for d in defacto_img:
        for f in sorted(os.listdir(d)):
            m = DEFACTO_NAME.match(f)
            if m:
                sp.append(dict(file=os.path.join(d, f), stem=f[:-4], target=m.group(1)))
    sp = pd.DataFrame(sp)
    # related COCO ids: the id in the name, plus every id in a matching annotation json
    ann = {}
    for d in defacto_ann:
        for f in os.listdir(d):
            if f.lower().endswith(".json"):
                ann.setdefault(f.rsplit(".", 1)[0], []).append(os.path.join(d, f))
    rel = []
    for st, tgt in zip(sp.stem, sp.target):
        ids = {tgt}
        for p in ann.get(st, []):
            try:
                ids |= set(COCO_ID.findall(open(p, encoding="utf8", errors="ignore").read()))
            except OSError:
                pass
        rel.append(sorted(ids))
    sp["coco_ids"] = rel
    used = set(i for ids in rel for i in ids)
    au = pd.DataFrame(dict(file=sorted(glob.glob(f"{coco}/*.jpg"))))
    au["stem"] = [os.path.basename(f)[:-4] for f in au.file]
    n_au_all = len(au)
    au = au[~au.stem.isin(used)].reset_index(drop=True)
    au["coco_ids"] = [[s] for s in au.stem]
    log(f"DEFACTO splicing_1 images {len(sp)} (annotation json files matched for "
        f"{sum(st in ann for st in sp.stem)}), COCO ids used by DEFACTO {len(used)}; "
        f"COCO val images {n_au_all}, removed by lineage control {n_au_all - len(au)}, left {len(au)}")
    n = min(N_PER_CLASS, len(sp), len(au))
    rng = np.random.default_rng(SPLIT_SEED)
    sp = sp.iloc[rng.permutation(len(sp))[:n]].reset_index(drop=True)
    au = au.iloc[rng.permutation(len(au))[:n]].reset_index(drop=True)
    sp["cls"], sp["label"], au["cls"], au["label"] = "spliced", 1, "authentic", 0
    df = pd.concat([au, sp], ignore_index=True)
    df["uid"] = [f"{c[:2]}_{s}" for c, s in zip(df.cls, df.stem)]
    # Grouped 70/15/15 split, done per class so both classes keep the ratio.
    # Group = the COCO image that forms the background of the forgery (the id in
    # the DEFACTO file name), so forgeries made on the same photograph stay in one
    # split. Donor photographs are not used for grouping: DEFACTO reuses them so
    # widely that linking through donors joins almost all forgeries into one group.
    # How many test forgeries share a donor or background photograph with a
    # training forgery is measured and reported instead.
    df["group"] = [f"{c}:{i[0] if c == 'authentic' else t}" for c, i, t in zip(df.cls, df.coco_ids, df.target)]
    df["split"] = ""
    rng = np.random.default_rng(SPLIT_SEED)
    for cls in ("authentic", "spliced"):
        groups = np.array(sorted(df.group[df.cls == cls].unique()))
        groups = groups[rng.permutation(len(groups))]
        sizes = df[df.cls == cls].groupby("group").size().reindex(groups).values
        cum = np.cumsum(sizes) / sizes.sum()
        split_of = dict(zip(groups, np.where(cum <= 0.70, "train", np.where(cum <= 0.85, "val", "test"))))
        m = df.cls == cls
        df.loc[m, "split"] = df.loc[m, "group"].map(split_of)
    sp_ids = {s: set(i for ids in df.coco_ids[(df.cls == "spliced") & (df.split == s)] for i in ids)
              for s in ("train", "val", "test")}
    te_sp = df[(df.cls == "spliced") & (df.split == "test")]
    shared = sum(bool(set(ids) & sp_ids["train"]) for ids in te_sp.coco_ids)
    df["coco_ids"] = [" ".join(i) for i in df.coco_ids]
    df.drop(columns=["target", "stem"], errors="ignore").to_csv(f"{OUT}/defacto_coco_splits.csv", index=False)
    log(f"used {n} per class, {df.group.nunique()} groups; split counts\n"
        f"{pd.crosstab(df.cls, df.split).to_string()}\n"
        f"test forgeries that share a donor or background COCO photograph with a training forgery: "
        f"{shared} of {len(te_sp)}")
    return df


def load_set():
    df = pd.read_csv(f"{OUT}/defacto_coco_splits.csv", dtype={"group": str, "coco_ids": str})
    df["reenc"] = [os.path.join(REENC, u + ".jpg") for u in df.uid]
    return df


# ------------------------------------------------------------ probe 1: file statistics
STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
                     92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)


def jpeg_quality(im):
    """IJG quality estimate from the luminance table (sorted values, so table order does not matter)."""
    q = getattr(im, "quantization", None)
    if not q or 0 not in q:
        return -1.0
    scale = 100.0 * np.mean(np.sort(np.array(q[0], float)) / np.sort(STD_LUMA))
    return float(np.clip((200 - scale) / 2 if scale <= 100 else 5000 / scale, 1, 100))


def file_meta(path):
    r = dict(bytes=os.path.getsize(path), ext=os.path.splitext(path)[1].lower())
    try:
        with Image.open(path) as im:
            r.update(format=im.format, mode=im.mode, width=im.size[0], height=im.size[1],
                     jpeg_q=jpeg_quality(im) if im.format == "JPEG" else -1.0,
                     subsampling=JpegImagePlugin.get_sampling(im) if im.format == "JPEG" else -1)
    except Exception as e:
        r.update(format="ERROR", mode="", width=0, height=0, jpeg_q=-1.0, subsampling=-1, error=str(e)[:80])
    r["bytes_per_pixel"] = r["bytes"] / max(r["width"] * r["height"], 1)
    return r


def reencode(args):
    src, dst = args
    if not os.path.exists(dst):
        try:
            Image.open(src).convert("RGB").save(dst, "JPEG", quality=REENC_Q, subsampling=2)
        except Exception:
            Image.new("RGB", (SIZE, SIZE)).save(dst, "JPEG", quality=REENC_Q, subsampling=2)
    return dst


def probe_files(df):
    with Pool(max(os.cpu_count() or 2, 2)) as pool:
        nat = pool.map(file_meta, df.file.tolist(), chunksize=32)
        pool.map(reencode, list(zip(df.file, df.reenc)), chunksize=32)
        mat = pool.map(file_meta, df.reenc.tolist(), chunksize=32)
    nat, mat = pd.DataFrame(nat), pd.DataFrame(mat)
    meta = pd.concat([df[["uid", "cls", "label", "split"]].assign(files="native"),
                      df[["uid", "cls", "label", "split"]].assign(files="matched")], ignore_index=True)
    meta = pd.concat([meta, pd.concat([nat, mat], ignore_index=True)], axis=1)
    meta.to_csv(f"{OUT}/meta.csv", index=False)
    for files, g in meta.groupby("files", sort=False):
        lines = [f"== probe 1, {files} files: statistics per class"]
        for cls, h in g.groupby("cls"):
            jq = h.jpeg_q[h.jpeg_q > 0]
            lines.append(
                f"{cls:9s} format {h.format.value_counts().to_dict()} mode {h['mode'].value_counts().to_dict()} | "
                f"width median {h.width.median():.0f} [{h.width.quantile(.05):.0f}-{h.width.quantile(.95):.0f}] "
                f"height median {h.height.median():.0f} | bytes/pixel median {h.bytes_per_pixel.median():.3f} | "
                f"JPEG quality median {jq.median() if len(jq) else float('nan'):.0f} "
                f"subsampling {h.subsampling.value_counts().to_dict()}")
        log("\n".join(lines))
    return meta


# ------------------------------------------------------------ probe 2: metadata-only classifiers
def probe_metadata(meta):
    out = []
    for files, g in meta.groupby("files", sort=False):
        g = g.assign(is_jpeg=(g.format == "JPEG").astype(int), is_tiff=(g.format == "TIFF").astype(int),
                     is_rgb=(g["mode"] == "RGB").astype(int), aspect=g.width / g.height.clip(lower=1))
        sets = {"all features": ["is_jpeg", "is_tiff", "is_rgb", "width", "height", "aspect", "bytes_per_pixel",
                                 "jpeg_q", "subsampling"],
                "width and height only": ["width", "height", "aspect"]}
        tr, va, te = (g[g.split == s] for s in ("train", "val", "test"))
        for name, cols in sets.items():
            best = None
            for clf_name, clf in [("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                                  ("random forest", RandomForestClassifier(300, min_samples_leaf=2, random_state=0, n_jobs=-1))]:
                clf.fit(tr[cols].values, tr.label.values)
                va_acc = float((clf.predict(va[cols].values) == va.label.values).mean())
                pr = clf.predict(te[cols].values)
                r = dict(probe="metadata", files=files, features=name, classifier=clf_name, val_acc=va_acc,
                         test_acc=float((pr == te.label.values).mean()),
                         test_cm=confusion_matrix(te.label, pr, labels=[0, 1]).tolist())
                out.append(r)
                if best is None or va_acc > best["val_acc"]:
                    best = r
            log(f"probe 2 [{files} files, {name}] best on validation: {best['classifier']}, test accuracy "
                f"{best['test_acc']:.4f}, matrix {best['test_cm']}")
    with open(f"{OUT}/probe_metadata.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


# ------------------------------------------------------------ probe 3: A0 training
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class DS(Dataset):
    def __init__(self, files, labels, train=False):
        self.f, self.y = list(files), list(labels)
        aug = [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1, 0.1)] if train else []
        self.t = transforms.Compose([transforms.Resize((SIZE, SIZE))] + aug + [transforms.ToTensor()])

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        try:
            im = Image.open(self.f[i]).convert("RGB")
        except Exception:
            im = Image.new("RGB", (SIZE, SIZE))
        return NORM(self.t(im)), int(self.y[i])


class ConfigA0(nn.Module):
    """A0 of step 1 with a two-class head."""

    def __init__(self, pretrained, k=2):
        super().__init__()
        self.rgb = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.head1 = nn.Linear(self.rgb.num_features, 512)
        self.head2 = nn.Linear(512, k)
        self.drop = nn.Dropout(0.4)

    def forward(self, x):
        return self.head2(self.drop(F.gelu(self.head1(self.drop(self.rgb(x))))))


def loader(ds, bs, shuffle=False, g=None, drop_last=False):
    return DataLoader(ds, bs, shuffle=shuffle, generator=g, drop_last=drop_last, num_workers=NW,
                      pin_memory=DEVICE.type == "cuda", persistent_workers=NW > 0)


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


def col(cond):
    return "file" if cond == "native" else "reenc"


def train(cond, seed, tr, va, epochs, smoke=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    g = torch.Generator(); g.manual_seed(seed)
    tl = loader(DS(tr[col(cond)], tr.label, train=True), BS, shuffle=True, g=g, drop_last=True)
    vl = loader(DS(va[col(cond)], va.label), 32)
    model = ConfigA0(PRETRAINED).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tl))
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    hist, best, best_state, t = [], -1.0, None, time.time()
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item(); nb += 1
        f1 = float(f1_score(va.label, predict(model, vl, tta=False).argmax(1), average="macro"))
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(nb, 1), val_f1=f1, minutes=(time.time() - t) / 60))
        log(f"[A0 {cond} s{seed}] epoch {ep + 1} train loss {tot / max(nb, 1):.4f} | val macro-F1 {f1:.4f}  "
            f"{(time.time() - t) / 60:.0f} min")
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    path = f"{OUT}/ckpt/A0_{cond}_s{seed}{'_smoke' if smoke else ''}.pt"
    torch.save({k: v.half() for k, v in best_state.items()}, path)
    if not smoke:
        with open(f"{OUT}/train_results.jsonl", "a") as fh:
            fh.write(json.dumps(dict(model="A0", train_cond=cond, seed=seed, best_val_f1=best,
                                     minutes=(time.time() - t) / 60, history=hist)) + "\n")
    del model, opt
    gc.collect(); torch.cuda.empty_cache()
    return path


def evaluate(cond, seed, path, te, smoke=False):
    model = ConfigA0(False).to(DEVICE)
    model.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    for test in ("native", "matched"):
        p = predict(model, loader(DS(te[col(test)], te.label), 32))
        arg, y = p.argmax(1), te.label.values
        cm = confusion_matrix(y, arg, labels=[0, 1])
        r = dict(model="A0", train_cond=cond, test_cond=test, seed=seed, acc=float((arg == y).mean()),
                 f1=float(f1_score(y, arg, average="macro")),
                 auc=float(roc_auc_score(y, p[:, 1])) if len(set(y)) == 2 else float("nan"),
                 recall_auth=float((arg[y == 0] == 0).mean()), recall_spl=float((arg[y == 1] == 1).mean()),
                 cm=cm.tolist())
        if smoke:
            continue
        pd.DataFrame(dict(uid=te.uid, cls=te.cls, label=te.label, p_auth=p[:, 0], p_spl=p[:, 1])
                     ).to_csv(f"{OUT}/preds/A0_{cond}_s{seed}_{test}.csv", index=False)
        with open(f"{OUT}/results.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")
        log(f"[A0 trained {cond} s{seed}] test {test:7s} acc {r['acc']:.4f} f1 {r['f1']:.4f} auc {r['auc']:.4f} | "
            f"recall auth {r['recall_auth']:.3f} spl {r['recall_spl']:.3f} | cm {r['cm']}")
    del model
    gc.collect(); torch.cuda.empty_cache()


# ------------------------------------------------------------ sub-process plumbing
def worker():
    cond, seed = sys.argv[2].split(":")
    df = load_set()
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    path = train(cond, int(seed), tr, va, EPOCHS)
    evaluate(cond, int(seed), path, te)


def run_parallel(argsets, n_gpu):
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
                    raise RuntimeError(f"worker {item[1]} failed with code {item[2].returncode}")


def main():
    build_set()
    df = load_set()
    meta = probe_files(df)
    probe_metadata(meta)
    log(f"probes 1-2 done ({(time.time() - T0) / 60:.1f} min)")

    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    sm_tr, sm_va, sm_te = (x.groupby("cls").head(k).reset_index(drop=True) for x, k in ((tr, 8), (va, 4), (te, 4)))
    p = train("matched", 0, sm_tr, sm_va, 1, smoke=True)
    evaluate("matched", 0, p, sm_te, smoke=True)
    os.remove(p)
    log(f"smoke test OK ({(time.time() - T0) / 60:.1f} min)")

    n_gpu = torch.cuda.device_count()
    log(f"GPUs {n_gpu}, backbone {BACKBONE}, epochs {EPOCHS}, seeds {SEEDS}, re-encoding JPEG q{REENC_Q} 4:2:0")
    run_parallel([["train", f"{c}:{s}"] for s in SEEDS for c in ("native", "matched")], n_gpu)

    res = pd.DataFrame(map(json.loads, open(f"{OUT}/results.jsonl")))
    flat = res.drop(columns=["cm"])
    summ = flat.groupby(["train_cond", "test_cond"])[["acc", "f1", "auc", "recall_auth", "recall_spl"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(f"{OUT}/summary.csv", index=False)
    log("\n== probe 3: A0, mean over seeds ==\n" + summ.round(4).to_string(index=False))
    log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        worker()
    else:
        main()
