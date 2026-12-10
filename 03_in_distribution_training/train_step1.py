"""Step 1: Config B and A0 on the clean option-A benchmark.

Same model and training settings as the paper's matched runs
(notebook91c76ec428 / notebook2b5a17f823):
  Config B : ConvNeXt-V2-base RGB + ConvNeXt-V2-nano SRM branch, fused (384),
             pair-penalty loss lambda=0.5
  A0       : ConvNeXt-V2-base RGB only, CE loss
  384x384, batch 8, AdamW lr 2e-5 wd 1e-2, cosine, 10 epochs, AMP,
  hflip + ColorJitter(0.1) for training, best epoch by val macro-F1.
New: grouped split from step 0, per-image test probabilities (plain and
hflip-TTA) and fp16 checkpoints are saved for steps 2-6.

JOBS (line 24) lists the (model, seed) runs of one kernel; see README.md.
"""
import os, gc, time, random, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score, confusion_matrix
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
JOBS = [("A0", 42), ("B", 42)]  # (model, seed) runs in this kernel: edit per kernel, see README
EPOCHS, BS, LR, SIZE, LAM = 10, 8, 2e-5, 384, 0.5
TIME_LIMIT_H = 11.0
OUT = "/kaggle/working"
os.makedirs(f"{OUT}/preds", exist_ok=True)
os.makedirs(f"{OUT}/ckpt", exist_ok=True)
DEVICE = torch.device("cuda")
T0 = time.time()


def find(pred):
    for root, dirs, files in os.walk("/kaggle/input"):
        r = pred(root.replace("\\", "/"), dirs, files)
        if r:
            return r
    raise FileNotFoundError


CSV = find(lambda r, d, f: os.path.join(r, "benchmark_splits.csv") if "benchmark_splits.csv" in f else None)
CASIA_PARENT = find(lambda r, d, f: r if "CASIA2" in d and os.path.isdir(os.path.join(r, "CASIA2", "Tp")) else None)
AI_DIR = find(lambda r, d, f: r if r.endswith("/train/fake") else None)
print("csv:", CSV, "\ncasia:", CASIA_PARENT, "\nai:", AI_DIR, flush=True)

df = pd.read_csv(CSV)


def resolve(rel):
    if rel.startswith("CASIA2/"):
        return os.path.join(CASIA_PARENT, rel)
    return os.path.join(AI_DIR, os.path.basename(rel))


df["file"] = df["rel_path"].map(resolve)
assert df["file"].map(os.path.exists).all(), "missing files"
assert (df.cls == "authentic").sum() > 5000, "benchmark is not option A"
print(pd.crosstab(df.split, df.cls), flush=True)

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
        self.rgb = timm.create_model("convnextv2_base", pretrained=True, num_classes=0)
        self.srm = timm.create_model("convnextv2_nano", pretrained=True, num_classes=0, in_chans=3)
        self.fuse = nn.Sequential(nn.Linear(self.rgb.num_features + self.srm.num_features, 384),
                                  nn.LayerNorm(384), nn.GELU())
        self.head = nn.Linear(384, k)

    def forward(self, rgb, raw):
        return self.head(self.fuse(torch.cat([self.rgb(rgb), self.srm(srm_residual(raw))], 1)))


class ConfigA0(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.rgb = timm.create_model("convnextv2_base", pretrained=True, num_classes=0)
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
        with torch.autocast("cuda"):
            lo = model(rgb, raw).float()
            if tta:
                lo = (lo + model(rgb.flip(3), raw.flip(3)).float()) / 2
        out.append(F.softmax(lo, 1).cpu().numpy())
    return np.concatenate(out)


def run(kind, seed, smoke=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    g = torch.Generator(); g.manual_seed(seed)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    if smoke:
        tr, va, te = (x.groupby("label").head(24).reset_index(drop=True) for x in (tr, va, te))
    tl = DataLoader(DS(tr, True), BS, shuffle=True, num_workers=4, drop_last=True, generator=g, pin_memory=True)
    vl = DataLoader(DS(va, False), 32, num_workers=4, pin_memory=True)
    el = DataLoader(DS(te, False), 32, num_workers=4, pin_memory=True)
    model = (ConfigB() if kind == "B" else ConfigA0()).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(tl))
    scaler = torch.amp.GradScaler("cuda")
    best, best_state, hist = -1, None, []
    t_run = time.time()
    for ep in range(1 if smoke else EPOCHS):
        model.train()
        for rgb, raw, y in tl:
            rgb, raw, y = rgb.to(DEVICE), raw.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = loss_fn(kind, model(rgb, raw), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        pv = predict(model, vl).argmax(1)
        f1 = f1_score(va.label, pv, average="macro")
        hist.append(dict(epoch=ep + 1, val_f1=f1, minutes=(time.time() - t_run) / 60))
        print(f"[{kind} s{seed}] epoch {ep+1} val macro-F1 {f1:.4f}  {(time.time()-t_run)/60:.0f} min", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        gc.collect(); torch.cuda.empty_cache()
    model.load_state_dict(best_state)
    torch.save({k: v.half() for k, v in best_state.items()}, f"{OUT}/ckpt/{kind}_s{seed}{'_smoke' if smoke else ''}.pt")
    res = {}
    for tag, tta in [("plain", False), ("tta", True)]:
        p = predict(model, el, tta)
        pd.DataFrame(dict(rel_path=te.rel_path, cls=te.cls, label=te.label, group_id=te.group_id,
                          p_auth=p[:, 0], p_ai=p[:, 1], p_spl=p[:, 2], pred=p.argmax(1))
                     ).to_csv(f"{OUT}/preds/{kind}_s{seed}_{tag}{'_smoke' if smoke else ''}.csv", index=False)
        yp = p.argmax(1)
        cm = confusion_matrix(te.label, yp, labels=[0, 1, 2])
        res[tag] = dict(acc=float((yp == te.label).mean()), f1=float(f1_score(te.label, yp, average="macro")),
                        e12=int(cm[0, 2] + cm[2, 0]), cm=cm.tolist())
    rec = dict(model=kind, seed=seed, best_val_f1=best, minutes=(time.time() - t_run) / 60,
               n_train=len(tr), n_val=len(va), n_test=len(te), history=hist, **res)
    with open(f"{OUT}/results{'_smoke' if smoke else ''}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"[{kind} s{seed}] TEST plain acc {res['plain']['acc']:.4f} f1 {res['plain']['f1']:.4f} | "
          f"TTA acc {res['tta']['acc']:.4f} f1 {res['tta']['f1']:.4f} cm {res['tta']['cm']}", flush=True)
    del model, opt; gc.collect(); torch.cuda.empty_cache()
    return rec["minutes"]


for kind in sorted({k for k, _ in JOBS}):
    run(kind, 0, smoke=True)
    print(f"smoke test {kind} OK", flush=True)

last = 0
for kind, seed in JOBS:
    elapsed_h = (time.time() - T0) / 3600
    if elapsed_h + 1.15 * last / 60 > TIME_LIMIT_H:
        print(f"skip {kind} s{seed}: not enough time left ({elapsed_h:.1f} h used)", flush=True)
        continue
    last = run(kind, seed)
print("ALL DONE", flush=True)
