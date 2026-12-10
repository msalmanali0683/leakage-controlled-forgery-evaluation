"""Step 0: clean, originals-only, leakage-controlled benchmark.

Sources (originals only, no augmented copies):
  - Official CASIA v2.0 (divg07/casia-20-image-tampering-detection-dataset):
      authentic = CASIA2/Au, spliced = CASIA2/Tp files starting with Tp_D
  - AI-generated = tristanzhang32/ai-generated-images-vs-real-images train/fake

Leakage controls
  1. Lineage: every Tp_D name carries host and donor IDs (e.g. ani00057).
     Authentic images whose ID is used by any splice are removed.
  2. Grouping: splices sharing a host image form one group. Union-find over
     host+donor is reported (one giant component makes it unusable as a unit);
     donor IDs crossing splits are reported as a residual.
  3. Near-duplicates: pHash (64-bit) pairs with Hamming <= 10 inside a class
     are merged into one group, so they never cross splits.
  4. Exact duplicates: MD5 across all classes.
  Class sizes (option A): all clean authentic images, the same number of AI
  images (random, seed 42), all Tp_D splices; grouped 70/15/15 split per class.

Writes /kaggle/working/benchmark_splits.csv and build_report.txt.
"""
import os, re, hashlib, random
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from scipy.fftpack import dct

ImageFile.LOAD_TRUNCATED_IMAGES = True
SEED = 42
OUT = "/kaggle/working"
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
PHASH_T = 10
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(str(s))


def find_dir(parts):
    want = "/" + "/".join(parts)
    for root, _, _ in os.walk("/kaggle/input"):
        if root.replace("\\", "/").endswith(want):
            return root
    raise FileNotFoundError(want)


AU = find_dir(["CASIA2", "Au"])
TP = find_dir(["CASIA2", "Tp"])
AI = find_dir(["train", "fake"])
log(f"Au: {AU}\nTp: {TP}\nAI: {AI}")


def imgs(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


au_all, tp_all, ai_all = imgs(AU), imgs(TP), imgs(AI)
tpd = [f for f in tp_all if f.startswith("Tp_D")]
log(f"official Au={len(au_all)}  Tp={len(tp_all)}  Tp_D={len(tpd)}  AI pool={len(ai_all)}")

# ------------------------------------------------------------ 1. lineage
ID = re.compile(r"([a-z]{3})(\d{5})")


def tp_ids(f):
    ids = ["".join(m) for m in ID.findall(os.path.basename(f))]
    return (ids[0], ids[1]) if len(ids) >= 2 else (ids[0], ids[0])


def au_key(f):
    m = re.match(r"Au_([a-z]{3})_(\d{5})", f)
    return m.group(1) + m.group(2) if m else None


hosts = {f: tp_ids(f)[0] for f in tpd}
donors = {f: tp_ids(f)[1] for f in tpd}
used_ids = set(hosts.values()) | set(donors.values())
au_clean = [f for f in au_all if au_key(f) not in used_ids]
log(f"lineage IDs used by splices: {len(used_ids)}; authentic removed: {len(au_all)-len(au_clean)}; kept: {len(au_clean)}")

parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for f in tpd:
    a, b = find(hosts[f]), find(donors[f])
    if a != b:
        parent[a] = b
uf = Counter(find(hosts[f]) for f in tpd)
log(f"union-find host+donor: {len(uf)} components, largest {max(uf.values())} "
    f"({max(uf.values())/len(tpd)*100:.1f}% of splices) -> not usable as split unit")
hs = Counter(hosts.values())
log(f"host grouping: {len(hs)} groups, size min/median/max = {min(hs.values())}/"
    f"{int(np.median(list(hs.values())))}/{max(hs.values())}")

# ------------------------------------------------------------ 2. balance
# Option A: all clean authentic images, AI matched to authentic, all splices
rng = random.Random(SEED)
au_sel = sorted(au_clean)
ai_sel = rng.sample(ai_all, len(au_sel))
log(f"option A: authentic {len(au_sel)}, AI {len(ai_sel)}, spliced {len(tpd)}")

rows = []
for f in au_sel:
    rows.append(dict(path=os.path.join(AU, f), rel_path=f"CASIA2/Au/{f}", cls="authentic", label=0,
                     base_group=f"au_{au_key(f) or f}"))
for f in ai_sel:
    rows.append(dict(path=os.path.join(AI, f), rel_path=f"ai/train/fake/{f}", cls="ai", label=1,
                     base_group=f"ai_{f}"))
for f in tpd:
    rows.append(dict(path=os.path.join(TP, f), rel_path=f"CASIA2/Tp/{f}", cls="spliced", label=2,
                     base_group=f"host_{hosts[f]}"))
df = pd.DataFrame(rows)

# ------------------------------------------------------------ 3. hashes
def phash(path):
    im = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    d = dct(dct(np.asarray(im, dtype=np.float32), axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    v = 0
    for b in (d > np.median(d)).flatten():
        v = (v << 1) | int(b)
    return v


md5s, ph, ws, hts, ext = [], [], [], [], []
for k, p in enumerate(df["path"]):
    with open(p, "rb") as fh:
        md5s.append(hashlib.md5(fh.read()).hexdigest())
    ph.append(phash(p))
    with Image.open(p) as im:
        ws.append(im.size[0]); hts.append(im.size[1])
    ext.append(os.path.splitext(p)[1].lower())
    if k % 1000 == 0:
        print("hashed", k, flush=True)
df["md5"], df["phash_hex"] = md5s, [f"{h:016x}" for h in ph]
df["width"], df["height"], df["ext"] = ws, hts, ext
log(f"exact MD5 duplicate files (any class): {int(df['md5'].duplicated(keep=False).sum())}")
dup = df["md5"].duplicated(keep="first")
log(f"  dropped {int(dup.sum())} exact duplicates: {df.loc[dup, 'rel_path'].tolist()}")
df = df[~dup].reset_index(drop=True)
n_au = int((df.cls == "authentic").sum())
ai_idx = df.index[df.cls == "ai"]
if len(ai_idx) > n_au:
    drop = random.Random(SEED).sample(list(ai_idx), len(ai_idx) - n_au)
    df = df.drop(index=drop).reset_index(drop=True)
log(f"final counts: {df['cls'].value_counts().to_dict()}  total {len(df)}")

# ------------------------------------------------------------ 4. near-duplicate merge
H = np.array([int(h, 16) for h in df["phash_hex"]], dtype=np.uint64)
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
gp = list(range(len(df)))


def gfind(i):
    while gp[i] != i:
        gp[i] = gp[gp[i]]
        i = gp[i]
    return i


def union(i, j):
    a, b = gfind(i), gfind(j)
    if a != b:
        gp[a] = b


first = {}
for i, g in enumerate(df["base_group"]):
    if g in first:
        union(i, first[g])
    else:
        first[g] = i

cls = df["cls"].values
same, cross = 0, 0
CH = 256
for s in range(0, len(H), CH):
    x = (H[s:s + CH, None] ^ H[None, :])
    d = POP8[x.view(np.uint8)].reshape(x.shape[0], x.shape[1], 8).sum(-1)
    ii, jj = np.nonzero(d <= PHASH_T)
    for i, j in zip(ii + s, jj):
        if j <= i:
            continue
        if cls[i] == cls[j]:
            same += 1
            union(i, j)
        else:
            cross += 1
log(f"pHash<={PHASH_T} pairs: same-class {same} (merged), cross-class {cross} (reported)")
df["group_id"] = [f"g{gfind(i)}" for i in range(len(df))]
for c in ["authentic", "ai", "spliced"]:
    s = df[df.cls == c].groupby("group_id").size()
    log(f"  {c:9s}: {len(s)} groups, max size {s.max()}")

# ------------------------------------------------------------ 5. grouped split per class
df["split"] = ""
for c in ["authentic", "ai", "spliced"]:
    g = df[df.cls == c].groupby("group_id").size()
    order = list(g.index)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda k: -g[k])          # stable: big groups first, ties random
    tot = g.sum()
    target = {"train": .70 * tot, "val": .15 * tot, "test": .15 * tot}
    have = dict.fromkeys(target, 0)
    assign = {}
    for k in order:
        sp = max(target, key=lambda s: (target[s] - have[s]) / target[s])
        assign[k] = sp
        have[sp] += g[k]
    m = df.cls == c
    df.loc[m, "split"] = df.loc[m, "group_id"].map(assign)

log("\nsplit counts:\n" + pd.crosstab(df["split"], df["cls"], margins=True).to_string())

# ------------------------------------------------------------ 6. checks
log(f"\ngroups in >1 split: {int(df.groupby('group_id')['split'].nunique().gt(1).sum())} (must be 0)")
sp = df[df.cls == "spliced"].copy()
sp["host"] = sp.rel_path.map(lambda r: tp_ids(r)[0])
sp["donor"] = sp.rel_path.map(lambda r: tp_ids(r)[1])
log(f"host IDs crossing splits: {int(sp.groupby('host')['split'].nunique().gt(1).sum())} (must be 0)")
log(f"donor IDs shared across splits (residual): {int(sp.groupby('donor')['split'].nunique().gt(1).sum())} of {sp['donor'].nunique()}")
log("native size (median WxH) and formats:")
for c in ["authentic", "ai", "spliced"]:
    d = df[df.cls == c]
    log(f"  {c:9s}: {int(d.width.median())}x{int(d.height.median())}  {dict(Counter(d.ext))}")

df.to_csv(f"{OUT}/benchmark_splits.csv", index=False)
open(f"{OUT}/build_report.txt", "w").write("\n".join(lines))
print("DONE")
