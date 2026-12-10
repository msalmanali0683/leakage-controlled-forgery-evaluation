"""CASIA archive audit.

Compares the derived archive used in the paper
(kernel output harishsinghbhadauria/casia, which copies CASIA2 and adds
two albumentations RGBShift(p=0.2) copies of every image as <stem>.0.jpg
and <stem>.1.jpg) against the official CASIA v2.0 release
(dataset divg07/casia-20-image-tampering-detection-dataset).

CPU only. Writes /kaggle/working/casia_audit_report.txt and CSVs.
"""
import os, re, random
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fftpack import dct

OUT = "/kaggle/working"
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
lines = []


def log(s=""):
    print(s)
    lines.append(str(s))


def find_dir(parts):
    want = "/" + "/".join(parts)
    for root, _, _ in os.walk("/kaggle/input"):
        if root.replace("\\", "/").endswith(want):
            return root
    return None


def imgs(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


der_au, der_tp = find_dir(["CASIA", "Au"]), find_dir(["CASIA", "Tp"])
off_au, off_tp = find_dir(["CASIA2", "Au"]), find_dir(["CASIA2", "Tp"])
log(f"derived Au : {der_au}\nderived Tp : {der_tp}\nofficial Au: {off_au}\nofficial Tp: {off_tp}")
der = {"Au": imgs(der_au), "Tp": imgs(der_tp)}
off = {"Au": imgs(off_au), "Tp": imgs(off_tp)}

# 1. counts
log("\n== 1. File counts ==")
rows = []
for part in ["Au", "Tp"]:
    d, o = der[part], off[part]
    rows.append(dict(partition=part, official=len(o), derived=len(d),
                     ratio=round(len(d) / max(len(o), 1), 3),
                     official_TpD=sum(f.startswith("Tp_D") for f in o) if part == "Tp" else None,
                     derived_TpD=sum(f.startswith("Tp_D") for f in d) if part == "Tp" else None))
cnt = pd.DataFrame(rows)
log(cnt.to_string(index=False))
cnt.to_csv(f"{OUT}/counts.csv", index=False)

# 2. variant structure
log("\n== 2. Variant structure ==")
VAR = re.compile(r"^(?P<stem>.+?)\.(?P<k>[01])\.jpg$", re.I)


def stem_of(f):
    m = VAR.match(f)
    return (m.group("stem"), int(m.group("k"))) if m else (os.path.splitext(f)[0], None)


der_tpd = [f for f in der["Tp"] if f.startswith("Tp_D")]
groups = defaultdict(list)
for f in der_tpd:
    groups[stem_of(f)[0]].append(f)
off_tpd_stems = {os.path.splitext(f)[0] for f in off["Tp"] if f.startswith("Tp_D")}
log(f"derived Tp_D files             : {len(der_tpd)}")
log(f"distinct source splices (stems): {len(groups)}")
log(f"copies per source splice       : {dict(Counter(len(v) for v in groups.values()))}")
log(f"stems found in official Tp_D   : {len(set(groups) & off_tpd_stems)} / {len(off_tpd_stems)}")
au_groups = defaultdict(list)
for f in der["Au"]:
    au_groups[stem_of(f)[0]].append(f)
log(f"derived Au files: {len(der['Au'])}, distinct source images: {len(au_groups)}, "
    f"copies: {dict(Counter(len(v) for v in au_groups.values()))}")

# 3. similarity of copies to original
log("\n== 3. Similarity of augmented copies to their original (random 300 splices) ==")


def load(path, size=None):
    im = Image.open(path).convert("RGB")
    if size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def phash(arr):
    a = np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float32)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    return (d > np.median(d)).flatten()


random.seed(42)
cands = [s for s, v in groups.items() if len(v) >= 2]
sim_rows = []
for s in random.sample(cands, min(300, len(cands))):
    orig = [f for f in groups[s] if stem_of(f)[1] is None]
    if not orig:
        continue
    o = load(os.path.join(der_tp, orig[0]))
    ho = phash(o)
    for c in [f for f in groups[s] if stem_of(f)[1] is not None]:
        a = load(os.path.join(der_tp, c), size=(o.shape[1], o.shape[0]))
        mse = np.mean((a - o) ** 2)
        sim_rows.append(dict(stem=s, copy=c, orig_ext=os.path.splitext(orig[0])[1].lower(),
                             psnr=10 * np.log10(255 ** 2 / max(mse, 1e-9)),
                             mean_abs_diff=float(np.abs(a - o).mean()),
                             max_channel_shift=float(np.abs((a - o).reshape(-1, 3).mean(0)).max()),
                             phash_hamming=int((ho != phash(a)).sum())))
sim = pd.DataFrame(sim_rows)
sim.to_csv(f"{OUT}/copy_similarity.csv", index=False)
log(f"pairs measured                       : {len(sim)}")
log(f"copies with visible RGB shift (>3 lv): {(sim['max_channel_shift'] > 3).mean()*100:.1f}%  (RGBShift p=0.2 -> ~20% expected)")
log(f"pHash Hamming median / max           : {sim['phash_hamming'].median():.0f} / {sim['phash_hamming'].max()}")
log(f"copies with pHash <= 10 (near-dup)   : {(sim['phash_hamming'] <= 10).mean()*100:.1f}%")
log(f"PSNR copy vs original, median        : {sim['psnr'].median():.1f} dB")
log(f"original file types                  : {dict(Counter(sim['orig_ext']))} (all copies re-saved as .jpg)")

# 4. leakage under a random split without variant grouping
log("\n== 4. Random 70/15/15 split without variant grouping ==")
rng = random.Random(42)
files = der_tpd[:]
rng.shuffle(files)
n = len(files); ntr, nva = int(.7 * n), int(.15 * n)
split = {f: ("train" if i < ntr else "val" if i < ntr + nva else "test") for i, f in enumerate(files)}
test = [f for f in files if split[f] == "test"]
leak = sum(any(split[g] == "train" for g in groups[stem_of(f)[0]] if g != f) for f in test)
log(f"test Tp_D images with a copy of the same splice in train: {leak}/{len(test)} ({leak/len(test)*100:.1f}%)")

open(f"{OUT}/casia_audit_report.txt", "w").write("\n".join(lines))
print("\nDONE")
