"""Misclassified IMD2020 examples (paper: Section 5.12, Figure 6).

Selection rule, applied to the forward-transfer predictions of model B
(predictions/04_forward_transfer_imd2020/B_s4{2..6}_tta.csv):
an image is a consistent error when all five seeds give it the same wrong
class. For each error type (authentic -> AI-generated, authentic -> spliced,
manipulated -> authentic) the two consistent errors with the highest mean
wrong-class probability are shown; ties are broken by file name.

Usage:
    python tools/imd2020_error_examples.py --imd-root /path/to/IMD2020 [--out out_dir]

--imd-root is the folder that contains Authentic/ and img/ of the IMD2020
release. Writes imd2020_error_examples.csv and fig_imd_errors.{pdf,jpg,png}.
Without --imd-root only the counts and the CSV (without image sizes) are written.
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "..", "predictions", "04_forward_transfer_imd2020")
CASES = [  # (true label, predicted class index, title)
    (0, 1, "Authentic, labelled AI-generated"),
    (0, 2, "Authentic, labelled spliced"),
    (1, 0, "Manipulated, labelled authentic"),
]
COLS = ["p_auth", "p_ai", "p_spl"]


def select(model="B", seeds=range(42, 47)):
    P = [pd.read_csv(os.path.join(PRED, f"{model}_s{s}_tta.csv")).set_index("rel_path") for s in seeds]
    idx = P[0].index
    pr = np.stack([p.loc[idx, COLS].values for p in P])  # seeds x images x 3
    arg, mean = pr.argmax(2), pr.mean(0)
    y = P[0].label.values
    rows = []
    for lab, k, title in CASES:
        hit = (y == lab) & (arg == k).all(0)
        print(f"{title}: {hit.sum()} of {(y == lab).sum()} images, all seeds")
        d = pd.DataFrame({"rel_path": idx[hit], "p_wrong": mean[hit, k]})
        d = d.sort_values(["p_wrong", "rel_path"], ascending=[False, True]).head(2)
        for n in d.rel_path:
            i = idx.get_loc(n)
            rows.append(dict(rel_path=n, case=title, p_auth=mean[i, 0], p_ai=mean[i, 1], p_spl=mean[i, 2]))
    return pd.DataFrame(rows)


def plot(sel, imd_root, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3))
    sizes = []
    for ax, (_, r) in zip(axes.T.flatten(), sel.iterrows()):  # two rows per column
        with Image.open(os.path.join(imd_root, r.rel_path)) as im:
            sizes.append(im.size)
            im = im.convert("RGB")
            im.thumbnail((600, 600))
            ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        w, h = sizes[-1]
        ax.set_xlabel(f"{os.path.basename(r.rel_path)}  ({w}x{h})\n"
                      f"auth {r.p_auth:.2f}  AI {r.p_ai:.2f}  spl {r.p_spl:.2f}", fontsize=6.8, labelpad=2)
    for c, (_, _, title) in enumerate(CASES):
        axes[0, c].set_title(title, fontsize=8, pad=4)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    base = os.path.join(out, "fig_imd_errors")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".jpg", dpi=300, bbox_inches="tight", pil_kwargs={"quality": 90})
    fig.savefig(base + ".png", dpi=110, bbox_inches="tight")
    sel["width"], sel["height"] = [s[0] for s in sizes], [s[1] for s in sizes]
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imd-root", default=None)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel = select()
    if a.imd_root:
        sel = plot(sel, a.imd_root, a.out)
    sel.to_csv(os.path.join(a.out, "imd2020_error_examples.csv"), index=False, float_format="%.4f")
    print(sel.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
