"""Metadata-only shortcut probe on the clean benchmark.

Trains simple classifiers on file metadata only (format, width, height) with the
same train/val/test split as the image models, and reports how well the classes
can be separated without looking at any pixels.

Input : benchmark_splits.csv from step 01 (path as the first argument, default
        ../01_clean_benchmark/output/benchmark_splits.csv)
Output: metadata_probe.md, metadata_probe.csv (this folder)
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "01_clean_benchmark", "output", "benchmark_splits.csv")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def features(d, cols):
    X = pd.DataFrame(index=d.index)
    if "format" in cols:
        for e in [".jpg", ".png", ".tif", ".bmp"]:
            X["ext" + e] = (d.ext.str.lower() == e).astype(float)
    if "size" in cols:
        X["w"] = d.width
        X["h"] = d.height
        X["area"] = np.log(d.width * d.height)
        X["aspect"] = d.width / d.height
    return X


df = pd.read_csv(CSV)
tr, te = df[df.split == "train"], df[df.split == "test"]
feature_sets = {"format only": ["format"], "size only": ["size"], "format + size": ["format", "size"]}
models = {
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "decision tree (depth 4)": lambda: DecisionTreeClassifier(max_depth=4, random_state=42),
    "gradient boosting": lambda: HistGradientBoostingClassifier(random_state=42),
}

rows = []
for fs_name, cols in feature_sets.items():
    Xtr, Xte = features(tr, cols), features(te, cols)
    for m_name, make in models.items():
        m = make().fit(Xtr, tr.label)
        yp = m.predict(Xte)
        y = te.label.values
        cm = confusion_matrix(y, yp, labels=[0, 1, 2])
        rec = recall_score(y, yp, labels=[0, 1, 2], average=None)
        # authentic vs spliced only: compare the two class probabilities
        mask = np.isin(y, [0, 2])
        pr = m.predict_proba(Xte[mask])
        cls = list(m.classes_)
        bin_pred = np.where(pr[:, cls.index(2)] > pr[:, cls.index(0)], 2, 0)
        bin_acc = accuracy_score(y[mask], bin_pred)
        lo, hi = wilson(int((yp == y).sum()), len(y))
        rows.append(dict(features=fs_name, model=m_name, acc=accuracy_score(y, yp), acc_lo=lo, acc_hi=hi,
                         macro_f1=f1_score(y, yp, average="macro"),
                         rec_auth=rec[0], rec_ai=rec[1], rec_spl=rec[2],
                         auth_vs_spl_acc=bin_acc, auth_vs_spl_bal_acc=recall_score(y[mask], bin_pred, average="macro"),
                         cm=cm.tolist()))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(HERE, "metadata_probe.csv"), index=False)

summ = df.groupby("cls").agg(n=("label", "size"), median_w=("width", "median"), median_h=("height", "median"))
fmt = pd.crosstab(df.cls, df.ext.str.lower(), normalize="index").round(3)

pct = lambda v: f"{100 * v:.2f}"
lines = ["# Metadata-only shortcut probe (clean benchmark)", "",
         f"Train {len(tr)} / test {len(te)} images, same split as the image models. "
         "Features use no pixels: file format (one-hot) and/or width, height, log-area, aspect ratio.", "",
         "| Features | Model | Acc. % (95% CI) | Macro-F1 % | Recall auth / AI / spl % | Auth-vs-spliced acc. % (balanced) |",
         "|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['features']} | {r['model']} | {pct(r['acc'])} ({pct(r['acc_lo'])}-{pct(r['acc_hi'])}) | "
                 f"{pct(r['macro_f1'])} | {pct(r['rec_auth'])} / {pct(r['rec_ai'])} / {pct(r['rec_spl'])} | "
                 f"{pct(r['auth_vs_spl_acc'])} ({pct(r['auth_vs_spl_bal_acc'])}) |")
best = max(rows, key=lambda r: r["macro_f1"])
lines += ["", f"Best: {best['features']}, {best['model']}; confusion matrix (rows true auth/AI/spl, cols predicted): {best['cm']}",
          "", "## Metadata per class", "", summ.to_markdown(), "", fmt.to_markdown()]
open(os.path.join(HERE, "metadata_probe.md"), "w", encoding="utf8").write("\n".join(lines) + "\n")
print("\n".join(lines))
