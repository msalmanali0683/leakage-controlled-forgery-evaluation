"""Analyse the step-1 runs (A0 vs B, five seeds each) on the clean benchmark.

Usage:
    python analyze_step1.py <results_dir> [<results_dir> ...] [--tag tta|plain] [--out <dir>]

Each <results_dir> is a downloaded kernel output (``kaggle kernels output -p``); the script
searches it recursively for ``preds/{A0|B}_s{seed}_{plain|tta}.csv`` (smoke files ignored).
Prediction CSV columns: rel_path, cls, label, group_id, p_auth, p_ai, p_spl, pred
Labels: 0 = authentic, 1 = AI-generated, 2 = spliced.

Writes to --out (default ./step1_analysis):
    per_run.csv            one row per model/seed: accuracy (+Wilson CI), macro-F1, E12, per-class P/R/F1, OvR AUC, ECE
    summary.md             mean +- std per model, bootstrap CIs, paired McNemar tests, seed-paired differences
    latex_snippets.tex     LaTeX table rows
    fig_confusion_<M>.png/.pdf, fig_roc_<M>.png/.pdf   for the median-accuracy seed of each model
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ttest_rel
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve

NAMES = ["Authentic", "AI-generated", "Spliced"]
PCOLS = ["p_auth", "p_ai", "p_spl"]
PAT = re.compile(r"(?P<model>A0|B)_s(?P<seed>\d+)_(?P<tag>plain|tta)\.csv$")
RNG = np.random.default_rng(0)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ece(prob, y, bins=15):
    conf, pred = prob.max(1), prob.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def mcnemar(correct_a, correct_b):
    """Exact McNemar test on paired correctness vectors. Returns (b, c, p)."""
    b = int((correct_a & ~correct_b).sum())   # A right, B wrong
    c = int((~correct_a & correct_b).sum())   # A wrong, B right
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def load(dirs, tag):
    runs = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "*.csv"), recursive=True):
            m = PAT.search(os.path.basename(f))
            if not m or m["tag"] != tag or "smoke" in f:
                continue
            key = (m["model"], int(m["seed"]))
            if key in runs:
                print(f"warning: duplicate {key}, keeping {runs[key]['file']}")
                continue
            df = pd.read_csv(f).sort_values("rel_path").reset_index(drop=True)
            runs[key] = dict(file=f, df=df)
    if not runs:
        raise SystemExit("no prediction files found")
    ref = next(iter(runs.values()))["df"].rel_path.values
    for k, r in runs.items():
        assert (r["df"].rel_path.values == ref).all(), f"{k}: test set differs from the others"
    return runs


def run_metrics(df):
    y = df.label.values
    prob = df[PCOLS].values
    yp = prob.argmax(1)
    cm = confusion_matrix(y, yp, labels=[0, 1, 2])
    pr, rc, f1, _ = precision_recall_fscore_support(y, yp, labels=[0, 1, 2], zero_division=0)
    k, n = int((yp == y).sum()), len(y)
    lo, hi = wilson(k, n)
    out = dict(n=n, acc=k / n, acc_lo=lo, acc_hi=hi, macro_f1=f1_score(y, yp, average="macro"),
               e12=int(cm[0, 2] + cm[2, 0]), ece=ece(prob, y), cm=cm.tolist())
    for i, nm in enumerate(["auth", "ai", "spl"]):
        out[f"prec_{nm}"], out[f"rec_{nm}"], out[f"f1_{nm}"] = pr[i], rc[i], f1[i]
        out[f"auc_{nm}"] = roc_auc_score((y == i).astype(int), prob[:, i])
    m = np.isin(y, [0, 2])  # authentic vs spliced, renormalised
    s = prob[m, 2] / (prob[m, 0] + prob[m, 2] + 1e-9)
    out["auc_auth_vs_spl"] = roc_auc_score((y[m] == 2).astype(int), s)
    return out


def bootstrap_mean_acc(dfs, B=2000):
    """CI for the seed-averaged accuracy, resampling test images (same resample for every seed)."""
    corr = np.stack([(d[PCOLS].values.argmax(1) == d.label.values) for d in dfs])  # seeds x images
    n = corr.shape[1]
    stats = [corr[:, RNG.integers(0, n, n)].mean() for _ in range(B)]
    return np.percentile(stats, [2.5, 97.5])


def plot_confusion(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    rown = cm / cm.sum(1, keepdims=True)  # colour by row share, so the smaller spliced class reads the same way
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if rown[i, j] > 0.5 else "black", fontsize=11)
    ax.set_xticks(range(3), NAMES)
    ax.set_yticks(range(3), NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(path + ext, dpi=300)
    plt.close(fig)


def plot_roc(df, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = df.label.values
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    for i, nm in enumerate(NAMES):
        fpr, tpr, _ = roc_curve((y == i).astype(int), df[PCOLS[i]].values)
        auc = roc_auc_score((y == i).astype(int), df[PCOLS[i]].values)
        ax.plot(fpr, tpr, label=f"{nm} vs. rest (AUC {auc:.4f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(path + ext, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tag", default="tta", choices=["tta", "plain"])
    ap.add_argument("--out", default="step1_analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = load(a.dirs, a.tag)
    rows = []
    for (model, seed), r in sorted(runs.items()):
        rows.append(dict(model=model, seed=seed, **run_metrics(r["df"])))
    per = pd.DataFrame(rows)
    per.drop(columns="cm").to_csv(os.path.join(a.out, "per_run.csv"), index=False)

    pct = lambda v: f"{100 * v:.2f}"
    L = [f"# Step 1 results ({a.tag} predictions)", "",
         f"Runs found: " + ", ".join(f"{m} s{s}" for m, s in sorted(runs)), "",
         "## Per run", "",
         "| Model | Seed | Acc. % (95% Wilson CI) | Macro-F1 % | E12 | Recall auth / AI / spl % | AUC auth-vs-spl | ECE |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['seed']} | {pct(r['acc'])} ({pct(r['acc_lo'])}-{pct(r['acc_hi'])}) | "
                 f"{pct(r['macro_f1'])} | {r['e12']} | {pct(r['rec_auth'])} / {pct(r['rec_ai'])} / {pct(r['rec_spl'])} | "
                 f"{r['auc_auth_vs_spl']:.4f} | {r['ece']:.4f} |")

    L += ["", "## Mean +- std over seeds", "",
          "| Model | n seeds | Acc. % | 95% CI of mean (bootstrap over images) | Macro-F1 % | E12 | Spliced recall % | AUC auth-vs-spl | ECE |",
          "|---|---|---|---|---|---|---|---|---|"]
    tex = []
    medians = {}
    for model, g in per.groupby("model"):
        lo, hi = bootstrap_mean_acc([runs[(model, s)]["df"] for s in g.seed])
        ms = lambda c, f=100, d=2: (f"{f * g[c].mean():.{d}f} +- {f * g[c].std(ddof=1):.{d}f}" if len(g) > 1
                                    else f"{f * g[c].mean():.{d}f}")
        L.append(f"| {model} | {len(g)} | {ms('acc')} | {pct(lo)}-{pct(hi)} | {ms('macro_f1')} | {ms('e12', 1)} | "
                 f"{ms('rec_spl')} | {ms('auc_auth_vs_spl', 1, 4)} | {ms('ece', 1, 4)} |")
        sd = lambda c, f=100: (f * g[c].std(ddof=1)) if len(g) > 1 else float("nan")
        tex.append(f"% {model}: accuracy, macro-F1, E12 (mean $\\pm$ std over {len(g)} seeds)\n"
                   f"{100 * g.acc.mean():.2f} $\\pm$ {sd('acc'):.2f} & {100 * g.macro_f1.mean():.2f} $\\pm$ {sd('macro_f1'):.2f} & "
                   f"{g.e12.mean():.1f} $\\pm$ {sd('e12', 1):.1f}")
        # median-accuracy seed for tables and figures
        gs = g.sort_values("acc").reset_index(drop=True)
        med = gs.iloc[(len(gs) - 1) // 2]
        medians[model] = int(med.seed)
        name = "RGB-SRM fusion (B)" if model == "B" else "RGB-only (A0)"
        plot_confusion(med.cm, f"{name}, seed {int(med.seed)}: acc. {pct(med.acc)}%",
                       os.path.join(a.out, f"fig_confusion_{model}"))
        plot_roc(runs[(model, int(med.seed))]["df"], f"{name}, seed {int(med.seed)}",
                 os.path.join(a.out, f"fig_roc_{model}"))
        cls_rows = []
        for nm, lab in [("ai", "AI-generated"), ("auth", "Authentic"), ("spl", "Spliced")]:
            cls_rows.append(f"{lab} & {pct(med['prec_' + nm])}\\% & {pct(med['rec_' + nm])}\\% & {pct(med['f1_' + nm])}\\% \\\\")
        tex.append(f"% {model} per-class metrics, median seed {int(med.seed)} (confusion {med.cm})\n" + "\n".join(cls_rows))

    # paired comparison A0 vs B
    seeds = sorted({s for m, s in runs if (("A0", s) in runs and ("B", s) in runs)})
    if seeds:
        L += ["", "## A0 vs B, paired on the same test images", "",
              "| Seed | A0 acc. % | B acc. % | A0 right / B wrong | A0 wrong / B right | McNemar exact p |", "|---|---|---|---|---|---|"]
        diffs, A_acc, B_acc = [], [], []
        tb = tc = 0
        for s in seeds:
            da, db = runs[("A0", s)]["df"], runs[("B", s)]["df"]
            ca = da[PCOLS].values.argmax(1) == da.label.values
            cb = db[PCOLS].values.argmax(1) == db.label.values
            b, c, p = mcnemar(ca, cb)
            tb, tc = tb + b, tc + c
            A_acc.append(ca.mean()); B_acc.append(cb.mean()); diffs.append(cb.mean() - ca.mean())
            L.append(f"| {s} | {pct(ca.mean())} | {pct(cb.mean())} | {b} | {c} | {p:.4f} |")
        p_pool = binomtest(min(tb, tc), tb + tc, 0.5).pvalue if tb + tc else 1.0
        L += ["", f"Pooled discordant counts over {len(seeds)} seeds: A0-only correct {tb}, B-only correct {tc}, "
                  f"exact p = {p_pool:.2g} (seeds share test images, so this pooled p is descriptive; per-seed tests are the primary ones).",
              f"Seed-paired accuracy difference B - A0: {100 * np.mean(diffs):.2f} +- {100 * np.std(diffs, ddof=1) if len(diffs) > 1 else float('nan'):.2f} points"
              + (f"; paired t-test over seeds p = {ttest_rel(B_acc, A_acc).pvalue:.4f}" if len(seeds) > 2 else "") + "."]
        tex.append(f"% McNemar (pooled, descriptive) p = {p_pool:.4f}; per-seed p values in summary.md")

    L += ["", f"Median-accuracy seeds used for figures and per-class tables: {medians}"]
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf8").write("\n".join(L) + "\n")
    open(os.path.join(a.out, "latex_snippets.tex"), "w", encoding="utf8").write("\n\n".join(tex) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
