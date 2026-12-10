"""Confidence intervals and significance tests for the results reported in the first version of the paper.

Per-image predictions were not saved by the original runs, so everything here
is computed from the confusion matrices / counts reported in the first version of the paper.
- Accuracy and per-class recall: Wilson 95% CI + percentile bootstrap (10,000).
- Macro-F1: bootstrap over images (needs the full confusion matrix).
- Differences between runs: unpaired two-proportion test + Newcombe CI.
  McNemar's test needs paired per-image predictions, which do not exist;
  the unpaired test is conservative for a shared test set.
Run: python ci_from_confusion.py   (writes ci_results.csv, diff_tests.csv, ci_results.md)
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(42)
B = 10_000
HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def expand(cm):
    cm = np.asarray(cm)
    y, p = [], []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            y += [i] * int(cm[i, j]); p += [j] * int(cm[i, j])
    return np.array(y), np.array(p)


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return np.mean(f)


def boot(cm):
    y, p = expand(cm)
    n, k = len(y), np.asarray(cm).shape[0]
    accs, f1s = np.empty(B), np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        accs[b] = np.mean(y[i] == p[i]); f1s[b] = macro_f1(y[i], p[i], k)
    return (np.mean(y == p), *np.percentile(accs, [2.5, 97.5]),
            macro_f1(y, p, k), *np.percentile(f1s, [2.5, 97.5]))


# Matrices rebuilt from the paper (rows = truth, cols = prediction)
CM_MAIN = [[830, 0, 3], [0, 824, 11], [2, 26, 791]]      # AI, Au, Sp ; n=2,487
CM_RES = [[799, 1, 16], [1, 860, 0], [3, 1, 816]]        # Au, AI, Sp ; n=2,497 (off-diag split partly inferred)
CM_DEFACTO = [[638, 20], [0, 692]]                       # 98.52%
CM_IMD_M1 = [[93, 321], [50, 364]]                       # 55.19%, Mapping 1

rows = []
for name, cm, cls in [
        ("Primary 3-class, Config B", CM_MAIN, ["AI-generated", "Authentic", "Spliced"]),
        ("Resolution-controlled 3-class", CM_RES, ["Authentic", "AI-generated", "Spliced"]),
        ("DEFACTO vs COCO shortcut", CM_DEFACTO, ["Authentic (COCO)", "Spliced (DEFACTO)"]),
        ("CASIA->IMD2020, Mapping 1", CM_IMD_M1, ["Authentic", "Manipulated"])]:
    cm = np.asarray(cm)
    n, k = int(cm.sum()), int(np.trace(cm))
    acc, alo, ahi, f1, flo, fhi = boot(cm)
    wlo, whi = wilson(k, n)
    rows.append(dict(experiment=name, metric="accuracy", n=n, value=acc,
                     wilson_lo=wlo, wilson_hi=whi, boot_lo=alo, boot_hi=ahi))
    rows.append(dict(experiment=name, metric="macro-F1", n=n, value=f1, boot_lo=flo, boot_hi=fhi))
    for i, c in enumerate(cls):
        lo, hi = wilson(cm[i, i], cm[i].sum())
        rows.append(dict(experiment=name, metric=f"recall {c}", n=int(cm[i].sum()),
                         value=cm[i, i] / cm[i].sum(), wilson_lo=lo, wilson_hi=hi))

ACC_ONLY = [("CASIA->IMD2020, Mapping 2", 439, 828),
            ("A0 RGB-only, matched", round(.9908 * 2487), 2487),
            ("B lambda=0.5, matched", round(.9916 * 2487), 2487),
            ("Patch-shuffled test, real model", round(.9652 * 2487), 2487),
            ("Permuted labels", round(.3364 * 2487), 2487),
            ("IMD2020-only in-distribution", 133, 187)]
for name, k, n in ACC_ONLY:
    lo, hi = wilson(k, n)
    rows.append(dict(experiment=name, metric="accuracy", n=n, value=k / n, wilson_lo=lo, wilson_hi=hi))

m, sd, s = 0.5363, 0.0140, 5
h = stats.t.ppf(0.975, s - 1) * sd / np.sqrt(s)
rows.append(dict(experiment="IMD2020->CASIA reverse, 5 seeds (t-interval)", metric="accuracy (mean)",
                 n=s, value=m, wilson_lo=m - h, wilson_hi=m + h))
p_chance = stats.binomtest(457, 828, 0.5, alternative="greater").pvalue
res = pd.DataFrame(rows)


def diff_test(name, k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    z = (p2 - p1) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    pv = 2 * stats.norm.sf(abs(z))
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p2 - p1
    return dict(comparison=name, acc1=p1, acc2=p2, diff_pp=d * 100,
                diff_lo_pp=(d - np.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)) * 100,
                diff_hi_pp=(d + np.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)) * 100,
                p_value=pv, significant_05=pv < 0.05)


diffs = pd.DataFrame([
    diff_test("A0 99.08% -> B lambda=0.5 99.16% (matched)", round(.9908 * 2487), 2487, round(.9916 * 2487), 2487),
    diff_test("Uncontrolled 98.31% -> resolution-controlled 99.12%", 2445, 2487, 2475, 2497),
    diff_test("Patch-shuffled 96.52% -> real model 99.32%", round(.9652 * 2487), 2487, round(.9932 * 2487), 2487),
    diff_test("IMD2020 55.19% -> CASIA in-distribution 98.31%", 457, 828, 2445, 2487),
    diff_test("Mapping 2 53.02% -> Mapping 1 55.19% (IMD2020)", 439, 828, 457, 828),
])

res.to_csv(os.path.join(HERE, "ci_results.csv"), index=False)
diffs.to_csv(os.path.join(HERE, "diff_tests.csv"), index=False)


def pct(v):
    return "" if pd.isna(v) else f"{v*100:.2f}"


with open(os.path.join(HERE, "ci_results.md"), "w", encoding="utf8") as f:
    f.write("# 95% confidence intervals (from reported confusion matrices)\n\n")
    f.write("| Experiment | Metric | n | Value % | Wilson 95% CI | Bootstrap 95% CI |\n|---|---|---|---|---|---|\n")
    for r in res.itertuples():
        w = f"{pct(r.wilson_lo)} to {pct(r.wilson_hi)}" if not pd.isna(r.wilson_lo) else ""
        b = f"{pct(r.boot_lo)} to {pct(r.boot_hi)}" if not pd.isna(r.boot_lo) else ""
        f.write(f"| {r.experiment} | {r.metric} | {r.n} | {pct(r.value)} | {w} | {b} |\n")
    f.write(f"\nForward IMD2020 accuracy vs 50% chance (one-sided binomial): p = {p_chance:.4f}\n\n")
    f.write("# Differences between runs (unpaired two-proportion z-test, Newcombe 95% CI)\n\n")
    f.write("| Comparison | Diff (pp) | 95% CI (pp) | p | Significant at 0.05 |\n|---|---|---|---|---|\n")
    for r in diffs.itertuples():
        f.write(f"| {r.comparison} | {r.diff_pp:+.2f} | {r.diff_lo_pp:+.2f} to {r.diff_hi_pp:+.2f} | {r.p_value:.3g} | {'yes' if r.significant_05 else 'no'} |\n")
print(open(os.path.join(HERE, "ci_results.md"), encoding="utf8").read())
