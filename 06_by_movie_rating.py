"""Step 6: where does personalization help? Split held-out ratings by how well-liked the movie is.

Movies are split into three equal groups (20 each) by their MovieLens 32M average rating. MovieLens
is never used as a label here, so grouping by it can't leak survey answers. Within each group we
compute pooled AUC for every model (mean over the 20 splits, like the main table), a 95% cluster
bootstrap CI over people, and each model's AUC difference vs per-user majority and vs movie
popularity with a two-sided bootstrap p-value (Holm-corrected within this file. Also compares each model with and without the movie similarity features).

Outputs: results/by_movie_rating.csv, results/by_movie_rating_diffs.csv, results/by_movie_rating.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
B = 2000
rng = np.random.default_rng(441)

p = pd.read_csv(OUT / "predictions.csv")
mv = pd.read_csv(HERE / "data" / "survey_movies.csv")[["movieId", "form_label", "mean_rating"]]
p = p.merge(mv, on="movieId")
movie_rating = p.drop_duplicates("movieId").set_index("movieId").mean_rating
cuts = movie_rating.quantile([1 / 3, 2 / 3]).values
GROUPS = [f"Low-rated (< {cuts[0]:.2f})", f"Mid-rated", f"High-rated (> {cuts[1]:.2f})"]
p["group"] = pd.cut(p.mean_rating, [-np.inf, cuts[0], cuts[1], np.inf], labels=GROUPS)

MODELS = ["Movie popularity", "Per-user majority", "Logistic regression", "Random forest",
          "Matrix factorization (collaborative filtering)", "Logistic regression + movie similarity",
          "Random forest + movie similarity"]
SHORT = {m: m.split(" (")[0] for m in MODELS}
LEARNED = [m for m in MODELS if m not in ("Movie popularity", "Per-user majority")]
PAIRS = [(m, ref) for ref in ("Per-user majority", "Movie popularity") for m in LEARNED] + [
    ("Logistic regression + movie similarity", "Logistic regression"),
    ("Random forest + movie similarity", "Random forest")]
users = np.array(sorted(p.user.unique()))
uidx = {u: i for i, u in enumerate(users)}

# For each group x split x model: pairwise win matrix C[pos, neg] (1 win, 0.5 tie) and user ids.
# Weighted AUC with bootstrap user counts w is (w_pos @ C @ w_neg) / (sum w_pos * sum w_neg).
cells = {}
for g in GROUPS:
    for s, d in p[p.group == g].groupby("split"):
        pos, neg = d[d.label == 1], d[d.label == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        up = pos.user.map(uidx).values; un = neg.user.map(uidx).values
        for m in MODELS:
            a, b = pos[m].values[:, None], neg[m].values[None, :]
            cells.setdefault((g, m), []).append((up, un, (a > b) + 0.5 * (a == b)))

def auc_mean(g, m, w):
    vals = []
    for up, un, C in cells[(g, m)]:
        wp, wn = w[up], w[un]
        den = wp.sum() * wn.sum()
        if den > 0:
            vals.append(wp @ C @ wn / den)
    return np.mean(vals)

ones = np.ones(len(users))
W = np.stack([np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)) for _ in range(B)])
boot = {(g, m): np.array([auc_mean(g, m, w) for w in W]) for g in GROUPS for m in MODELS}

rows, diffs = [], []
for g in GROUPS:
    d = p[p.group == g]
    for m in MODELS:
        est = auc_mean(g, m, ones); lo, hi = np.percentile(boot[(g, m)], [2.5, 97.5])
        rows.append({"group": g, "n_movies": d.movieId.nunique(), "dislike_rate": (d.label == 0).mean(),
                     "test_labels_per_split": len(d) / d.split.nunique(), "model": SHORT[m],
                     "AUC (pooled)": est, "lo": lo, "hi": hi})
    for m, ref in PAIRS:
        if True:
            delta = boot[(g, m)] - boot[(g, ref)]
            est = auc_mean(g, m, ones) - auc_mean(g, ref, ones)
            pval = min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean()))
            diffs.append({"group": g, "model": SHORT[m], "vs": SHORT[ref], "AUC diff": est,
                          "lo": np.percentile(delta, 2.5), "hi": np.percentile(delta, 97.5), "bootstrap p": pval})

res = pd.DataFrame(rows); dif = pd.DataFrame(diffs)
order = np.argsort(dif["bootstrap p"].values); k = len(order); holm = np.empty(k); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (k - rank) * dif["bootstrap p"].values[i])); holm[i] = run
dif["bootstrap p (Holm)"] = holm
res.to_csv(OUT / "by_movie_rating.csv", index=False); dif.to_csv(OUT / "by_movie_rating_diffs.csv", index=False)

# Figure: one panel per movie group, same style as 04_make_figures.py.
BLUE, GRAY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
BASELINES = {"Movie popularity", "Per-user majority"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(12, 0.45 * len(MODELS) + 1.4), sharey=True)
names = [SHORT[m] for m in MODELS][::-1]
for ax, g in zip(axes, GROUPS):
    d = res[res.group == g].set_index("model").loc[names]
    y = np.arange(len(d)); col = [GRAY if n in BASELINES else BLUE for n in d.index]
    ax.hlines(y, d.lo, d.hi, color=col, lw=2)
    ax.scatter(d["AUC (pooled)"], y, color=col, s=36, zorder=3, edgecolor="white", linewidth=1.5)
    for yy, v in zip(y, d["AUC (pooled)"]): ax.text(v, yy + 0.28, f"{v:.3f}", ha="center", fontsize=7, color=INK2)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":"); ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_xlim(0.3, 1.0); ax.set_ylim(-0.6, len(d) - 0.1)
    ax.set_title(f"{g}\n{d.n_movies.iloc[0]} movies, {d.dislike_rate.iloc[0]:.1%} Dislike", fontsize=9, color=INK, loc="left")
axes[0].set_yticks(y); axes[0].set_yticklabels(names); axes[1].set_xlabel("Pooled AUC")
fig.suptitle("Pooled AUC by movie group (MovieLens average rating). Mean over 20 splits, bars = 95% bootstrap CI over people. Gray = baselines.",
             fontsize=9, color=INK, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "by_movie_rating.png", dpi=200); plt.close(fig)

pd.set_option("display.width", 200)
print(res.pivot(index="model", columns="group", values="AUC (pooled)").loc[[SHORT[m] for m in MODELS], GROUPS].round(3))
print(dif.round(3).to_string(index=False))
