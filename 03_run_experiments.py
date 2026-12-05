"""Step 3: per-user 80/20 holdout comparison of all models, repeated over R random splits.

For every split: each user's labels are split 80/20 (stratified by Like/Dislike within the user).
Hyperparameters and the Like/Dislike threshold are chosen on an inner per-user 80/20 split of the
TRAINING part only; the chosen setting is refit on the full training part and scored on the test part.

Outputs (results/):
  metrics_by_split.csv   every metric, every model, every split, for 'all' users and the '30+' subgroup
  summary.csv            mean and 95% bootstrap CI (users resampled) of each metric
  per_user_auc.csv       within-user AUC per model (test rows pooled over the R splits)
  significance_*.csv     pairwise tests (Wilcoxon signed-rank on per-user AUC, Holm corrected;
                         paired cluster bootstrap on pooled AUC)
  predictions.csv        every test prediction (split, user, movie, label, score per model)
  chosen_hyperparams.csv
Usage: python 03_run_experiments.py [--splits 20] [--boot 2000]
"""
import argparse, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata
from models import ALL_MODELS, Context

HERE = Path(__file__).resolve().parent
D, OUT = HERE / "data", HERE / "results"
OUT.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--splits", type=int, default=20)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--k", type=int, default=3)
args = ap.parse_args()

# ------------------------------------------------------------------ data
long = pd.read_csv(D / "survey_long.csv")
ml = dict(np.load(D / "ml_item_features.npz"))
movies = pd.read_csv(D / "survey_movies.csv").set_index("movieId").loc[ml["movie_ids"]]
users = sorted(long.user.unique())
long["u"] = pd.Index(users).get_indexer(long.user)
long["i"] = pd.Index(ml["movie_ids"]).get_indexer(long.movieId)
genre_list = sorted({g for gs in movies.genres for g in gs.split("|") if g != "IMAX"})
G = np.array([[g in gs.split("|") for g in genre_list] for gs in movies.genres], float)
year = (movies.year.values - 2000) / 10.0
ctx = Context(len(users), len(ml["movie_ids"]), ml, G, year)
n_lab = long.groupby("u").size().reindex(range(len(users))).values
big = n_lab >= 30
print(f"{len(users)} users, {ctx.n_items} movies, {len(long)} labels; {big.sum()} users with 30+ labels")


def per_user_split(df, rng, frac=0.2):
    """Stratified per-user split with stochastic rounding so every class contributes ~frac to test."""
    test = np.zeros(len(df), bool)
    for (_, _), idx in df.groupby(["u", "label"]).indices.items():
        k = int(np.floor(frac * len(idx) + rng.random()))
        test[rng.choice(idx, k, replace=False)] = True
    for _, idx in df.groupby("u").indices.items():        # every user gets >=1 test item
        if not test[idx].any(): test[rng.choice(idx)] = True
    return test


def auc(y, s):
    y = np.asarray(y); pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_threshold(y, s):
    cands = np.unique(s); best, bt = -1, cands.min()
    for t in np.r_[cands, cands.max() + 1]:
        pred = s >= t
        ba = 0.5 * ((pred[y == 1]).mean() + (~pred[y == 0]).mean())
        if ba > best + 1e-12: best, bt = ba, t
    return bt


def pct_rank(s):
    return (rankdata(s) - 0.5) / len(s)


HYBRID = ["Logistic regression (genres + MovieLens stats + user prefs)",
          "Item kNN (MovieLens-pretrained similarity)",
          "Matrix factorization (MovieLens-pretrained item factors)"]
HYBRID_NAME = "Hybrid: mean rank of LR + item kNN (ML) + MF (ML)"


def tune_and_fit(M, tr, inner):
    """Pick hyperparameters by inner-validation pooled AUC (avg of 2 inner splits), then a threshold."""
    best = None
    for hp in M.grid:
        scores, keep = [], None
        for va in inner:
            a, b = tr[~va], tr[va]
            m = M(ctx, **hp).fit(a.u.values, a.i.values, a.label.values.astype(float))
            s = m.predict(b.u.values, b.i.values); scores.append(auc(b.label.values, s))
            if keep is None: keep = (b.label.values, s)
        sc = np.nanmean(scores)
        if best is None or sc > best[0] + 1e-9: best = (sc, hp, keep)
    _, hp, (yv, sv) = best
    thr = best_threshold(yv, sv)
    # rescale threshold to a quantile so it transfers to the refit model's score scale
    q = (sv < thr).mean()
    m = M(ctx, **hp).fit(tr.u.values, tr.i.values, tr.label.values.astype(float))
    s_tr = m.predict(tr.u.values, tr.i.values)
    thr_full = np.quantile(s_tr, q) if 0 < q < 1 else (thr if q == 0 else np.inf)
    return m, hp, thr_full, sv


def metrics(y, s, pred, u, k):
    out = {"AUC (pooled)": auc(y, s),
           "Recall Like": (pred[y == 1] == 1).mean(), "Recall Dislike": (pred[y == 0] == 0).mean(),
           "Accuracy": (pred == y).mean()}
    out["Balanced acc"] = 0.5 * (out["Recall Like"] + out["Recall Dislike"])
    p_at_k = []
    for uu in np.unique(u):
        m = u == uu; order = np.argsort(-s[m], kind="stable")
        p_at_k.append(y[m][order[: min(k, m.sum())]].mean())
    out[f"Precision@{k}"] = np.mean(p_at_k)
    return out


# ------------------------------------------------------------------ main loop
rows, preds, hps = [], [], []
t0 = time.time()
for sp in range(args.splits):
    rng = np.random.default_rng(1000 + sp)
    te_mask = per_user_split(long, rng)
    tr, te = long[~te_mask].reset_index(drop=True), long[te_mask].reset_index(drop=True)
    P = te[["user", "u", "movieId", "label"]].copy(); P["split"] = sp
    inner = [per_user_split(tr, np.random.default_rng(rng.integers(1 << 31))) for _ in range(2)]
    yv = tr.label.values[inner[0]]
    val_scores, test_scores = {}, {}
    for M in ALL_MODELS + ["hybrid"]:
        if M == "hybrid":
            # rank-average of three tuned components; threshold = predicted-Dislike fraction that
            # maximises balanced accuracy on the inner validation split (no test labels used)
            name = HYBRID_NAME
            sv = np.mean([pct_rank(val_scores[n]) for n in HYBRID], 0)
            s = np.mean([pct_rank(test_scores[n]) for n in HYBRID], 0)
            q = (sv < best_threshold(yv, sv)).mean()
            pred = (pct_rank(s) >= q).astype(int); hp = {}
        else:
            name = M.name
            m, hp, thr, sv = tune_and_fit(M, tr, inner)
            s = m.predict(te.u.values, te.i.values)
            pred = (s >= thr).astype(int)
            val_scores[name], test_scores[name] = sv, s
        P[name] = s; P[name + " | pred"] = pred
        hps.append({"split": sp, "model": name, **{k: v for k, v in hp.items()}})
        for grp, gm in (("all", np.ones(len(te), bool)), ("30+ labels", big[te.u.values])):
            r = metrics(te.label.values[gm], s[gm], pred[gm], te.u.values[gm], args.k)
            rows.append({"split": sp, "group": grp, "model": name, **r})
    preds.append(P)
    print(f"split {sp+1}/{args.splits} done ({time.time()-t0:.0f}s)", flush=True)

names = [M.name for M in ALL_MODELS] + [HYBRID_NAME]
res = pd.DataFrame(rows); res.to_csv(OUT / "metrics_by_split.csv", index=False)
pred_df = pd.concat(preds, ignore_index=True); pred_df.to_csv(OUT / "predictions.csv", index=False)
pd.DataFrame(hps).to_csv(OUT / "chosen_hyperparams.csv", index=False)

# ------------------------------------------------------------------ per-user AUC (pooled over splits)
# within each split, AUC over that user's held-out movies (defined only if the user's test part has
# both a Like and a Dislike); then averaged over the splits where it is defined.
pu = []
for uu, g in pred_df.groupby("u"):
    r = {"user": users[uu], "n_labels": n_lab[uu], "splits_with_auc": 0}
    per = {nme: [] for nme in names}
    for _, gs in g.groupby("split"):
        if gs.label.nunique() < 2: continue
        r["splits_with_auc"] += 1
        for nme in names: per[nme].append(auc(gs.label.values, gs[nme].values))
    for nme in names: r[nme] = np.mean(per[nme]) if per[nme] else np.nan
    pu.append(r)
pu = pd.DataFrame(pu); pu.to_csv(OUT / "per_user_auc.csv", index=False)

# ------------------------------------------------------------------ bootstrap CIs (resample users)
# Users are the resampling unit (cluster bootstrap): a resampled user brings all of their test rows
# in every split. Each replicate recomputes every metric per split and averages over splits.
brng = np.random.default_rng(7)
metric_names = [c for c in res.columns if c not in ("split", "group", "model")]
nM = len(names)
blocks = {}   # split -> per-user arrays
for sp, g in pred_df.groupby("split"):
    d = {}
    for uu, gu in g.groupby("u"):
        y = gu.label.values; S = gu[names].values; Pr = gu[[n + " | pred" for n in names]].values
        top = np.argsort(-S, axis=0, kind="stable")[: min(args.k, len(y))]
        d[uu] = dict(y=y, S=S, P=Pr, patk=y[top].mean(0),
                     tpL=((Pr == 1) & (y[:, None] == 1)).sum(0), nL=(y == 1).sum(),
                     tnD=((Pr == 0) & (y[:, None] == 0)).sum(0), nD=(y == 0).sum(),
                     corr=(Pr == y[:, None]).sum(0), n=len(y))
    blocks[sp] = d


def fast_metrics(sample_users):
    acc = {m: np.zeros(nM) for m in metric_names}
    for sp, d in blocks.items():
        us = [d[u] for u in sample_users]
        y = np.concatenate([x["y"] for x in us]); S = np.concatenate([x["S"] for x in us])
        acc["AUC (pooled)"] += np.array([auc(y, S[:, j]) for j in range(nM)])
        nL = sum(x["nL"] for x in us); nD = sum(x["nD"] for x in us); n = sum(x["n"] for x in us)
        rl = sum(x["tpL"] for x in us) / nL; rd = sum(x["tnD"] for x in us) / max(nD, 1)
        acc["Recall Like"] += rl; acc["Recall Dislike"] += rd
        acc["Accuracy"] += sum(x["corr"] for x in us) / n; acc["Balanced acc"] += 0.5 * (rl + rd)
        acc[f"Precision@{args.k}"] += np.mean([x["patk"] for x in us], 0)
    return {m: v / len(blocks) for m, v in acc.items()}


summ, boot_auc = [], {}
for grp, gmask in (("all", np.ones(len(users), bool)), ("30+ labels", big)):
    pool = np.where(gmask)[0]
    point = fast_metrics(pool)
    B = [fast_metrics(brng.choice(pool, len(pool), replace=True)) for _ in range(args.boot)]
    boot_auc[grp] = np.array([bb["AUC (pooled)"] for bb in B])
    sub = pu[gmask[pd.Index(users).get_indexer(pu.user)]]
    pu_boot = np.array([sub[names].iloc[brng.integers(0, len(sub), len(sub))].mean().values for _ in range(args.boot)])
    for j, n in enumerate(names):
        r = {"group": grp, "model": n, "n_users": len(pool)}
        for m in metric_names:
            vals = np.array([bb[m][j] for bb in B])
            r[m] = point[m][j]; r[m + " lo"] = np.nanpercentile(vals, 2.5); r[m + " hi"] = np.nanpercentile(vals, 97.5)
        r["Per-user AUC (mean)"] = sub[n].mean()
        r["Per-user AUC lo"] = np.nanpercentile(pu_boot[:, j], 2.5); r["Per-user AUC hi"] = np.nanpercentile(pu_boot[:, j], 97.5)
        r["users with per-user AUC"] = int(sub[n].notna().sum())
        summ.append(r)
    print(f"bootstrap for {grp} done ({time.time()-t0:.0f}s)", flush=True)
summ = pd.DataFrame(summ); summ.to_csv(OUT / "summary.csv", index=False)

# ------------------------------------------------------------------ significance
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, idx in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[idx])); adj[idx] = run
    return adj

for grp, gmask in (("all", np.ones(len(users), bool)), ("30+ labels", big)):
    sub = pu[gmask[pd.Index(users).get_indexer(pu.user)]]
    rows_w = []
    for a, b in itertools.combinations(names, 2):
        d = (sub[a] - sub[b]).dropna()
        p = wilcoxon(d).pvalue if (d != 0).sum() > 0 else 1.0
        diff = boot_auc[grp][:, names.index(a)] - boot_auc[grp][:, names.index(b)]
        pb = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        rows_w.append({"model A": a, "model B": b, "mean per-user AUC A-B": d.mean(), "n users": len(d),
                       "wilcoxon p": p, "pooled AUC A-B": summ.query("group==@grp and model==@a")["AUC (pooled)"].item()
                       - summ.query("group==@grp and model==@b")["AUC (pooled)"].item(),
                       "bootstrap p (pooled AUC)": pb,
                       "pooled AUC diff 95% CI": f"[{np.percentile(diff,2.5):.3f}, {np.percentile(diff,97.5):.3f}]"})
    W = pd.DataFrame(rows_w)
    W["wilcoxon p (Holm)"] = holm(W["wilcoxon p"]); W["bootstrap p (Holm)"] = holm(W["bootstrap p (pooled AUC)"])
    W.to_csv(OUT / f"significance_{'all' if grp=='all' else '30plus'}.csv", index=False)

print(f"finished in {time.time()-t0:.0f}s")
