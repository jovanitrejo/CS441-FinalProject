"""Models compared in the final project. Every model is fit only on the training labels it is given;
features that describe a user (like rate, genre affinity, neighbours, factors) are rebuilt from the
training split each time, so held-out labels never leak into preference features."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Context:
    """Static side information shared by all models (no survey labels inside)."""
    def __init__(self, n_users, n_items, ml, genres, year):
        self.n_users, self.n_items = n_users, n_items
        self.ml = ml                      # dict from ml_item_features.npz
        self.genres = genres              # items x G binary matrix
        self.year = year


def baseline_biases(u, i, y, ctx, lam_i=5.0, lam_u=5.0):
    mu = y.mean()
    bi = np.zeros(ctx.n_items); bu = np.zeros(ctx.n_users)
    np.add.at(bi, i, y - mu); bi /= (np.bincount(i, minlength=ctx.n_items) + lam_i)
    r = y - mu - bi[i]
    np.add.at(bu, u, r); bu /= (np.bincount(u, minlength=ctx.n_users) + lam_u)
    return mu, bu, bi


# ---------------------------------------------------------------- simple baselines
class AlwaysLike:
    name, grid = "Always Like", [{}]
    def __init__(self, ctx): self.ctx = ctx
    def fit(self, u, i, y): return self
    def predict(self, u, i): return np.ones(len(u))


class UserMajority:
    """Each user's training like rate (smoothed to the global rate); predicts that user's majority label."""
    name, grid = "Per-user majority", [{"a": 2.0}]
    def __init__(self, ctx, a=2.0): self.ctx, self.a = ctx, a
    def fit(self, u, i, y):
        g = y.mean(); n = np.bincount(u, minlength=self.ctx.n_users); s = np.bincount(u, y, self.ctx.n_users)
        self.rate = (s + self.a * g) / (n + self.a); return self
    def predict(self, u, i): return self.rate[u]


class ItemPopularity:
    """Movie's training like rate across survey users (smoothed)."""
    name, grid = "Item popularity (survey like rate)", [{"a": 2.0}]
    def __init__(self, ctx, a=2.0): self.ctx, self.a = ctx, a
    def fit(self, u, i, y):
        g = y.mean(); n = np.bincount(i, minlength=self.ctx.n_items); s = np.bincount(i, y, self.ctx.n_items)
        self.rate = (s + self.a * g) / (n + self.a); return self
    def predict(self, u, i): return self.rate[i]


class ItemAvgRating:
    """Movie's average MovieLens 32M rating (external, needs no survey labels)."""
    name, grid = "Item avg rating (MovieLens)", [{}]
    def __init__(self, ctx): self.ctx = ctx
    def fit(self, u, i, y): return self
    def predict(self, u, i): return self.ctx.ml["mean"][i]


# ---------------------------------------------------------------- feature-based classifiers
def make_features(ctx, u_tr, i_tr, y_tr, u, i, loo, a=2.0):
    """Content + user-preference features. When loo=True (rows are the training rows themselves),
    each row's own label is removed from the user/item/genre statistics (leave-one-out)."""
    nU, nI, G = ctx.n_users, ctx.n_items, ctx.genres
    g = y_tr.mean()
    own = y_tr if loo else 0.0
    one = 1.0 if loo else 0.0
    nu = np.bincount(u_tr, minlength=nU)[u] - one; su = np.bincount(u_tr, y_tr, nU)[u] - own
    user_rate = (su + a * g) / (nu + a)
    ni = np.bincount(i_tr, minlength=nI)[i] - one; si = np.bincount(i_tr, y_tr, nI)[i] - own
    item_rate = (si + a * g) / (ni + a)
    # user x genre counts from training rows
    cnt = np.zeros((nU, G.shape[1])); lik = np.zeros((nU, G.shape[1]))
    np.add.at(cnt, u_tr, G[i_tr]); np.add.at(lik, u_tr, G[i_tr] * y_tr[:, None])
    gc = cnt[u] - (G[i] * one); gl = lik[u] - (G[i] * (own[:, None] if loo else 0.0))
    gr = (gl + a * user_rate[:, None]) / (gc + a)           # genre like rate, shrunk to the user's rate
    gi = G[i]
    affinity = (gr * gi).sum(1) / np.maximum(gi.sum(1), 1)
    min_aff = np.where(gi > 0, gr, 9).min(1)
    exposure = (gc * gi).sum(1) / np.maximum(gi.sum(1), 1)
    X = np.column_stack([user_rate, item_rate, affinity, min_aff, np.log1p(exposure),
                         ctx.ml["mean"][i], ctx.ml["std"][i], ctx.ml["log_count"][i], ctx.year[i], gi])
    return X


class FeatureModel:
    def __init__(self, ctx, **kw): self.ctx, self.kw = ctx, kw
    def fit(self, u, i, y):
        self.tr = (u, i, y)
        X = make_features(self.ctx, u, i, y, u, i, loo=True)
        self.clf = self.build(); self.clf.fit(X, y); return self
    def predict(self, u, i):
        X = make_features(self.ctx, *self.tr, u, i, loo=False)
        return self.clf.predict_proba(X)[:, 1]


class LogReg(FeatureModel):
    name = "Logistic regression (genres + MovieLens stats + user prefs)"
    grid = [{"C": c} for c in (0.001, 0.003, 0.01, 0.1, 1.0)]
    def build(self):
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.kw["C"], class_weight="balanced", max_iter=2000))


class RandomForest(FeatureModel):
    name = "Random forest (same features)"
    grid = [{"depth": d, "leaf": l} for d in (2, 3, 6) for l in (3, 10, 30)]
    def build(self):
        return RandomForestClassifier(n_estimators=300, max_depth=self.kw["depth"], min_samples_leaf=self.kw["leaf"],
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=0)


# ---------------------------------------------------------------- collaborative filtering
class UserKNN:
    """User-based kNN on survey labels: baseline (mu+bu+bi) plus similarity-weighted neighbour residuals."""
    name = "User kNN (survey)"
    grid = [{"k": k, "shrink": s} for k in (5, 15, 30, 48) for s in (2.0, 10.0)]
    def __init__(self, ctx, k=10, shrink=5.0): self.ctx, self.k, self.shrink = ctx, k, shrink
    def fit(self, u, i, y):
        c = self.ctx; self.mu, self.bu, self.bi = baseline_biases(u, i, y, c)
        R = np.zeros((c.n_users, c.n_items)); M = np.zeros_like(R)
        R[u, i] = y - (self.mu + self.bu[u] + self.bi[i]); M[u, i] = 1
        num = R @ R.T; den = np.sqrt(np.outer((R**2).sum(1), (R**2).sum(1))) + 1e-9
        co = M @ M.T
        S = num / den * co / (co + self.shrink); np.fill_diagonal(S, 0)
        self.R, self.M, self.S = R, M, S; return self
    def predict(self, u, i):
        out = self.mu + self.bu[u] + self.bi[i]
        for n, (a, b) in enumerate(zip(u, i)):
            raters = np.where(self.M[:, b] > 0)[0]
            if len(raters) == 0: continue
            s = self.S[a, raters]; top = np.argsort(-np.abs(s))[: self.k]
            w = s[top]
            if np.abs(w).sum() > 0: out[n] += (w * self.R[raters[top], b]).sum() / np.abs(w).sum()
        return out


class ItemKNN:
    """Item-based kNN. Similarities come either from survey training labels or from MovieLens 32M (pretrained)."""
    grid = [{"k": k} for k in (5, 10, 20, 40)]
    def __init__(self, ctx, k=10, source="movielens"): self.ctx, self.k, self.source = ctx, k, source
    def fit(self, u, i, y):
        c = self.ctx; self.mu, self.bu, self.bi = baseline_biases(u, i, y, c)
        R = np.zeros((c.n_users, c.n_items)); M = np.zeros_like(R)
        R[u, i] = y - (self.mu + self.bu[u] + self.bi[i]); M[u, i] = 1
        if self.source == "movielens":
            S = c.ml["sim"].copy()
        else:
            num = R.T @ R; den = np.sqrt(np.outer((R**2).sum(0), (R**2).sum(0))) + 1e-9
            co = M.T @ M; S = num / den * co / (co + 5.0); np.fill_diagonal(S, 0)
        self.R, self.M, self.S = R, M, S; return self
    def predict(self, u, i):
        out = self.mu + self.bu[u] + self.bi[i]
        for n, (a, b) in enumerate(zip(u, i)):
            seen = np.where(self.M[a] > 0)[0]
            if len(seen) == 0: continue
            s = self.S[b, seen]; top = np.argsort(-s)[: self.k]; w = np.clip(s[top], 0, None)
            if w.sum() > 0: out[n] += (w * self.R[a, seen[top]]).sum() / w.sum()
        return out


class ItemKNN_ML(ItemKNN):
    name = "Item kNN (MovieLens-pretrained similarity)"
    def __init__(self, ctx, k=10): super().__init__(ctx, k, "movielens")


class ItemKNN_Survey(ItemKNN):
    name = "Item kNN (survey similarity)"
    def __init__(self, ctx, k=10): super().__init__(ctx, k, "survey")


class LogisticMF:
    """Logistic matrix factorisation p(like)=sigmoid(mu + b_u + b_i + p_u.q_i), full-batch Adam.
    pretrained=True: q_i are fixed MovieLens SVD factors and b_i = beta*z(MovieLens mean) + delta_i."""
    def __init__(self, ctx, k=5, lam=1.0, pretrained=False, iters=400, lr=0.05, seed=0):
        self.ctx, self.k, self.lam, self.pre, self.iters, self.lr, self.seed = ctx, k, lam, pretrained, iters, lr, seed
    def fit(self, u, i, y):
        c = self.ctx; rng = np.random.default_rng(self.seed)
        mlz = (c.ml["mean"] - c.ml["mean"].mean()) / c.ml["mean"].std()
        th = {"mu": np.array([np.log(y.mean() / (1 - y.mean()))]), "bu": np.zeros(c.n_users), "bi": np.zeros(c.n_items),
              "beta": np.zeros(1), "P": 0.01 * rng.standard_normal((c.n_users, self.k))}
        Q = c.ml["Q"][:, : self.k] if self.pre else None
        if not self.pre: th["Q"] = 0.1 * rng.standard_normal((c.n_items, self.k))
        m = {k: np.zeros_like(v) for k, v in th.items()}; v2 = {k: np.zeros_like(v) for k, v in th.items()}
        N = len(y)
        for t in range(1, self.iters + 1):
            Qc = Q if self.pre else th["Q"]
            z = th["mu"][0] + th["bu"][u] + th["bi"][i] + th["beta"][0] * mlz[i] + (th["P"][u] * Qc[i]).sum(1)
            e = (sigmoid(z) - y) / N
            gr = {"mu": np.array([e.sum()]), "beta": np.array([(e * mlz[i]).sum()]),
                  "bu": np.bincount(u, e, c.n_users) + 2 * self.lam / N * th["bu"],
                  "bi": np.bincount(i, e, c.n_items) + 2 * self.lam / N * th["bi"]}
            gP = np.zeros_like(th["P"]); np.add.at(gP, u, e[:, None] * Qc[i]); gr["P"] = gP + 2 * self.lam / N * th["P"]
            if not self.pre:
                gQ = np.zeros_like(th["Q"]); np.add.at(gQ, i, e[:, None] * th["P"][u]); gr["Q"] = gQ + 2 * self.lam / N * th["Q"]
            for kk in th:
                m[kk] = 0.9 * m[kk] + 0.1 * gr[kk]; v2[kk] = 0.999 * v2[kk] + 0.001 * gr[kk] ** 2
                th[kk] -= self.lr * (m[kk] / (1 - 0.9**t)) / (np.sqrt(v2[kk] / (1 - 0.999**t)) + 1e-8)
        self.th, self.Q, self.mlz = th, (Q if self.pre else th["Q"]), mlz
        return self
    def predict(self, u, i):
        th = self.th
        return sigmoid(th["mu"][0] + th["bu"][u] + th["bi"][i] + th["beta"][0] * self.mlz[i] + (th["P"][u] * self.Q[i]).sum(1))


class MF_Survey(LogisticMF):
    name = "Matrix factorization (survey only)"
    grid = [{"k": k, "lam": l} for k in (2, 5) for l in (0.1, 0.3, 1.0, 5.0)]
    def __init__(self, ctx, k=5, lam=1.0): super().__init__(ctx, k, lam, pretrained=False)


class MF_ML(LogisticMF):
    name = "Matrix factorization (MovieLens-pretrained item factors)"
    grid = [{"k": k, "lam": l} for k in (2, 5, 10, 20) for l in (0.1, 0.3, 1.0, 5.0)]
    def __init__(self, ctx, k=10, lam=5.0): super().__init__(ctx, k, lam, pretrained=True)


ALL_MODELS = [AlwaysLike, UserMajority, ItemPopularity, ItemAvgRating, LogReg, RandomForest,
              UserKNN, ItemKNN_Survey, ItemKNN_ML, MF_Survey, MF_ML]
