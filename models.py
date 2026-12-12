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
    """Static side information shared by all models: genres, year, MovieLens rating stats and
    MovieLens movie-to-movie taste similarity (no survey labels)."""
    def __init__(self, n_users, n_items, ml, genres, year, S=None, V=None):
        self.n_users, self.n_items = n_users, n_items
        self.ml = ml                      # dict from ml_item_features.npz
        self.genres = genres              # items x G binary matrix
        self.year = year
        self.S = S                        # items x items MovieLens movie similarity (ml_item_vectors.npz)
        self.V = V                        # items x K MovieLens taste vectors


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
    name, grid = "Movie popularity", [{"a": 2.0}]
    def __init__(self, ctx, a=2.0): self.ctx, self.a = ctx, a
    def fit(self, u, i, y):
        g = y.mean(); n = np.bincount(i, minlength=self.ctx.n_items); s = np.bincount(i, y, self.ctx.n_items)
        self.rate = (s + self.a * g) / (n + self.a); return self
    def predict(self, u, i): return self.rate[i]


# ---------------------------------------------------------------- feature-based classifiers
def similarity_features(ctx, u_tr, i_tr, y_tr, u, i):
    """How similar movie i is (in MovieLens taste space) to the movies this person liked and disliked
    in their TRAINING answers. Movie i itself is always left out (zero diagonal, count minus own), so a
    training row never sees its own label, and a test movie is never in its user's training answers."""
    nU, nI = ctx.n_users, ctx.n_items
    L = np.zeros((nU, nI)); Dk = np.zeros((nU, nI))
    L[u_tr[y_tr == 1], i_tr[y_tr == 1]] = 1; Dk[u_tr[y_tr == 0], i_tr[y_tr == 0]] = 1
    S0 = ctx.S.copy(); np.fill_diagonal(S0, 0.0)
    Lr, Dr, Si = L[u], Dk[u], S0[i]
    own_l, own_d = L[u, i], Dk[u, i]
    n_l = Lr.sum(1) - own_l; n_d = Dr.sum(1) - own_d
    sim_like = (Lr * Si).sum(1) / (n_l + 1)                         # +1: mild shrink toward 0
    sim_dislike = (Dr * Si).sum(1) / (n_d + 1)
    Sm = np.where(np.eye(nI, dtype=bool), -np.inf, ctx.S)[i]
    max_dislike = np.where(Dr > 0, Sm, -np.inf).max(1); max_dislike[~np.isfinite(max_dislike)] = 0.0
    max_like = np.where(Lr > 0, Sm, -np.inf).max(1); max_like[~np.isfinite(max_like)] = 0.0
    return np.column_stack([sim_like, sim_dislike, sim_like - sim_dislike, max_like, max_dislike,
                            (n_d > 0).astype(float), ctx.V[i, :3]])


def make_features(ctx, u_tr, i_tr, y_tr, u, i, loo, a=2.0, similarity=False):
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
    if similarity:
        X = np.column_stack([X, similarity_features(ctx, u_tr, i_tr, y_tr, u, i)])
    return X


class FeatureModel:
    similarity = False
    def __init__(self, ctx, **kw): self.ctx, self.kw = ctx, kw
    def fit(self, u, i, y):
        self.tr = (u, i, y)
        X = make_features(self.ctx, u, i, y, u, i, loo=True, similarity=self.similarity)
        self.clf = self.build(); self.clf.fit(X, y); return self
    def predict(self, u, i):
        X = make_features(self.ctx, *self.tr, u, i, loo=False, similarity=self.similarity)
        return self.clf.predict_proba(X)[:, 1]


class LogReg(FeatureModel):
    name = "Logistic regression"
    grid = [{"C": c} for c in (0.001, 0.003, 0.01, 0.1, 1.0)]
    def build(self):
        return make_pipeline(StandardScaler(), LogisticRegression(C=self.kw["C"], class_weight="balanced", max_iter=2000))


class RandomForest(FeatureModel):
    name = "Random forest"
    grid = [{"depth": d, "leaf": l} for d in (2, 3, 6) for l in (3, 10, 30)]
    def build(self):
        return RandomForestClassifier(n_estimators=300, max_depth=self.kw["depth"], min_samples_leaf=self.kw["leaf"],
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=0)


# ---------------------------------------------------------------- collaborative filtering
class MatrixFactorization:
    """Collaborative filtering: logistic matrix factorisation on the survey labels only.
    p(like) = sigmoid(mu + b_u + b_i + p_u . q_i), L2-regularised, full-batch Adam."""
    name = "Matrix factorization (collaborative filtering)"
    grid = [{"k": k, "lam": l} for k in (2, 5) for l in (0.1, 0.3, 1.0, 5.0)]
    def __init__(self, ctx, k=5, lam=1.0, iters=400, lr=0.05, seed=0):
        self.ctx, self.k, self.lam, self.iters, self.lr, self.seed = ctx, k, lam, iters, lr, seed
    def fit(self, u, i, y):
        c = self.ctx; rng = np.random.default_rng(self.seed)
        th = {"mu": np.array([np.log(y.mean() / (1 - y.mean()))]), "bu": np.zeros(c.n_users), "bi": np.zeros(c.n_items),
              "P": 0.01 * rng.standard_normal((c.n_users, self.k)), "Q": 0.1 * rng.standard_normal((c.n_items, self.k))}
        m = {k: np.zeros_like(v) for k, v in th.items()}; v2 = {k: np.zeros_like(v) for k, v in th.items()}
        N = len(y)
        for t in range(1, self.iters + 1):
            z = th["mu"][0] + th["bu"][u] + th["bi"][i] + (th["P"][u] * th["Q"][i]).sum(1)
            e = (sigmoid(z) - y) / N
            gr = {"mu": np.array([e.sum()]),
                  "bu": np.bincount(u, e, c.n_users) + 2 * self.lam / N * th["bu"],
                  "bi": np.bincount(i, e, c.n_items) + 2 * self.lam / N * th["bi"]}
            gP = np.zeros_like(th["P"]); np.add.at(gP, u, e[:, None] * th["Q"][i]); gr["P"] = gP + 2 * self.lam / N * th["P"]
            gQ = np.zeros_like(th["Q"]); np.add.at(gQ, i, e[:, None] * th["P"][u]); gr["Q"] = gQ + 2 * self.lam / N * th["Q"]
            for kk in th:
                m[kk] = 0.9 * m[kk] + 0.1 * gr[kk]; v2[kk] = 0.999 * v2[kk] + 0.001 * gr[kk] ** 2
                th[kk] -= self.lr * (m[kk] / (1 - 0.9**t)) / (np.sqrt(v2[kk] / (1 - 0.999**t)) + 1e-8)
        self.th = th
        return self
    def predict(self, u, i):
        th = self.th
        return sigmoid(th["mu"][0] + th["bu"][u] + th["bi"][i] + (th["P"][u] * th["Q"][i]).sum(1))


class LogRegSimilarity(LogReg):
    """Logistic regression + movie similarity-similarity features."""
    name, similarity = "Logistic regression + movie similarity", True


class RandomForestSimilarity(RandomForest):
    """Random forest + movie similarity-similarity features."""
    name, similarity = "Random forest + movie similarity", True


ALL_MODELS = [AlwaysLike, UserMajority, ItemPopularity, LogReg, RandomForest, MatrixFactorization,
              LogRegSimilarity, RandomForestSimilarity]
