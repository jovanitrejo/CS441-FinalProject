"""Step 2: learn item representations from MovieLens 32M (external data, no survey labels used).

Input : data/ml32m_survey_ratings.csv (from step 0), data/survey_matrix.csv (only for the movie list)
Output: data/ml_item_features.npz with, for the 60 kept movies (same order as survey_matrix columns):
   mean, std, log_count        MovieLens rating statistics
   sim                         item-item adjusted-cosine similarity (ratings centred by user mean)
   Q                           item factors from truncated SVD of the user-centred rating matrix (k=20)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds

HERE = Path(__file__).resolve().parent
D = HERE / "data"
K = 20

movie_ids = [int(c) for c in pd.read_csv(D / "survey_matrix.csv", index_col=0, nrows=0).columns]
r = pd.read_csv(D / "ml32m_survey_ratings.csv", usecols=["userId", "movieId", "rating"])
r = r[r.movieId.isin(movie_ids)]
stats = r.groupby("movieId").rating.agg(["mean", "std", "count"]).loc[movie_ids]

# users with at least 2 of these movies carry co-rating information
r = r[r.groupby("userId").movieId.transform("size") >= 2].copy()
r["c"] = r.rating - r.groupby("userId").rating.transform("mean")
uidx = pd.factorize(r.userId)[0]
iidx = pd.Index(movie_ids).get_indexer(r.movieId)
X = sp.csr_matrix((r.c.values, (uidx, iidx)), shape=(uidx.max() + 1, len(movie_ids)))
print(f"MovieLens users used: {X.shape[0]:,}, ratings: {X.nnz:,}")

G = (X.T @ X).toarray()
norm = np.sqrt(np.diag(G))
sim = G / np.outer(norm, norm)
np.fill_diagonal(sim, 0.0)

U, S, Vt = svds(X.astype(np.float64), k=K)
order = np.argsort(-S)
S, Vt = S[order], Vt[order]
Q = (Vt.T * np.sqrt(S))          # items x K
Q = Q / Q.std(axis=0, keepdims=True)

np.savez(D / "ml_item_features.npz", movie_ids=np.array(movie_ids), mean=stats["mean"].values,
         std=stats["std"].values, log_count=np.log(stats["count"].values), sim=sim, Q=Q, singular_values=S)
print("saved", D / "ml_item_features.npz", "singular values:", np.round(S[:8], 1))
