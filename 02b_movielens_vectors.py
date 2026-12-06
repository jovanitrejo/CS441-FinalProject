"""Step 2b: movie-to-movie taste similarity and taste vectors from MovieLens 32M
(external data, no survey labels).

1. Each MovieLens user's ratings are centered on that user's own average, so a rating means
   "above or below what this person usually gives".
2. Similarity of two movies = cosine of their centered ratings over the users who rated BOTH
   (adjusted cosine, the classic item-based collaborative filtering similarity), shrunk toward 0
   when few people rated both: S_ij * n_ij / (n_ij + 100).
   Two movies are similar when the same people tend to rate both above (or both below) their usual.
3. Taste vectors = the top-K eigenvectors of S scaled by sqrt(eigenvalue): a compact K-number
   summary of each movie's position in "taste space".

Input : data/ml32m_survey_ratings.csv (from step 0), data/ml_item_features.npz (for the movie order)
Output: data/ml_item_vectors.npz with S (movies x movies) and V (movies x K)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

K, SHRINK = 10, 100
HERE = Path(__file__).resolve().parent
D = HERE / "data"
movie_ids = np.load(D / "ml_item_features.npz")["movie_ids"]
r = pd.read_csv(D / "ml32m_survey_ratings.csv", usecols=["userId", "movieId", "rating"])
r = r[r.movieId.isin(movie_ids)]
r = r[r.groupby("userId").movieId.transform("size") >= 2]          # one rating says nothing about relative taste
r["c"] = r.rating - r.groupby("userId").rating.transform("mean")
ui = pd.Index(r.userId.unique()).get_indexer(r.userId)
mi = pd.Index(movie_ids).get_indexer(r.movieId)
shape = (ui.max() + 1, len(movie_ids))
X = csr_matrix((r.c.values, (ui, mi)), shape=shape)                 # centered ratings (0 = not rated)
B = csr_matrix((np.ones(len(r)), (ui, mi)), shape=shape)            # 1 = rated

num = (X.T @ X).toarray()                                            # sum over co-raters of c_i * c_j
sq = (X.multiply(X).T @ B).toarray()                                 # sq[i, j] = sum over co-raters of c_i^2
n_co = (B.T @ B).toarray()                                           # number of co-raters
S = num / np.sqrt(sq * sq.T + 1e-12) * n_co / (n_co + SHRINK)
np.fill_diagonal(S, 1.0)

w, U = np.linalg.eigh(S)
top = np.argsort(-w)[:K]
V = U[:, top] * np.sqrt(np.clip(w[top], 0, None))
np.savez(D / "ml_item_vectors.npz", movie_ids=movie_ids, S=S, V=V, eigenvalues=w[top])

titles = pd.read_csv(D / "survey_movies.csv").set_index("movieId").loc[movie_ids].form_label.values
print(f"similarities for {len(movie_ids)} movies from {len(r):,} ratings by {shape[0]:,} users "
      f"(co-raters per pair: min {int(n_co.min())}, median {int(np.median(n_co))})")
for name in ("Frozen (2013)", "Spider-Man: Into the Spider-Verse (2018)", "Twilight (2008)", "The Dark Knight (2008)"):
    j = list(titles).index(name); s = S[j].copy(); s[j] = -9
    print(f"  closest to {name}: " + ", ".join(f"{titles[k]} ({S[j, k]:.2f})" for k in np.argsort(-s)[:3]))
