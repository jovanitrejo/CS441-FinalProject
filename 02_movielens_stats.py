"""Step 2: per-movie rating statistics from MovieLens 32M (external data, no survey labels used).
These are content features for logistic regression and random forest.

Input : data/ml32m_survey_ratings.csv (from step 0), data/survey_matrix.csv (only for the movie list)
Output: data/ml_item_features.npz with mean, std, log_count for the 60 kept movies (survey_matrix column order)
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
movie_ids = [int(c) for c in pd.read_csv(D / "survey_matrix.csv", index_col=0, nrows=0).columns]
r = pd.read_csv(D / "ml32m_survey_ratings.csv", usecols=["movieId", "rating"])
stats = r[r.movieId.isin(movie_ids)].groupby("movieId").rating.agg(["mean", "std", "count"]).loc[movie_ids]
np.savez(D / "ml_item_features.npz", movie_ids=np.array(movie_ids), mean=stats["mean"].values,
         std=stats["std"].values, log_count=np.log(stats["count"].values))
print(f"saved MovieLens stats for {len(movie_ids)} movies from {len(r):,} ratings")
