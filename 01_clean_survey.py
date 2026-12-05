"""Step 1: clean the Google Form export into a person x movie matrix.

Input : data/survey_responses_anon.csv (Google Form export with names/timestamps removed; see anonymize_survey.py)
Output: data/survey_matrix.csv  (rows = anonymous user ids, cols = movieId; 1=Like, 0=Dislike, blank=Haven't seen)
        data/survey_long.csv    (user, movieId, title, label) one row per seen movie
        data/cleaning_report.txt

Cleaning rules (decided with the team):
  * drop any respondent who marked Like on every one of the 63 movies (straight-lining, not a real
    response; this removes exactly one respondent)
  * drop The Big Lebowski, Palm Springs, Snatch: only 2 of 50 respondents had seen each
  * respondents who entered the same first name are kept as different people: their answers differ on
    24-40% of movies
"""
import re
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE / "data"
DROP_MOVIES = ["The Big Lebowski (1998)", "Palm Springs (2020)", "Snatch (2000)"]

raw = pd.read_csv(D / "survey_responses_anon.csv")
movies = pd.read_csv(D / "survey_movies.csv")
label_to_id = dict(zip(movies.form_label, movies.movieId))

grid = raw.iloc[:, 1:].copy()
grid.columns = [re.search(r"\[(.*)\]$", c).group(1) for c in grid.columns]
missing = set(grid.columns) - set(label_to_id)
assert not missing, f"form columns not in survey_movies.csv: {missing}"

straight_liners = raw.loc[(grid == "Like").all(axis=1), "respondent"].tolist()
keep_rows = ~raw["respondent"].isin(straight_liners)
grid = grid.loc[keep_rows].drop(columns=DROP_MOVIES)
grid = grid.replace({"Like": 1, "Dislike": 0, "Haven't seen": pd.NA}).astype("Float64")
grid.columns = [label_to_id[c] for c in grid.columns]
grid.index = [f"u{i:02d}" for i in range(1, len(grid) + 1)]
grid.index.name = "user"
grid.to_csv(D / "survey_matrix.csv")

long = grid.reset_index().melt(id_vars="user", var_name="movieId", value_name="label").dropna(subset=["label"])
long["movieId"] = long["movieId"].astype(int)
long["label"] = long["label"].astype(int)
long = long.merge(movies[["movieId", "form_label"]].rename(columns={"form_label": "title"}), on="movieId")
long.to_csv(D / "survey_long.csv", index=False)

n_per_user = long.groupby("user").size()
lines = [
    f"raw responses: {len(raw)} people x {raw.shape[1]-1} movies",
    f"dropped respondents (Like on every movie): {straight_liners}",
    f"dropped movies: {DROP_MOVIES}",
    f"clean matrix: {grid.shape[0]} users x {grid.shape[1]} movies",
    f"labels: {len(long)} ({long.label.sum()} Like, {(1-long.label).sum()} Dislike, "
    f"{100*(1-long.label.mean()):.1f}% Dislike); fill = {100*len(long)/grid.size:.1f}%",
    f"labels per user: min {n_per_user.min()}, median {n_per_user.median():.0f}, max {n_per_user.max()}",
    f"users with 30+ labels: {(n_per_user >= 30).sum()}",
    f"users with 0 dislikes: {(long.groupby('user').label.min() == 1).sum()}",
]
(D / "cleaning_report.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
