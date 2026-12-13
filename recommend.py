"""Interactive demo for CS441-FinalProject-Eldiar-1. Place beside models.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from models import Context, RandomForestSimilarity

D = Path(__file__).resolve().parent / 'data'
long = pd.read_csv(D / 'survey_long.csv')
with np.load(D / 'ml_item_features.npz') as f:
    ml = dict(f)
with np.load(D / 'ml_item_vectors.npz') as f:
    assert np.array_equal(f['movie_ids'], ml['movie_ids'])
    S, V = f['S'], f['V']
movies = pd.read_csv(D / 'survey_movies.csv').set_index('movieId').loc[ml['movie_ids']]
users = sorted(long.user.unique())
new_user = len(users)
genres = sorted({g for gs in movies.genres for g in gs.split('|') if g != 'IMAX'})
G = np.array([[g in gs.split('|') for g in genres] for gs in movies.genres], float)
ctx = Context(new_user + 1, len(movies), ml, G, (movies.year.values - 2000)/10, S=S, V=V)
u = pd.Index(users).get_indexer(long.user)
i = pd.Index(ml['movie_ids']).get_indexer(long.movieId)
y = long.label.to_numpy(dtype=float)
print('Movie list:')
for j, title in enumerate(movies.form_label, 1):
    print(f'{j:2}. {title}')
def read_list(prompt):
    while True:
        try:
            vals = {int(x.strip()) - 1 for x in input(prompt).split(',') if x.strip()}
            if any(x < 0 or x >= len(movies) for x in vals):
                raise ValueError
            return vals
        except ValueError:
            print('Enter comma-separated movie numbers from the list.')
while True:
    liked = read_list('Movies you liked (numbers, comma-separated): ')
    disliked = read_list('Movies you disliked (numbers, comma-separated): ')
    if liked & disliked:
        print('A movie cannot be both liked and disliked. Try again.')
    elif not (liked or disliked):
        print('Please provide at least one rating.')
    else:
        break
seen = liked | disliked
candidates = np.array(sorted(set(range(len(movies))) - seen), dtype=int)
if not len(candidates):
    print('No unrated movies remain.')
    raise SystemExit
rated = np.array(sorted(seen), dtype=int)
# Refit on historical labels plus the new user's supplied preferences.
model = RandomForestSimilarity(ctx, depth=6, leaf=3)
model.fit(np.r_[u, np.full(len(rated), new_user, dtype=int)], np.r_[i, rated], np.r_[y, [float(j in liked) for j in rated]])
scores = model.predict(np.full(len(candidates), new_user, dtype=int), candidates)
print('\nYour top recommendations (ranking scores, not calibrated probabilities):')
for rank, pos in enumerate(np.argsort(-scores)[:5], 1):
    print(f'{rank}. {movies.iloc[candidates[pos]].form_label} — {scores[pos]:.3f}')
