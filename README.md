# CS 441 Final Project: will this person like this movie?

Reproducible code for the model comparison in our report. Everything runs on a laptop CPU in about 8 minutes.

```
pip install -r requirements.txt
bash run_all.sh /path/to/ml-32m      # or run the steps below one by one
```

| Step | File | What it does |
|---|---|---|
| 0 | `00_filter_movielens.sh` | Keeps the MovieLens 32M ratings for our 63 survey movies (877 MB to 50 MB). Already done: `data/ml32m_survey_ratings.csv`. |
| (once) | `anonymize_survey.py` | Replaces names with `r01`..`r50` and drops timestamps. Already done; output is `data/survey_responses_anon.csv`. |
| 1 | `01_clean_survey.py` | Google Form export to a person × movie matrix (`data/survey_matrix.csv`, `data/survey_long.csv`, `data/cleaning_report.txt`). |
| 2 | `02_movielens_stats.py` | Each movie's MovieLens average rating, rating spread and number of ratings (`data/ml_item_features.npz`). These are input features for LR and RF. |
| 3 | `03_run_experiments.py` | 20 repeated per-user 80/20 holdouts, tuning, metrics, bootstrap CIs, significance tests (`results/`). |
| 4 | `04_make_figures.py` | `results/auc_comparison_*.png` and `results/results_table.md`. |
| 5 | `05_f1_dislike.py` | Dislike-class F1 for each model from the saved predictions (`results/f1_dislike.csv`). |

`models.py` holds the six models.

## Data

* **Survey (evaluation data, collected by us):** 50 volunteers answered Like / Dislike / Haven't seen for 63 movies.
* **Cleaning:** dropped one respondent who marked Like on all 63 movies (straight-lining), and The Big Lebowski, Palm Springs and Snatch (seen by only 2 people each). A few respondents entered the same first name, but their answers differ on 24-40% of movies, so they were kept as different people.
* **Clean matrix:** 49 people × 60 movies, 1,505 labels (51% filled), **9.7% Dislike**. Labels per person: 13 to 51, median 30. 25 people have 30+ labels. 8 people never disliked anything.
* **MovieLens 32M (features only):** 1.8M MovieLens ratings of the same 60 movies give each movie an average rating, spread and popularity. No MovieLens user is ever in the test set, which is entirely our survey data.
* **Changes from the proposal:**
  * **Movies only.** The proposal covered movies and video games. MovieLens has no games, and the reviewer suggested focusing on one domain, so we dropped games.
  * **MovieLens supplies movie features, not training users.** The proposal planned to use MovieLens ratings for training. Instead, MovieLens only gives each movie 3 features (average rating, spread, count). No MovieLens user is used for training, and matrix factorization learns from survey answers alone. MovieLens users rate on a 0.5-5 star scale instead of Like/Dislike and share no people with our survey, so per-movie summaries were the cleanest way to bring in that information. This also answers the reviewer's question about how the two datasets combine.
* **Privacy:** the repo only has `data/survey_responses_anon.csv`, where names are replaced by `r01`..`r50` and form timestamps are removed. The cleaned files use `u01`..`u49`. The original export stays on one teammate's machine in `private/` (git-ignored) and is only needed to rerun `anonymize_survey.py`.
* **MovieLens:** the GroupLens license doesn't allow redistributing the ratings, so `data/ml32m_survey_ratings.csv` is git-ignored. Download ml-32m from https://grouplens.org/datasets/movielens/ and run step 0 to rebuild it.

## Evaluation protocol (answers the proposal feedback)

* **Per-user holdout:** for each person, 20% of their labels (stratified by Like/Dislike, at least 1) are held out. This is repeated over **20 random splits** and metrics are averaged over splits.
* **No leakage:** every user-preference feature (like rate, genre affinity, latent factors) is rebuilt from the training part of each split. On the training rows themselves, the feature-based models use leave-one-out statistics so a row's own label never enters its features.
* **Model selection:** hyperparameters and the Like/Dislike threshold are chosen on an inner per-user 80/20 split of the training part only (pooled AUC averaged over 2 inner splits; threshold maximizes balanced accuracy).
* **Metrics:**
  * **Pooled AUC** over all held-out ratings.
  * **Mean within-user AUC:** ranks only one person's movies, which is what the app does. It is defined when that person's test part has both a Like and a Dislike. 40 of 49 people have it.
  * **Recall** for each class.
  * **F1 on the Dislike class:** the proposal listed F1. Dislike is the rare class, so it is treated as the positive class here.
  * **Balanced accuracy** and **accuracy**.
  * **Precision@3:** share of Likes among each person's top-3 ranked held-out movies.
* **Groups:** all 49 people, and the 25 people with 30+ labels (the reviewer's suggested minimum).
* **Significance:**
  * A paired cluster bootstrap over people (2,000 resamples) for pooled-AUC differences.
  * A Wilcoxon signed-rank test on paired within-user AUCs.
  * Both are Holm-corrected over all 15 model pairs (`results/significance_all.csv`, `results/significance_30plus.csv`).

## Models

The proposal used logistic regression as the simple baseline and random forest as the proposed approach. Following the reviewer's feedback, we added three simpler reference baselines and one collaborative filtering model.

| Model | Role | Idea |
|---|---|---|
| Always Like | Baseline | Predicts the majority class for everyone |
| Per-user majority | Baseline | That person's own like rate from their training answers |
| Movie popularity | Baseline | That movie's like rate among all survey training answers |
| Logistic regression | Simple baseline (from proposal) | Features: the movie's genres and year, its MovieLens average rating, spread and count, the person's like rate, the movie's survey like rate, and the person's like rate for the movie's genres. Class-balanced, L2. |
| Random forest | Proposed approach (from proposal) | Same features |
| Matrix factorization | Collaborative filtering (added after reviewer feedback) | Learns a small taste vector for each person and a matching vector for each movie from the survey answers alone: p(like) = σ(μ + b_person + b_movie + taste·movie). Needs no genres or MovieLens. |

Hyperparameters chosen most often across the 20 splits (`results/chosen_hyperparams.csv`):

| Model | Most common choice |
|---|---|
| Logistic regression | C = 0.001 (17 of 20 splits; strong regularization) |
| Random forest | 300 trees, min_samples_leaf = 30, depth 2-6 |
| Matrix factorization | 2 latent factors, L2 λ = 1-5 |

## Results

![AUC comparison](results/auc_comparison_all.png)

Full table with 95% CIs: `results/results_table.md`. 30+ subgroup figure: `results/auc_comparison_30plus.png`.

| Model (all 49 people) | Pooled AUC | Within-user AUC | Recall Like | Recall Dislike | F1 Dislike | Bal. acc | Acc | P@3 |
|---|---|---|---|---|---|---|---|---|
| Always Like | 0.500 | 0.500 | 1.000 | 0.000 | 0.000 | 0.500 | 0.905 | 0.930 |
| Per-user majority | 0.738 | 0.500 | 0.708 | 0.653 | 0.299 | 0.681 | 0.702 | 0.930 |
| Movie popularity | 0.617 | 0.664 | 0.689 | 0.515 | 0.235 | 0.602 | 0.673 | 0.929 |
| Logistic regression | 0.788 | 0.682 | 0.747 | 0.631 | **0.327** | 0.689 | 0.737 | 0.938 |
| **Random forest** | **0.789** | **0.693** | 0.710 | 0.707 | 0.325 | **0.708** | 0.709 | **0.940** |
| Matrix factorization | 0.776 | 0.669 | 0.664 | 0.717 | 0.300 | 0.690 | 0.669 | 0.933 |

For the 25 people with 30+ labels, the order is the same. Random forest scores a pooled AUC of 0.792, a within-user AUC of 0.746 and P@3 of 0.961.

### What the tests support

All p-values below are Holm-corrected over the 15 model pairs.

1. **All three models beat Always Like** on both AUCs (p ≤ 0.001).
2. **On pooled AUC, all three models beat movie popularity** by about 0.16-0.17 (bootstrap p < 0.001).
3. **At ranking one person's movies, all three beat per-user majority** (Wilcoxon p ≤ 0.001). Per-user majority can't rank a person's movies at all (within-user AUC 0.5). It still gets a decent pooled AUC (0.74) because it knows who dislikes a lot. That is why both AUCs are reported.
4. **Logistic regression, random forest and matrix factorization are statistically tied.** They differ by 0.01-0.02 AUC, and no pair is significant (all p ≥ 0.79). Random forest is highest on most metrics, so it is our final choice, but the data can't separate it from the other two.
5. **Movie popularity is a strong ranker within a person.** Its within-user AUC (0.66) is not significantly below the three models (0.67-0.69). Most people agree on which of these movies are good, so personal taste adds only a little on top of popularity at this sample size.
6. **Accuracy is misleading here.** With 90% Likes, Always Like scores 90.5% accuracy but finds no Dislikes. The proposal's "70% accuracy" target should be replaced by AUC and balanced accuracy / Dislike recall. All three models reach about 0.69-0.71 balanced accuracy, versus 0.50 for Always Like.
7. **Dislike F1 is low for every model (0.30-0.33)** even though Dislike recall is about 0.65-0.72. With only about 1 Dislike per 10 labels, catching most Dislikes means flagging some Likes too, so Dislike precision stays around 0.2. F1 doesn't separate the three models, so it is reported for completeness and not used for model choice.
8. **Precision@3 is near the ceiling for everyone** (0.93-0.94), because roughly 9 in 10 held-out movies are Likes.

### Limitations

* 49 people and 146 Dislikes is small. CIs are wide (±0.05-0.07 AUC).
* Within-user AUC exists only for the 40 people who have at least one Dislike in a test part.
* People only rate movies they chose to watch (selection bias). This favors Likes.
* The model needs a few answers from a person before it can personalize. A brand-new person gets the popularity ranking.
