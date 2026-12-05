# CS 441 Final Project: will this person like this movie?

Reproducible code for the model comparison in our report. Everything runs on a laptop CPU in about 10 minutes.

```
pip install -r requirements.txt
bash run_all.sh /path/to/ml-32m      # or run the five steps below one by one
```

| Step | File | What it does |
|---|---|---|
| 0 | `00_filter_movielens.sh` | Keeps the MovieLens 32M ratings for our 63 survey movies (877 MB to 50 MB). Already done: `data/ml32m_survey_ratings.csv`. |
| (once) | `anonymize_survey.py` | Replaces names with `r01`..`r50` and drops timestamps. Already done; output is `data/survey_responses_anon.csv`. |
| 1 | `01_clean_survey.py` | Google Form export to a person × movie matrix (`data/survey_matrix.csv`, `data/survey_long.csv`, `data/cleaning_report.txt`). |
| 2 | `02_pretrain_movielens.py` | Learns item representations from MovieLens only: rating stats, item-item similarity, 20 SVD item factors (`data/ml_item_features.npz`). |
| 3 | `03_run_experiments.py` | 20 repeated per-user 80/20 holdouts, tuning, metrics, bootstrap CIs, significance tests (`results/`). |
| 4 | `04_make_figures.py` | `results/auc_comparison_*.png` and `results/results_table.md`. |

`models.py` holds all 12 models.

## Data

* **Survey (evaluation data, collected by us):** 50 volunteers answered Like / Dislike / Haven't seen for 63 movies.
* **Cleaning:** dropped one respondent who marked Like on all 63 movies (straight-lining), and The Big Lebowski, Palm Springs and Snatch (seen by only 2 people each). A few respondents entered the same first name, but their answers differ on 24-40% of movies, so they were kept as different people.
* **Clean matrix:** 49 people × 60 movies, 1,505 labels (51% filled), **9.7% Dislike**. Labels per person: 13 to 51, median 30. 25 people have 30+ labels. 8 people never disliked anything.
* **MovieLens 32M (training side information only):** 1.73M ratings from 169,862 MovieLens users on the same 60 movies. It never touches the test set, which is entirely our survey data.
* **Privacy:** the repo only has `data/survey_responses_anon.csv`, where names are replaced by `r01`..`r50` and form timestamps are removed. The cleaned files use `u01`..`u49`. The original export stays on one teammate's machine in `private/` (git-ignored) and is only needed to rerun `anonymize_survey.py`.
* **MovieLens:** the GroupLens license doesn't allow redistributing the ratings, so `data/ml32m_survey_ratings.csv` is git-ignored. Download ml-32m from https://grouplens.org/datasets/movielens/ and run step 0 to rebuild it.

## Evaluation protocol (answers the proposal feedback)

* **Per-user holdout:** for each person, 20% of their labels (stratified by Like/Dislike, at least 1) are held out. This is repeated over **20 random splits** and metrics are averaged over splits.
* **No leakage:** every user-preference feature (like rate, genre affinity, neighbours, latent factors) is rebuilt from the training part of each split. On the training rows themselves, the feature-based models use leave-one-out statistics so a row's own label never enters its features.
* **Model selection:** hyperparameters and the Like/Dislike threshold are chosen on an inner per-user 80/20 split of the training part only (pooled AUC averaged over 2 inner splits; threshold maximizes balanced accuracy).
* **Metrics:**
  * **Pooled AUC** over all held-out ratings.
  * **Mean within-user AUC:** ranks only one person's movies, which is what the app does. It is defined when that person's test part has both a Like and a Dislike. 40 of 49 people have it.
  * **Recall** for each class.
  * **Balanced accuracy** and **accuracy**.
  * **Precision@3:** share of Likes among each person's top-3 ranked held-out movies.
* **Groups:** all 49 people, and the 25 people with 30+ labels (the reviewer's suggested minimum).
* **Significance:**
  * A paired cluster bootstrap over people (2,000 resamples) for pooled-AUC differences.
  * A Wilcoxon signed-rank test on paired within-user AUCs.
  * Both are Holm-corrected over all 66 model pairs (`results/significance_all.csv`, `results/significance_30plus.csv`).

## Models

| Model | Idea |
|---|---|
| Always Like | Majority class |
| Per-user majority | That person's training like rate |
| Item popularity | That movie's like rate among survey training labels |
| Item avg rating (MovieLens) | That movie's mean MovieLens rating; uses no survey labels |
| Logistic regression | Features: genres, year, MovieLens mean/std/count, user like rate, item like rate, user genre affinity. Class-balanced, L2. |
| Random forest | Same features (this was the proposal's main model) |
| User kNN | Baseline (global + user + item bias) plus similarity-weighted residuals of the k most similar survey users |
| Item kNN (survey) | Same baseline plus residuals on the k most similar movies, with similarity from survey labels |
| Item kNN (MovieLens) | Same, but movie-movie similarity is pretrained on MovieLens 32M |
| MF (survey only) | Logistic matrix factorization p = σ(μ + b_u + b_i + p_u·q_i) |
| MF (MovieLens-pretrained) | Same, but q_i are fixed MovieLens SVD factors and the item bias is anchored on the MovieLens mean rating |
| Hybrid | Average percentile rank of LR, item kNN (MovieLens) and MF (MovieLens). Each component is tuned as above. |

Hyperparameters chosen most often (`results/chosen_hyperparams.csv`):

| Model | Most common choice |
|---|---|
| Logistic regression | C = 0.001 (17 of 20 splits; strong regularization) |
| Random forest | min_samples_leaf = 30, depth 2-6 |
| User kNN | k = 30-48 |
| Item kNN (survey) | k = 10-20 |
| Item kNN (MovieLens) | k = 5-20 |
| Both MF models | λ = 1 with k = 5 |

## Results

![AUC comparison](results/auc_comparison_all.png)

Full table with 95% CIs: `results/results_table.md`. 30+ subgroup figure: `results/auc_comparison_30plus.png`.

| Model (all 49 people) | Pooled AUC | Within-user AUC | Recall Like | Recall Dislike | Bal. acc | Acc | P@3 |
|---|---|---|---|---|---|---|---|
| Always Like | 0.500 | 0.500 | 1.000 | 0.000 | 0.500 | 0.905 | 0.930 |
| Per-user majority | 0.738 | 0.500 | 0.708 | 0.653 | 0.681 | 0.702 | 0.930 |
| Item popularity | 0.617 | 0.664 | 0.689 | 0.515 | 0.602 | 0.673 | 0.929 |
| Item avg rating (MovieLens) | 0.618 | 0.641 | 0.695 | 0.457 | 0.576 | 0.672 | 0.929 |
| Logistic regression | 0.788 | 0.682 | 0.747 | 0.631 | 0.689 | 0.737 | 0.938 |
| Random forest | 0.789 | 0.693 | 0.710 | 0.707 | 0.708 | 0.709 | 0.940 |
| User kNN | 0.754 | 0.647 | 0.629 | 0.754 | 0.691 | 0.641 | 0.933 |
| Item kNN (survey) | 0.732 | 0.654 | 0.605 | 0.715 | 0.660 | 0.616 | 0.932 |
| Item kNN (MovieLens) | 0.764 | 0.687 | 0.744 | 0.643 | 0.693 | 0.734 | 0.946 |
| MF (survey only) | 0.779 | 0.693 | 0.747 | 0.660 | 0.703 | 0.739 | 0.938 |
| MF (MovieLens) | 0.771 | 0.678 | 0.716 | 0.706 | 0.711 | 0.715 | 0.937 |
| **Hybrid** | **0.795** | **0.717** | 0.735 | 0.700 | **0.717** | 0.731 | 0.944 |

For the 30+ labels subgroup (25 people), the hybrid is also best: pooled AUC 0.806, within-user AUC 0.782, P@3 0.971.

### What the tests support

1. **Every learned model beats Always Like** on both AUCs. Holm-adjusted p ≤ 0.011 on within-user AUC (bootstrap p < 0.001 on pooled AUC), except item avg rating (p = 0.08).
2. **Personalized models beat the per-user majority baseline at ranking a person's movies.** Per-user majority is fixed at 0.5 within-user, and every personalized model is higher (Holm p ≤ 0.011). Per-user majority does get a decent pooled AUC (0.74), because it knows who dislikes a lot. This is why both AUCs are reported.
3. **On pooled AUC, the top models clearly beat popularity baselines.** The hybrid, LR, RF and MF beat item popularity and MovieLens avg rating by about 0.17 (Holm p < 0.001).
4. **The best models are statistically tied.** Hybrid, LR, RF and MF differ by 0.01-0.03 AUC, and none of these gaps survives Holm correction. The exception: the hybrid beats MF (MovieLens) on pooled AUC (+0.024, 95% CI [0.010, 0.040], Holm p < 0.001).
5. **MovieLens pretraining helps neighbourhood models more than MF.** Item kNN with MovieLens similarities beats item kNN with survey similarities (pooled 0.764 vs 0.732; within-user 0.687 vs 0.654). MovieLens-pretrained MF is no better than survey-only MF.
6. **Accuracy is misleading here.** With 90% Likes, Always Like scores 90.5% accuracy but finds no Dislikes. The proposal's "70% accuracy" target should be replaced by AUC and balanced accuracy / Dislike recall. All learned models reach about 0.70 balanced accuracy, versus 0.50 for Always Like.
7. **Precision@3 is near the ceiling for everyone** (0.93-0.95), because roughly 9 in 10 held-out movies are Likes. The hybrid and item kNN (MovieLens) are highest (0.944-0.946 overall; 0.97-0.99 for 30+ people), but the spread is small.

### Limitations

* 49 people and 146 Dislikes is small. CIs are wide (±0.05-0.07 AUC).
* Within-user AUC exists only for the 40 people who have at least one Dislike in a test part.
* People only rate movies they chose to watch (selection bias). This favors Likes.
