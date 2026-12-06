#!/usr/bin/env bash
# Reproduce everything. Step 0 needs the full MovieLens 32M folder; skip it if data/ml32m_survey_ratings.csv exists.
set -euo pipefail
cd "$(dirname "$0")"
[ -f data/ml32m_survey_ratings.csv ] || bash 00_filter_movielens.sh "${1:-$HOME/Downloads/ml-32m}"
python3 01_clean_survey.py
python3 02_movielens_stats.py
python3 02b_movielens_vectors.py
python3 03_run_experiments.py --splits 20 --boot 2000   # about 10 minutes
python3 04_make_figures.py
python3 05_f1_dislike.py
python3 06_by_movie_rating.py
