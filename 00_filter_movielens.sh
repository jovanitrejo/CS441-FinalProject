#!/usr/bin/env bash
# Step 0: keep only the MovieLens 32M ratings for the 63 survey movies (877 MB -> ~50 MB).
# Usage: bash 00_filter_movielens.sh /path/to/ml-32m
set -euo pipefail
ML="${1:-$HOME/Downloads/ml-32m}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/data"
cp "$ML/survey_movies.csv" "$HERE/data/survey_movies.csv"
awk -F, 'NR==FNR{if(FNR>1)ids[$1]=1;next} FNR==1||($2 in ids)' \
    "$ML/survey_movies.csv" "$ML/ratings.csv" > "$HERE/data/ml32m_survey_ratings.csv"
wc -l "$HERE/data/ml32m_survey_ratings.csv"
