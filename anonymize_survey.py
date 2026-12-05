"""Run ONCE, locally, by whoever holds the raw Google Form export. Not needed to reproduce results.

Reads  : private/survey_responses_raw.csv   (has names + timestamps; git-ignored, never committed)
Writes : data/survey_responses_anon.csv     (Name -> r01..r50 in submission order, Timestamp dropped)
"""
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "private" / "survey_responses_raw.csv"
raw = pd.read_csv(src)
anon = raw.drop(columns=["Timestamp", "Name"])
anon.insert(0, "respondent", [f"r{i:02d}" for i in range(1, len(raw) + 1)])
anon.to_csv(HERE / "data" / "survey_responses_anon.csv", index=False)
print(f"wrote data/survey_responses_anon.csv ({len(anon)} respondents, names and timestamps removed)")
