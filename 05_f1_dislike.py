"""Dislike-class F1 for each model, from the saved held-out predictions.

The proposal listed F1 among its metrics. Dislike is the rare class (about 10% of labels),
so F1 is computed treating Dislike as the positive class, per split, then averaged over the
20 splits like every other metric. Output: results/f1_dislike.csv
"""
import pandas as pd

p = pd.read_csv("results/predictions.csv")
models = [c[: -len(" | pred")] for c in p.columns if c.endswith(" | pred")]

def f1_dislike(df, model):
    y = df["label"] == 0
    pred = df[f"{model} | pred"] == 0
    tp = (y & pred).sum()
    fp = (~y & pred).sum()
    fn = (y & ~pred).sum()
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)

rows = []
for model in models:
    per_split = [f1_dislike(g, model) for _, g in p.groupby("split")]
    rows.append({"model": model, "F1 Dislike (mean over splits)": sum(per_split) / len(per_split)})

out = pd.DataFrame(rows)
out.to_csv("results/f1_dislike.csv", index=False)
print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
