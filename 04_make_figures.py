"""Step 4: figures and a markdown results table for the report (reads results/summary.csv)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
s = pd.read_csv(OUT / "summary.csv")
BASELINES = {"Always Like", "Per-user majority", "Item popularity (survey like rate)", "Item avg rating (MovieLens)"}
BLUE, GRAY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

for grp, tag in (("all", "all"), ("30+ labels", "30plus")):
    d = s[s.group == grp].iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, (col, lo, hi, title) in zip(axes, [
            ("AUC (pooled)", "AUC (pooled) lo", "AUC (pooled) hi", "Pooled AUC (all test ratings)"),
            ("Per-user AUC (mean)", "Per-user AUC lo", "Per-user AUC hi", "Mean within-user AUC (ranks one person's movies)")]):
        y = range(len(d))
        col_c = [GRAY if m in BASELINES else BLUE for m in d.model]
        ax.hlines(list(y), d[lo], d[hi], color=col_c, lw=2)
        ax.scatter(d[col], list(y), color=col_c, s=36, zorder=3, edgecolor="white", linewidth=1.5)
        for yy, v in zip(y, d[col]): ax.text(v, yy + 0.28, f"{v:.3f}", ha="center", fontsize=7, color=INK2)
        ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
        ax.set_title(title, fontsize=9, color=INK, loc="left"); ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_xlim(0.35, 0.95)
    axes[0].set_yticks(range(len(d))); axes[0].set_yticklabels(d.model)
    n = d.n_users.iloc[0]
    fig.suptitle(f"Model comparison, {grp} users (n={n}); dots = mean over 20 per-user 80/20 splits, "
                 f"bars = 95% bootstrap CI over users. Gray = simple baselines.", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / f"auc_comparison_{tag}.png", dpi=200); plt.close(fig)

cols = ["AUC (pooled)", "Per-user AUC (mean)", "Recall Like", "Recall Dislike", "Balanced acc", "Accuracy", "Precision@3"]
md = []
for grp in ("all", "30+ labels"):
    d = s[s.group == grp]
    md.append(f"\n### {grp} users (n={d.n_users.iloc[0]})\n")
    md.append("| Model | " + " | ".join(cols) + " |"); md.append("|" + "---|" * (len(cols) + 1))
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            lo, hi = (("Per-user AUC lo", "Per-user AUC hi") if c.startswith("Per-user") else (c + " lo", c + " hi"))
            cells.append(f"{r[c]:.3f} [{r[lo]:.2f}, {r[hi]:.2f}]")
        md.append(f"| {r.model} | " + " | ".join(cells) + " |")
(OUT / "results_table.md").write_text("\n".join(md) + "\n")
print("wrote figures and results_table.md")
