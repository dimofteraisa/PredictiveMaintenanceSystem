# compare_models.py
# citeste toate rezultatele din pdm_database.db si genereaza:
#   1. tabel comparativ (consola) cu toate modelele si subsetele
#   2. grafic bar chart comparativ rmse si nasa score
#
# rulare:
#   conda run -n pdm python compare_models.py

import os
from datetime import datetime
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from pdm.training.database import get_connection
from pdm.config import PLOTS_DIR


def compare():
    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT subset, model_name, n_features, n_test_units, rmse, mae, nasa_score, crit_rmse "
        "FROM metrics_summary ORDER BY subset, model_name",
        conn
    )
    conn.close()

    if df.empty:
        print("nu exista rezultate in baza de date.")
        return

    print("\n=== comparatie modele ===\n")
    print(df.to_string(index=False))

    # grafic comparativ rmse per subset
    subsets = sorted(df["subset"].unique())
    models = sorted(df["model_name"].unique())
    n_models = len(models)
    n_subsets = len(subsets)

    x = range(n_subsets)
    bar_width = 0.8 / n_models
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for metric, ax, title in [
        ("rmse", axes[0], "rmse comparativ"),
        ("nasa_score", axes[1], "nasa score comparativ (mai mic = mai bun)")
    ]:
        for i, model in enumerate(models):
            vals = []
            for sub in subsets:
                row = df[(df["subset"] == sub) & (df["model_name"] == model)]
                vals.append(row[metric].values[0] if not row.empty else 0.0)
            offset = (i - n_models / 2 + 0.5) * bar_width
            bars = ax.bar([xi + offset for xi in x], vals,
                          width=bar_width, label=model, color=colors[i % len(colors)])
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=7
                )
        ax.set_xticks(list(x))
        ax.set_xticklabels(subsets)
        ax.set_title(title)
        ax.set_xlabel("subset")
        ax.set_ylabel(metric)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    os.makedirs(PLOTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(PLOTS_DIR, f"comparatie_toate_modelele_{stamp}.png")
    plt.savefig(path, dpi=300)
    plt.close(fig)
    print(f"\ngrafic comparativ salvat in: {path}")


if __name__ == "__main__":
    compare()
