import os
from datetime import datetime
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

from pdm.training.database import get_connection, save_results
from pdm.data.preprocessing import discover_subsets, prepare_subset
from pdm.models.metrics import evaluate_predictions
from pdm.models.checkpointing import save_rf_checkpoint
from pdm.config import PLOTS_DIR

MODEL_NAME = "RandomForest"


def generate_plots(conn, subsets):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for idx, sub in enumerate(subsets[:4]):
        df_sub = pd.read_sql_query(
            "SELECT unit_number, rul_real, rul_predicted FROM predictions "
            "WHERE subset = ? AND model_name = ? ORDER BY unit_number",
            conn, params=(sub, MODEL_NAME)
        )
        metrics = pd.read_sql_query(
            "SELECT rmse, nasa_score FROM metrics_summary WHERE subset = ? AND model_name = ?",
            conn, params=(sub, MODEL_NAME)
        )
        if df_sub.empty:
            continue

        ax = axes[idx]
        df_plot = df_sub.head(60)
        ax.plot(df_plot["unit_number"], df_plot["rul_real"], label="rul real", marker="o", markersize=3)
        ax.plot(df_plot["unit_number"], df_plot["rul_predicted"], label="rul prezis (rf)", marker="x", markersize=3, linestyle="--")
        ax.set_title(f"set {sub} (rmse={metrics['rmse'].iloc[0]:.2f} | nasa s={metrics['nasa_score'].iloc[0]:.0f})")
        ax.set_xlabel("id motor")
        ax.set_ylabel("rul (cicluri)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(PLOTS_DIR, f"comparatie_{MODEL_NAME}_{stamp}.png")
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"\ngrafic salvat in: {output_path}")


if __name__ == "__main__":
    subsets = discover_subsets()
    if not subsets:
        print("nu s-au gasit fisierele nasa c-mapss in folderul 'data/'")
    else:
        conn = get_connection()

        for sub in subsets:
            data = prepare_subset(sub)
            n_feat = len(data["active_features"])
            print(
                f"[{sub}] trasaturi={n_feat} | ferestre train={data['x_win_train'].shape} | "
                f"min_test={data['min_test_len']} (padding={data['padded_count']})"
            )

            model = RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)
            model.fit(data["x_train_rf"], data["y_train_rf"])

            ckpt_path = save_rf_checkpoint(
                estimator=model,
                subset=sub,
                window_size=data["x_win_train"].shape[1],
                active_features=data["active_features"],
                scaler=data.get("scaler"),
                model_name=MODEL_NAME,
            )
            print(f"[{sub}] checkpoint RF salvat in: {ckpt_path}")

            y_pred = model.predict(data["x_test_rf"])

            res = evaluate_predictions(data["y_test"], y_pred)
            print(f"[{sub}] rmse={res['rmse']:.2f} | mae={res['mae']:.2f} | nasa_s={res['nasa_score']:.2f} | crit_rmse={res['crit_rmse']:.2f}\n")

            save_results(conn, sub, MODEL_NAME, n_feat, data["test_units"], data["y_test"], y_pred, res)

        summary = pd.read_sql_query(
            "SELECT subset, model_name, n_features, n_test_units, rmse, mae, nasa_score, crit_rmse FROM metrics_summary ORDER BY subset",
            conn
        )
        print(summary.to_string(index=False))

        generate_plots(conn, subsets)
        conn.close()