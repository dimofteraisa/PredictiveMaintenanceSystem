import sqlite3

from pdm.config import DB_PATH


def get_connection(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subset TEXT,
            unit_number INTEGER,
            rul_real REAL,
            rul_predicted REAL,
            error_abs REAL,
            model_name TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS metrics_summary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subset TEXT,
            model_name TEXT,
            n_features INTEGER,
            n_test_units INTEGER,
            rmse REAL,
            mae REAL,
            nasa_score REAL,
            crit_rmse REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    existing_cols = [row[1] for row in cursor.execute("PRAGMA table_info(metrics_summary)").fetchall()]
    if "nasa_score" not in existing_cols:
        cursor.execute("ALTER TABLE metrics_summary ADD COLUMN nasa_score REAL")
    if "crit_rmse" not in existing_cols:
        cursor.execute("ALTER TABLE metrics_summary ADD COLUMN crit_rmse REAL")

    conn.commit()
    return conn


def save_results(conn, subset, model_name, n_features, unit_numbers, y_true, y_pred, metrics_dict):
    conn.execute("DELETE FROM predictions WHERE subset = ? AND model_name = ?", (subset, model_name))
    conn.execute("DELETE FROM metrics_summary WHERE subset = ? AND model_name = ?", (subset, model_name))

    records = [
        (
            subset,
            int(unit_id),
            float(real_val),
            round(float(pred_val), 2),
            round(abs(float(real_val) - float(pred_val)), 2),
            model_name
        )
        for unit_id, real_val, pred_val in zip(unit_numbers, y_true, y_pred)
    ]

    conn.executemany("""
        INSERT INTO predictions (subset, unit_number, rul_real, rul_predicted, error_abs, model_name)
        VALUES (?, ?, ?, ?, ?, ?)
    """, records)

    conn.execute("""
        INSERT INTO metrics_summary (subset, model_name, n_features, n_test_units, rmse, mae, nasa_score, crit_rmse)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        subset,
        model_name,
        n_features,
        len(y_true),
        round(metrics_dict["rmse"], 2),
        round(metrics_dict["mae"], 2),
        round(metrics_dict["nasa_score"], 2),
        round(metrics_dict["crit_rmse"], 2)
    ))

    conn.commit()