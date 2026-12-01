import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
RUL_CAP = 125
WINDOW_SIZE = 30
STEP_SIZE = 1

COL_NAMES = ["unit_number", "time_cycles", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
ALL_FEATURES = ["setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]


def discover_subsets(data_dir=DATA_DIR):
    train_files = glob.glob(os.path.join(data_dir, "train_*.txt"))
    valid = []
    for t_file in sorted(train_files):
        sub = os.path.basename(t_file).replace("train_", "").replace(".txt", "")
        if os.path.exists(os.path.join(data_dir, f"test_{sub}.txt")) and os.path.exists(os.path.join(data_dir, f"RUL_{sub}.txt")):
            valid.append(sub)
    return valid


def build_sliding_windows(df, feature_cols, window_size=WINDOW_SIZE, step_size=STEP_SIZE, is_test=False):
    x_list, y_list = [], []
    padded_units = 0

    for _, unit_df in df.groupby("unit_number", sort=True):
        data = unit_df[feature_cols].values.astype(np.float32)
        seq_len = len(data)

        if seq_len < window_size:
            padded_units += 1
            first_row = np.repeat(data[0:1, :], window_size - seq_len, axis=0)
            data = np.vstack([first_row, data])

        if is_test:
            x_list.append(data[-window_size:])
        else:
            ruls = unit_df["RUL"].values.astype(np.float32)
            if seq_len < window_size:
                ruls = np.concatenate([np.repeat(ruls[0], window_size - seq_len), ruls])
            for end_idx in range(window_size, len(data) + 1, step_size):
                x_list.append(data[end_idx - window_size:end_idx])
                y_list.append(ruls[end_idx - 1])

    x_arr = np.array(x_list, dtype=np.float32)
    y_arr = np.array(y_list, dtype=np.float32) if not is_test else None
    return x_arr, y_arr, padded_units


def prepare_subset(subset, data_dir=DATA_DIR):
    train_df = pd.read_csv(os.path.join(data_dir, f"train_{subset}.txt"), sep=r"\s+", header=None, names=COL_NAMES)
    test_df = pd.read_csv(os.path.join(data_dir, f"test_{subset}.txt"), sep=r"\s+", header=None, names=COL_NAMES)
    rul_truth = pd.read_csv(os.path.join(data_dir, f"RUL_{subset}.txt"), sep=r"\s+", header=None, names=["RUL"])

    # plafonare rul la 125 cicluri doar pe antrenare
    max_cycles = train_df.groupby("unit_number")["time_cycles"].max().rename("max_cycle")
    train_df = train_df.merge(max_cycles, on="unit_number")
    train_df["RUL"] = (train_df["max_cycle"] - train_df["time_cycles"]).clip(upper=RUL_CAP)

    # selectie automata trasaturi active
    stds = train_df[ALL_FEATURES].std()
    active_features = stds[stds > 1e-6].index.tolist()

    # standardizare z-score strict pe train
    scaler = StandardScaler()
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    train_scaled[active_features] = scaler.fit_transform(train_df[active_features])
    test_scaled[active_features] = scaler.transform(test_df[active_features])

    # date tabulare pentru baseline random forest
    test_last = test_scaled.groupby("unit_number").last().reset_index()

    # ferestre glisante pentru modele secventiale (lstm, bilstm)
    x_win_train, y_win_train, _ = build_sliding_windows(train_scaled, active_features, is_test=False)
    x_win_test, _, padded_count = build_sliding_windows(test_scaled, active_features, is_test=True)

    return {
        "active_features": active_features,
        "x_train_rf": train_scaled[active_features].values,
        "y_train_rf": train_scaled["RUL"].values,
        "x_test_rf": test_last[active_features].values,
        "y_test": rul_truth["RUL"].values.astype(float),
        "test_units": test_last["unit_number"].values,
        "x_win_train": x_win_train,
        "y_win_train": y_win_train,
        "x_win_test": x_win_test,
        "padded_count": padded_count,
        "min_test_len": int(test_df.groupby("unit_number").size().min())
    }