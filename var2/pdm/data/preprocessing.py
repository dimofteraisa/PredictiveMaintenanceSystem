import os
import glob
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from pdm.config import DATA_DIR, RUL_CAP, WINDOW_SIZE, STEP_SIZE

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


def extract_temporal_features(windows_3d):
    """
    M5: feature engineering temporal pentru modele tabulare (random forest).

    primeste ferestre (N, T, F) si intoarce (N, F*5) cu, per trasatura:
    media, deviatia standard, minimul, maximul si panta (slope) pe fereastra.
    aplicata identic la antrenare si la inferenta (flag salvat in checkpoint).
    """
    if windows_3d.ndim != 3:
        raise ValueError(f"se asteapta tensor 3d (N, T, F), primit: {windows_3d.shape}")
    n, t, f = windows_3d.shape
    mean = windows_3d.mean(axis=1)
    std = windows_3d.std(axis=1)
    mn = windows_3d.min(axis=1)
    mx = windows_3d.max(axis=1)
    # panta = coeficientul liniar al regresiei pe axa timp (pas 0..T-1)
    time_idx = np.arange(t, dtype=np.float32)
    time_centered = time_idx - time_idx.mean()
    denom = float((time_centered ** 2).sum()) or 1.0
    # (N, T, F) x (T,) -> (N, F)
    slope = np.einsum("ntf,t->nf", windows_3d, time_centered) / denom
    return np.concatenate([mean, std, mn, mx, slope], axis=1).astype(np.float32)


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
        # scaler-ul real fit-uit strict pe train, necesar la inferenta
        # (altfel checkpoint-urile c-mapss s-ar salva cu scaler=none)
        "scaler": scaler,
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


# ---------------------------------------------------------------------------
# M6: normalizare conditionata pe regim de operare
# ---------------------------------------------------------------------------
class RegimeNormalizer:
    """
    normalizare z-score conditionata pe regim de operare.

    unele utilaje (si seturile c-mapss fd002/fd004) functioneaza in mai multe
    regimuri (sarcini / altitudini / turatii). un singur scaler global amesteca
    regimurile si strica normalizarea. aceasta clasa grupeaza esantioanele in
    `n_regimes` regimuri prin kmeans pe coloanele de regim (ex. setarile
    operationale) si invata un scaler z-score separat per regim.

    fit se face strict pe train; transform aplica exact aceeasi transformare
    (acelasi kmeans + aceleasi scalere) la validare, test si inferenta.

    este picklabila -> se salveaza direct in checkpoint.
    """

    def __init__(self, regime_cols, feature_cols, n_regimes=6, seed=42):
        self.regime_cols = list(regime_cols)
        self.feature_cols = list(feature_cols)
        self.n_regimes = int(n_regimes)
        self.seed = int(seed)
        self.kmeans = None
        self.scalers = {}   # regime_id -> StandardScaler

    def fit(self, df):
        regime_vals = df[self.regime_cols].to_numpy(dtype=np.float64)
        self.kmeans = KMeans(n_clusters=self.n_regimes, random_state=self.seed, n_init=10)
        labels = self.kmeans.fit_predict(regime_vals)
        feats = df[self.feature_cols].to_numpy(dtype=np.float64)
        for r in range(self.n_regimes):
            mask = labels == r
            sc = StandardScaler()
            if np.any(mask):
                sc.fit(feats[mask])
            else:
                # regim gol: scaler neutru (fara transformare)
                sc.fit(np.zeros((1, len(self.feature_cols))))
            self.scalers[r] = sc
        return self

    def transform(self, df):
        if self.kmeans is None:
            raise ValueError("RegimeNormalizer nu a fost fit-uit inainte de transform.")
        out = df.copy()
        regime_vals = out[self.regime_cols].to_numpy(dtype=np.float64)
        labels = self.kmeans.predict(regime_vals)
        feats = out[self.feature_cols].to_numpy(dtype=np.float64)
        scaled = np.empty_like(feats)
        for r in range(self.n_regimes):
            mask = labels == r
            if np.any(mask):
                scaled[mask] = self.scalers[r].transform(feats[mask])
        out[self.feature_cols] = scaled.astype(np.float32)
        return out