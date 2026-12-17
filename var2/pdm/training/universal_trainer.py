"""
universal_trainer.py
--------------------
Pipeline backend agnostic de tipul masinariei industriale.

Primeste orice set de date istoric (CSV sau DataFrame) provenit de la un utilaj
industrial (pompa, compresor, strung CNC, motor electric, turbina etc.),
detecteaza automat senzorii activi (vibratii, temperatura, turatie, presiune),
antreneaza modelul ales (LSTM, BiLSTM sau RandomForest), evalueaza pe un set de
test neatins si salveaza checkpoint-ul complet (inclusiv scaler-ul) in `models/`.

Metodologie (fara data leakage):
- split strict pe `unit_col` in Train / Validation / Test (utilaje distincte);
- alternativ GroupKFold pe utilaje (pentru fabrici cu putine utilaje distincte);
- suport pentru `test_df` separat (ex. protocolul oficial C-MAPSS);
- selectia senzorilor activi si fit-ul StandardScaler se fac exclusiv pe Train;
- plafonarea RUL (`rul_cap`) se aplica doar la antrenare; Val si Test raman reale;
- best_state si early stopping strict pe Validation;
- TrainingReport + logarea SQLite se calculeaza o singura data pe Test.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from pdm.models.checkpointing import save_nn_checkpoint, save_rf_checkpoint
from pdm.models.nn_model import LSTMRegressor
# C5: implementare canonica unica a metricilor, importata din metrics.py
from pdm.models.metrics import compute_nasa_score, compute_critical_rmse
# M5/M6: feature engineering temporal si normalizare pe regim
from pdm.data.preprocessing import extract_temporal_features, RegimeNormalizer
from pdm.config import MODELS_DIR, DB_PATH


@dataclass
class TrainingReport:
    """Rezultatul complet al antrenarii unui profil de masinarie (metrici pe TEST)."""

    machine_type: str
    model_name: str
    checkpoint_path: str
    n_features: int
    active_features: List[str]
    window_size: int
    rmse: float
    mae: float
    nasa_score: float
    crit_rmse: float
    eval_split: str = "test"   # marcheaza explicit ca metrica provine de pe test


def _build_sequences_per_unit(
    df: pd.DataFrame,
    unit_col: str,
    feature_cols: List[str],
    target_col: str,
    window_size: int,
    rul_cap: Optional[float] = 125.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construieste ferestre glisante (N, T, F) fara amestecare intre utilaje."""
    X_list: List[np.ndarray] = []
    y_list: List[float] = []

    for _, group in df.groupby(unit_col, sort=True):
        vals = group[feature_cols].to_numpy(dtype=np.float32)
        targets = group[target_col].to_numpy(dtype=np.float32)
        if rul_cap is not None:
            targets = np.minimum(targets, rul_cap)

        if len(vals) < window_size:
            pad_len = window_size - len(vals)
            vals = np.vstack([np.repeat(vals[0:1], pad_len, axis=0), vals])
            targets = np.concatenate([np.repeat(targets[0], pad_len), targets])

        for i in range(len(vals) - window_size + 1):
            X_list.append(vals[i : i + window_size])
            y_list.append(float(targets[i + window_size - 1]))

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32)


def _select_active_features(
    df: pd.DataFrame, sensor_cols: List[str]
) -> List[str]:
    """
    C4: selecteaza senzorii activi (varianta nenula) STRICT pe setul primit.
    Apelat exclusiv pe train_df, dupa split, pentru a elimina data leakage-ul.
    """
    active = [c for c in sensor_cols if float(df[c].std()) > 1e-6]
    if not active:
        raise ValueError("Niciun senzor activ cu varianta nenula nu a fost gasit pe train.")
    return active


def _split_units_3way(
    units: np.ndarray, seed: int, val_ratio: float, test_ratio: float
) -> Tuple[set, set, set]:
    """Imparte utilajele distincte in train / val / test fara suprapunere."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(units)
    n = len(shuffled)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_test + n_val >= n:
        raise ValueError(
            f"Prea putine utilaje ({n}) pentru split 3-way cu val_ratio={val_ratio}, "
            f"test_ratio={test_ratio}. Foloseste use_group_kfold=True sau un test_df separat."
        )
    test_units = set(shuffled[:n_test])
    val_units = set(shuffled[n_test : n_test + n_val])
    train_units = set(shuffled[n_test + n_val :])
    return train_units, val_units, test_units


def _log_experiment_to_sqlite(
    report: TrainingReport,
    db_path: str = DB_PATH,
    notes: str = "",
) -> None:
    """Salveaza metrica de TEST in baza de date SQLite, marcata cu eval_split."""
    conn = sqlite3.connect(db_path, timeout=30.0)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS universal_experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                machine_type TEXT,
                model_name TEXT,
                n_features INTEGER,
                window_size INTEGER,
                rmse REAL,
                mae REAL,
                nasa_score REAL,
                crit_rmse REAL,
                checkpoint_path TEXT,
                notes TEXT
            )
            """
        )
        # adaugam coloana eval_split daca lipseste (migrare pentru rulari vechi)
        existing = [r[1] for r in cur.execute("PRAGMA table_info(universal_experiments)").fetchall()]
        if "eval_split" not in existing:
            cur.execute("ALTER TABLE universal_experiments ADD COLUMN eval_split TEXT")

        cur.execute(
            """
            INSERT INTO universal_experiments (
                timestamp, machine_type, model_name, n_features, window_size,
                rmse, mae, nasa_score, crit_rmse, checkpoint_path, notes, eval_split
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                report.machine_type,
                report.model_name,
                report.n_features,
                report.window_size,
                report.rmse,
                report.mae,
                report.nasa_score,
                report.crit_rmse,
                report.checkpoint_path,
                notes,
                report.eval_split,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _train_nn(
    X_train, y_train, X_val, y_val,
    input_size, bidirectional, window_size, machine_type, model_name,
    active_features, scaler, epochs, batch_size, lr, models_dir, seed,
    hidden_size=64, num_layers=2, dropout=0.2, patience=7,
    rul_cap=125.0, warn_threshold=50.0, crit_threshold=30.0,
    regime_normalizer=None,
):
    """
    Antreneaza lstm/bilstm: best_state si early stopping strict pe VALIDATION.
    Aliniat cu nn_train.py: Adam, MSELoss, ReduceLROnPlateau, gradient clipping.
    Returneaza (best_state, ckpt_path, best_val_loss).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    net = LSTMRegressor(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
    ).to(device)

    tx_tr = torch.from_numpy(np.ascontiguousarray(X_train)).float().to(device)
    ty_tr = torch.from_numpy(np.ascontiguousarray(y_train)).float().to(device)
    tx_val = torch.from_numpy(np.ascontiguousarray(X_val)).float().to(device)
    ty_val = torch.from_numpy(np.ascontiguousarray(y_val)).float().to(device)
    n_tr = len(tx_tr)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-5
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx_b = perm[start : start + batch_size]
            xb, yb = tx_tr[idx_b], ty_tr[idx_b]
            optimizer.zero_grad()
            # modelul face deja squeeze(-1) intern -> fara dublu squeeze (bug reparat)
            loss = criterion(net(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

        net.eval()
        with torch.no_grad():
            val_loss = 0.0
            for start in range(0, len(tx_val), batch_size):
                xb = tx_val[start : start + batch_size]
                yb = ty_val[start : start + batch_size]
                val_loss += criterion(net(xb), yb).item() * len(xb)
            val_loss /= len(tx_val)

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(f"  epoch {epoch:3d}/{epochs} | val_loss={val_loss:.4f}"
              + (" *" if no_improve == 0 else ""), flush=True)
        if no_improve >= patience:
            print(f"  early stopping la epoca {epoch} (patience={patience})", flush=True)
            break

    net.load_state_dict(best_state)
    ckpt_path = save_nn_checkpoint(
        model_state_dict=best_state,
        subset=machine_type,
        model_name=model_name,
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
        window_size=window_size,
        active_features=active_features,
        scaler=scaler,
        best_val_loss=best_val_loss,
        models_dir=models_dir,
        rul_cap=rul_cap,
        warn_threshold=warn_threshold,
        crit_threshold=crit_threshold,
        regime_normalizer=regime_normalizer,
    )
    return net, device, ckpt_path, best_val_loss


def train_machine_profile(
    df: pd.DataFrame,
    machine_type: str,
    unit_col: str = "unit_number",
    cycle_col: str = "time_cycles",
    target_col: str = "RUL",
    sensor_cols: Optional[List[str]] = None,
    model_name: str = "LSTM",
    window_size: int = 30,
    rul_cap: Optional[float] = 125.0,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    test_df: Optional[pd.DataFrame] = None,
    use_group_kfold: bool = False,
    n_splits: int = 5,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    models_dir: str = MODELS_DIR,
    db_path: str = DB_PATH,
    seed: int = 42,
    # M1/M2: praguri configurabile per profil (salvate in checkpoint)
    warn_threshold: float = 50.0,
    crit_threshold: float = 30.0,
    # M5: feature engineering temporal pentru random forest
    rf_temporal_features: bool = False,
    # M6: normalizare conditionata pe regim de operare (opt-in)
    use_regime_normalization: bool = False,
    regime_cols: Optional[List[str]] = None,
    n_regimes: int = 6,
) -> TrainingReport:
    """
    Antreneaza si salveaza un model de predictie RUL pentru orice masinarie.

    Split-ul se face strict pe `unit_col` (utilaje distincte), niciodata pe randuri,
    pentru a preveni data leakage intre ciclurile aceluiasi utilaj.

    Strategii de evaluare (in ordinea prioritatii):
      1. daca `test_df` este furnizat  -> Train/Val din `df`, Test din `test_df`
         (protocolul oficial C-MAPSS: test separat cu RUL real neplafonat);
      2. daca `use_group_kfold=True`   -> GroupKFold pe utilaje; fold 0 = test,
         restul = train, iar val se extrage din train (utila cand sunt putine utilaje);
      3. altfel                        -> split aleatoriu 3-way pe utilaje.

    best_state si early stopping se fac strict pe VALIDATION.
    TrainingReport si logarea SQLite se calculeaza O SINGURA DATA pe TEST.
    """
    required = {unit_col, cycle_col, target_col}
    missing_req = required - set(df.columns)
    if missing_req:
        raise KeyError(f"Lipsesc coloanele structurale obligatorii: {missing_req}")

    work_df = df.sort_values([unit_col, cycle_col]).reset_index(drop=True).copy()

    if sensor_cols is None:
        excluded = {unit_col, cycle_col, target_col}
        sensor_cols = [
            c for c in work_df.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(work_df[c])
        ]

    # ------------------------------------------------------------------
    # C1: determinarea celor trei seturi de utilaje (train / val / test)
    # ------------------------------------------------------------------
    if test_df is not None:
        # strategia 1: test extern separat (ex. C-MAPSS)
        test_work = test_df.sort_values([unit_col, cycle_col]).reset_index(drop=True).copy()
        units_dev = work_df[unit_col].unique()
        if len(units_dev) < 2:
            raise ValueError("Sunt necesare cel putin 2 utilaje in df pentru train/val.")
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(units_dev)
        n_val = max(1, int(len(shuffled) * val_ratio))
        val_units = set(shuffled[:n_val])
        train_units = set(shuffled[n_val:])
        train_df = work_df[work_df[unit_col].isin(train_units)].copy()
        val_df = work_df[work_df[unit_col].isin(val_units)].copy()
        test_split_df = test_work
        strategy = "test_df_separat"

    elif use_group_kfold:
        # strategia 2: groupkfold pe utilaje (putine utilaje distincte)
        units = work_df[unit_col].to_numpy()
        n_units = work_df[unit_col].nunique()
        k = min(n_splits, n_units)
        if k < 3:
            raise ValueError("GroupKFold necesita cel putin 3 utilaje distincte.")
        gkf = GroupKFold(n_splits=k)
        idx_all = np.arange(len(work_df))
        folds = list(gkf.split(idx_all, groups=units))
        # fold 0 -> test; din restul extragem val = al doilea fold
        test_idx = folds[0][1]
        val_idx = folds[1][1]
        trainval_mask = np.ones(len(work_df), dtype=bool)
        trainval_mask[test_idx] = False
        train_mask = trainval_mask.copy()
        train_mask[val_idx] = False
        train_df = work_df.iloc[train_mask].copy()
        val_df = work_df.iloc[val_idx].copy()
        test_split_df = work_df.iloc[test_idx].copy()
        strategy = f"group_kfold_k={k}"

    else:
        # strategia 3: split aleatoriu 3-way pe utilaje
        units = work_df[unit_col].unique()
        if len(units) < 3:
            raise ValueError(
                "Split 3-way necesita cel putin 3 utilaje distincte. "
                "Foloseste use_group_kfold=True sau furnizeaza test_df."
            )
        train_units, val_units, test_units = _split_units_3way(
            units, seed=seed, val_ratio=val_ratio, test_ratio=test_ratio
        )
        train_df = work_df[work_df[unit_col].isin(train_units)].copy()
        val_df = work_df[work_df[unit_col].isin(val_units)].copy()
        test_split_df = work_df[work_df[unit_col].isin(test_units)].copy()
        strategy = "random_3way"

    # ------------------------------------------------------------------
    # C4: selectia senzorilor activi STRICT pe train (dupa split)
    # ------------------------------------------------------------------
    active_features = _select_active_features(train_df, sensor_cols)

    # M6: normalizare conditionata pe regim (opt-in) sau scaler global
    regime_normalizer = None
    if use_regime_normalization:
        rc = regime_cols
        if rc is None:
            # fallback: coloanele de tip "setting" / "regim" prezente in date
            rc = [c for c in train_df.columns
                  if ("setting" in c.lower() or "regim" in c.lower())
                  and pd.api.types.is_numeric_dtype(train_df[c])]
        if not rc:
            raise ValueError(
                "use_regime_normalization=True dar nu exista coloane de regim. "
                "furnizeaza regime_cols explicit."
            )
        regime_normalizer = RegimeNormalizer(
            regime_cols=rc, feature_cols=active_features,
            n_regimes=n_regimes, seed=seed,
        )
        regime_normalizer.fit(train_df)   # fit STRICT pe train
        train_df = regime_normalizer.transform(train_df)
        val_df = regime_normalizer.transform(val_df)
        test_split_df = regime_normalizer.transform(test_split_df)
        scaler = None   # normalizarea e preluata de regime_normalizer
    else:
        # scaler global z-score, fit DOAR pe train (zero data leakage)
        scaler = StandardScaler()
        train_df[active_features] = scaler.fit_transform(
            train_df[active_features].to_numpy(dtype=np.float32)
        )
        val_df[active_features] = scaler.transform(
            val_df[active_features].to_numpy(dtype=np.float32)
        )
        test_split_df[active_features] = scaler.transform(
            test_split_df[active_features].to_numpy(dtype=np.float32)
        )

    # ferestre: train plafonat, val/test cu RUL real neplafonat pentru evaluare corecta
    X_train, y_train = _build_sequences_per_unit(
        train_df, unit_col, active_features, target_col, window_size, rul_cap=rul_cap
    )
    X_val, y_val = _build_sequences_per_unit(
        val_df, unit_col, active_features, target_col, window_size, rul_cap=None
    )
    X_test, y_test = _build_sequences_per_unit(
        test_split_df, unit_col, active_features, target_col, window_size, rul_cap=None
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    # ------------------------------------------------------------------
    # antrenare + evaluare finala pe TEST
    # ------------------------------------------------------------------
    if model_name in {"LSTM", "BiLSTM"}:
        bidirectional = model_name == "BiLSTM"
        net, device, ckpt_path, _ = _train_nn(
            X_train, y_train, X_val, y_val,
            input_size=len(active_features),
            bidirectional=bidirectional,
            window_size=window_size,
            machine_type=machine_type,
            model_name=model_name,
            active_features=active_features,
            scaler=scaler,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            models_dir=models_dir,
            seed=seed,
            rul_cap=rul_cap,
            warn_threshold=warn_threshold,
            crit_threshold=crit_threshold,
            regime_normalizer=regime_normalizer,
        )
        net.eval()
        with torch.no_grad():
            # fara dublu squeeze: modelul intoarce deja (N,)
            y_pred = net(torch.from_numpy(np.ascontiguousarray(X_test)).float().to(device)).cpu().numpy()

    elif model_name == "RandomForest":
        rf = RandomForestRegressor(
            n_estimators=200, max_depth=16, random_state=seed, n_jobs=-1
        )
        # M5: feature engineering temporal optional (altfel doar ultimul pas)
        if rf_temporal_features:
            rf_x_train = extract_temporal_features(X_train)
            rf_x_test = extract_temporal_features(X_test)
        else:
            rf_x_train = X_train[:, -1, :]
            rf_x_test = X_test[:, -1, :]
        rf.fit(rf_x_train, y_train)
        y_pred = rf.predict(rf_x_test)
        ckpt_path = save_rf_checkpoint(
            estimator=rf,
            subset=machine_type,
            window_size=window_size,
            active_features=active_features,
            scaler=scaler,
            model_name="RandomForest",
            models_dir=models_dir,
            rul_cap=rul_cap,
            warn_threshold=warn_threshold,
            crit_threshold=crit_threshold,
            regime_normalizer=regime_normalizer,
            temporal_features=rf_temporal_features,
        )
    else:
        raise ValueError(f"Model nesuportat: {model_name}. Alege LSTM, BiLSTM sau RandomForest.")

    # metrica finala, o singura data, pe setul de TEST neatins
    y_pred = np.maximum(0.0, np.ravel(y_pred))
    report = TrainingReport(
        machine_type=machine_type,
        model_name=model_name,
        checkpoint_path=ckpt_path,
        n_features=len(active_features),
        active_features=active_features,
        window_size=window_size,
        rmse=round(float(root_mean_squared_error(y_test, y_pred)), 4),
        mae=round(float(mean_absolute_error(y_test, y_pred)), 4),
        nasa_score=round(compute_nasa_score(y_test, y_pred), 2),
        crit_rmse=round(compute_critical_rmse(y_test, y_pred), 4),
        eval_split="test",
    )
    _log_experiment_to_sqlite(report, db_path=db_path, notes=f"strategie_split={strategy}")
    return report


if __name__ == "__main__":
    # Demonstratie backend: set sintetic realist de pompe industriale
    # (vibratii, temperatura rulment, turatie RPM, presiune) si flux complet:
    # antrenare (train/val/test) -> salvare checkpoint cu scaler -> inferenta RUL.
    from pdm.inference.inference_engine import RULInferenceEngine

    rng = np.random.default_rng(123)
    rows = []
    for machine_id in range(1, 26):  # 25 pompe industriale
        life = int(rng.integers(90, 160))
        for cycle in range(1, life + 1):
            wear = (cycle / life) ** 2  # degradare accelerata spre final
            rows.append(
                {
                    "machine_id": f"POMPA-{machine_id:02d}",
                    "cycle": cycle,
                    "vibratie_rms": 1.2 + 3.8 * wear + rng.normal(0, 0.12),
                    "temp_rulment_c": 58.0 + 34.0 * wear + rng.normal(0, 0.8),
                    "presiune_bar": 6.5 - 1.9 * wear + rng.normal(0, 0.08),
                    "turatie_rpm": 1480.0 - 95.0 * wear + rng.normal(0, 6.0),
                    "senzor_constant": 1.0,  # trebuie eliminat automat pe train
                    "RUL": life - cycle,
                }
            )

    factory_df = pd.DataFrame(rows)
    rep = train_machine_profile(
        df=factory_df,
        machine_type="Pompa_Industriala_Hala1",
        unit_col="machine_id",
        cycle_col="cycle",
        target_col="RUL",
        model_name="LSTM",
        window_size=20,
        epochs=20,
    )
    print("\nraport antrenare utilaj nou (metrici pe TEST):", rep)

    # inferenta pe checkpoint-ul nou salvat
    eng = RULInferenceEngine(machine_type="Pompa_Industriala_Hala1", model_name="LSTM")
    sample_pump = factory_df[factory_df["machine_id"] == "POMPA-01"].iloc[:-15]
    pred = eng.predict_unit(sample_pump, unit_id="POMPA-01", cycle_col="cycle")
    print("predictie RUL pe utilaj nou (RUL real = 15):", pred)
