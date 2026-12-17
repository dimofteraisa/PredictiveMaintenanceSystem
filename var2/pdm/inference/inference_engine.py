"""
Motor universal de inferenta RUL pentru orice masinarie industriala inregistrata.

Incarca checkpoint-ul salvat (.pt sau .joblib), valideaza prezenta senzorilor
necesari in datele de intrare, aplica normalizarea (din checkpoint sau calibrata
pe datele de referinta ale profilului) si estimeaza Remaining Useful Life (RUL)
impreuna cu nivelul de risc operational.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from pdm.models.checkpointing import load_nn_checkpoint, load_rf_checkpoint
from pdm.models.nn_model import LSTMRegressor
from pdm.data.preprocessing import COL_NAMES, extract_temporal_features
from pdm.config import DATA_DIR, MODELS_DIR, WARN_THRESHOLD, CRIT_THRESHOLD


@dataclass
class PredictionResult:
    """Rezultatul standardizat al unei predictii RUL pentru un utilaj."""

    machine_type: str
    model_name: str
    unit_id: Optional[str | int]
    cycle: Optional[int]
    rul_predicted: float
    status: str          # NORMAL | ATENTIE | CRITIC
    recommendation: str
    n_samples_used: int
    padded_cycles: int


def classify_health_status(
    rul: float,
    warn_threshold: float = WARN_THRESHOLD,
    crit_threshold: float = CRIT_THRESHOLD,
) -> Tuple[str, str]:
    """Clasifica starea utilajului pe baza RUL-ului estimat."""
    if rul <= crit_threshold:
        return (
            "CRITIC",
            "Interventie imediata: programare oprire controlata si inspectie componente critice.",
        )
    if rul <= warn_threshold:
        return (
            "ATENTIE",
            "Monitorizare intensiva: pregatire piese de schimb si planificare mentenanta preventiva.",
        )
    return (
        "NORMAL",
        "Functionare in parametri nominali: continuare monitorizare standard.",
    )


class RULInferenceEngine:
    """
    Motor de inferenta agnostic de tipul echipamentului.

    Functioneaza pe orice masinarie industriala pentru care exista un checkpoint
    antrenat in `models/` si date de intrare care contin coloanele active ale
    senzorilor (vibratii, temperatura, presiune, turatie etc.).
    """

    def __init__(
        self,
        machine_type: str,
        model_name: str = "LSTM",
        models_dir: str | Path = MODELS_DIR,
        data_dir: str | Path = DATA_DIR,
        device: str = "cpu",
        warn_threshold: float = WARN_THRESHOLD,
        crit_threshold: float = CRIT_THRESHOLD,
    ) -> None:
        self.machine_type = machine_type
        self.model_name = model_name
        self.models_dir = Path(models_dir)
        self.data_dir = Path(data_dir)
        self.device = torch.device(device)
        self.warn_threshold = warn_threshold
        self.crit_threshold = crit_threshold

        self.window_size: int = 30
        self.active_features: List[str] = []
        self.scaler: Optional[StandardScaler] = None
        self.model = None
        self.is_neural: bool = model_name in {"LSTM", "BiLSTM"}
        # M1/M2/M5/M6: config per profil, suprascris din checkpoint daca exista
        self.regime_normalizer = None
        self.temporal_features: bool = False
        # praguri implicite din argumente (fallback pentru checkpoint-uri vechi)
        self._default_warn = warn_threshold
        self._default_crit = crit_threshold

        self._load_artifact()

    def _recover_scaler_from_reference_data(self) -> Optional[StandardScaler]:
        """
        Fallback automat: daca checkpoint-ul a fost salvat cu scaler=None,
        reconstruieste StandardScaler din setul de antrenare al profilului.
        """
        train_file = self.data_dir / f"train_{self.machine_type}.txt"
        if not train_file.exists():
            return None

        train_df = pd.read_csv(train_file, sep=r"\s+", header=None, names=COL_NAMES)
        scaler = StandardScaler()
        scaler.fit(train_df[self.active_features].to_numpy(dtype=np.float32))
        return scaler

    def _load_artifact(self) -> None:
        """Incarca modelul, scaler-ul si metadatele senzorilor din checkpoint."""
        if self.is_neural:
            ckpt = load_nn_checkpoint(
                subset=self.machine_type,
                model_name=self.model_name,
                map_location=str(self.device),
                models_dir=str(self.models_dir),
            )
            self.window_size = int(ckpt["window_size"])
            self.active_features = list(ckpt["active_features"])
            self.scaler = ckpt.get("scaler")

            cfg = ckpt.get("model_config", {})
            input_size = int(cfg.get("input_size", len(self.active_features)))
            hidden_size = int(cfg.get("hidden_size", 64))
            num_layers = int(cfg.get("num_layers", 2))
            dropout = float(cfg.get("dropout", 0.2))
            bidirectional = bool(
                cfg.get("bidirectional", self.model_name == "BiLSTM")
            )

            net = LSTMRegressor(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                bidirectional=bidirectional,
            ).to(self.device)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.model = net
        else:
            ckpt = load_rf_checkpoint(
                subset=self.machine_type,
                model_name=self.model_name,
                models_dir=str(self.models_dir),
            )
            self.window_size = int(ckpt["window_size"])
            self.active_features = list(ckpt["active_features"])
            self.scaler = ckpt.get("scaler")
            self.model = ckpt["estimator"]
            # M5: flag feature engineering temporal (fals pentru checkpoint-uri vechi)
            self.temporal_features = bool(ckpt.get("temporal_features", False))

        # M6: normalizator pe regim (None daca regim unic sau checkpoint vechi)
        self.regime_normalizer = ckpt.get("regime_normalizer")
        # M1/M2: praguri per profil din checkpoint, cu fallback la valorile init
        self.warn_threshold = float(ckpt.get("warn_threshold", self._default_warn))
        self.crit_threshold = float(ckpt.get("crit_threshold", self._default_crit))

        # C3: scaler necesar doar daca NU folosim normalizare pe regim
        if self.regime_normalizer is None and self.scaler is None:
            self.scaler = self._recover_scaler_from_reference_data()
        # C3: daca nu exista normalizare pe regim si nici scaler (din checkpoint
        # sau date de referinta), oprim inferenta in loc sa prezicem pe date brute
        if self.regime_normalizer is None and self.scaler is None:
            raise ValueError(
                f"scaler indisponibil pentru profilul '{self.machine_type}' "
                f"({self.model_name}): checkpoint-ul nu contine scaler si nu exista "
                f"date de referinta 'train_{self.machine_type}.txt' in '{self.data_dir}'. "
                f"reantreneaza modelul ca sa salveze scaler-ul in checkpoint sau "
                f"furnizeaza datele de referinta; inferenta pe date nenormalizate ar fi incorecta."
            )

    def validate_and_extract(
        self,
        df: pd.DataFrame,
        column_mapping: Optional[Dict[str, str]] = None,
    ) -> np.ndarray:
        """
        Valideaza ca datele masinariei contin toti senzorii necesari.

        Parameters
        ----------
        df : pd.DataFrame
            Masuratorile recente ale utilajului (ordonate cronologic).
        column_mapping : dict[str, str] | None
            Optional: mapare din numele coloanelor din CSV-ul utilajului
            catre numele asteptate de model (ex. {'temp_ulei': 'sensor_2'}).
        """
        if df.empty:
            raise ValueError("Setul de date de intrare este gol.")

        work_df = df.rename(columns=column_mapping) if column_mapping else df

        missing = [c for c in self.active_features if c not in work_df.columns]
        if missing:
            raise KeyError(
                f"Lipsesc {len(missing)} senzori necesari pentru profilul "
                f"'{self.machine_type}' ({self.model_name}): {missing}"
            )

        subset_df = work_df[self.active_features].copy()
        if subset_df.isna().any().any():
            nan_cols = subset_df.columns[subset_df.isna().any()].tolist()
            raise ValueError(
                f"Exista valori lipsa (NaN) in coloanele senzorilor: {nan_cols}"
            )

        return subset_df.to_numpy(dtype=np.float32)

    def _normalize(self, work_df: pd.DataFrame) -> np.ndarray:
        """
        Aplica normalizarea identica cu antrenarea si intoarce matricea (n, F)
        a trasaturilor active, in ordinea `active_features`.
        M6: daca exista regime_normalizer, normalizeaza conditionat pe regim;
        altfel aplica scaler-ul global z-score.
        """
        if self.regime_normalizer is not None:
            scaled_df = self.regime_normalizer.transform(work_df)
            return scaled_df[self.active_features].to_numpy(dtype=np.float32)
        raw_matrix = work_df[self.active_features].to_numpy(dtype=np.float32)
        return self.scaler.transform(raw_matrix).astype(np.float32)

    def _build_window(self, scaled: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Construieste fereastra (1, T, F) din matricea deja normalizata.
        Daca utilajul are mai putine cicluri decat T, aplica edge-padding la inceput.
        """
        n_rows = scaled.shape[0]
        if n_rows >= self.window_size:
            window = scaled[-self.window_size :]
            padded = 0
        else:
            padded = self.window_size - n_rows
            pad_block = np.repeat(scaled[0:1], repeats=padded, axis=0)
            window = np.vstack([pad_block, scaled])

        return window[np.newaxis, :, :].astype(np.float32), padded

    def predict_unit(
        self,
        df: pd.DataFrame,
        unit_id: Optional[str | int] = None,
        cycle_col: Optional[str] = "time_cycles",
        column_mapping: Optional[Dict[str, str]] = None,
    ) -> PredictionResult:
        """Estimeaza RUL la cel mai recent moment pentru o singura masinarie."""
        work_df = df.copy()
        if cycle_col and cycle_col in work_df.columns:
            work_df = work_df.sort_values(cycle_col).reset_index(drop=True)
            last_cycle = int(work_df[cycle_col].iloc[-1])
        else:
            last_cycle = len(work_df)

        # valideaza prezenta senzorilor si absenta NaN (aplica si column_mapping)
        if column_mapping:
            work_df = work_df.rename(columns=column_mapping)
        self.validate_and_extract(work_df)
        scaled = self._normalize(work_df)
        window_3d, padded = self._build_window(scaled)

        if self.is_neural:
            with torch.no_grad():
                tensor_x = torch.from_numpy(window_3d).to(self.device)
                pred = float(self.model(tensor_x).squeeze().cpu().item())
        else:
            # M5: random forest cu feature engineering temporal daca a fost antrenat asa,
            # altfel foloseste doar ultimul pas temporal al ferestrei
            if self.temporal_features:
                rf_x = extract_temporal_features(window_3d)
            else:
                rf_x = window_3d[:, -1, :]
            pred = float(self.model.predict(rf_x)[0])

        pred = max(0.0, round(pred, 2))
        status, rec = classify_health_status(
            pred,
            warn_threshold=self.warn_threshold,
            crit_threshold=self.crit_threshold,
        )

        return PredictionResult(
            machine_type=self.machine_type,
            model_name=self.model_name,
            unit_id=unit_id,
            cycle=last_cycle,
            rul_predicted=pred,
            status=status,
            recommendation=rec,
            n_samples_used=min(len(work_df), self.window_size),
            padded_cycles=padded,
        )

    def predict_batch_units(
        self,
        df: pd.DataFrame,
        unit_col: str = "unit_number",
        cycle_col: str = "time_cycles",
        column_mapping: Optional[Dict[str, str]] = None,
    ) -> List[PredictionResult]:
        """Evalueaza simultan toate masinariile dintr-un tabel multi-utilaj."""
        if unit_col not in df.columns:
            return [
                self.predict_unit(
                    df, unit_id="UTILAJ-01", cycle_col=cycle_col, column_mapping=column_mapping
                )
            ]

        results: List[PredictionResult] = []
        for uid, group in df.groupby(unit_col, sort=True):
            results.append(
                self.predict_unit(
                    group,
                    unit_id=uid,
                    cycle_col=cycle_col,
                    column_mapping=column_mapping,
                )
            )
        return results


if __name__ == "__main__":
    test_path = os.path.join(DATA_DIR, "test_FD001.txt")
    rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")

    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=COL_NAMES)
    rul_true = pd.read_csv(rul_path, sep=r"\s+", header=None)[0].to_numpy()

    for model_name in ("LSTM", "RandomForest"):
        engine = RULInferenceEngine(machine_type="FD001", model_name=model_name)
        print(
            f"\nMotor inferenta incarcat: {engine.machine_type} | {engine.model_name} "
            f"| T={engine.window_size} | senzori={len(engine.active_features)}"
        )

        preds = engine.predict_batch_units(test_df[test_df["unit_number"] <= 5])
        for res, real_val in zip(preds, rul_true[:5]):
            print(
                f"  Utilaj #{res.unit_id} (ciclu {res.cycle}) -> "
                f"RUL Prezis: {res.rul_predicted:6.2f} | RUL Real: {float(real_val):6.2f} | "
                f"Stare: {res.status}"
            )