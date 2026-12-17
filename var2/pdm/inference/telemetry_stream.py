"""
telemetry_stream.py
-------------------
Procesor backend de telemetrie in timp real (ciclu cu ciclu) pentru orice
masinarie industriala.

Mentine un buffer glisant per utilaj, ruleaza inferenta RUL la fiecare pachet
nou de senzori si persista predictiile + alertele in SQLite (`pdm_database.db`).
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict, deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

import pandas as pd

from pdm.inference.inference_engine import PredictionResult, RULInferenceEngine
from pdm.config import DB_PATH, MODELS_DIR


class TelemetryStreamProcessor:
    """Gestioneaza fluxul continuu de date de la mai multe utilaje simultan."""

    def __init__(
        self,
        machine_type: str,
        model_name: str = "LSTM",
        db_path: str = DB_PATH,
        models_dir: str = MODELS_DIR,
    ) -> None:
        self.engine = RULInferenceEngine(
            machine_type=machine_type,
            model_name=model_name,
            models_dir=models_dir,
        )
        self.db_path = db_path
        # Buffer glisant de lungime maxima = window_size pentru fiecare utilaj
        self.buffers: Dict[str, Deque[Dict[str, float]]] = defaultdict(
            lambda: deque(maxlen=self.engine.window_size)
        )
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """M4: conexiune sqlite sigura la concurenta (timeout + WAL)."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT,
                    machine_type TEXT,
                    model_name TEXT,
                    unit_id TEXT,
                    cycle INTEGER,
                    rul_predicted REAL,
                    status TEXT,
                    recommendation TEXT
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _persist_event(self, res: PredictionResult) -> None:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO telemetry_events (
                    recorded_at, machine_type, model_name, unit_id,
                    cycle, rul_predicted, status, recommendation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    res.machine_type,
                    res.model_name,
                    str(res.unit_id),
                    res.cycle,
                    res.rul_predicted,
                    res.status,
                    res.recommendation,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def ingest_reading(
        self,
        unit_id: str,
        cycle: int,
        sensor_readings: Dict[str, float],
        column_mapping: Optional[Dict[str, str]] = None,
        persist: bool = True,
    ) -> PredictionResult:
        """
        Preia o singura citire de la senzori (ex. un mesaj MQTT/REST),
        actualizeaza buffer-ul utilajului si returneaza imediat RUL + starea.
        """
        mapped_readings = (
            {column_mapping.get(k, k): v for k, v in sensor_readings.items()}
            if column_mapping
            else dict(sensor_readings)
        )
        mapped_readings["time_cycles"] = cycle

        buf = self.buffers[unit_id]
        buf.append(mapped_readings)

        window_df = pd.DataFrame(list(buf))
        result = self.engine.predict_unit(
            window_df,
            unit_id=unit_id,
            cycle_col="time_cycles",
        )
        if persist:
            self._persist_event(result)
        return result

    def get_active_alerts(self, limit: int = 20) -> List[Dict[str, object]]:
        """Returneaza ultimele evenimente ATENTIE sau CRITIC din baza de date."""
        conn = self._connect()
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT recorded_at, machine_type, unit_id, cycle, rul_predicted, status, recommendation
                FROM telemetry_events
                WHERE status IN ('ATENTIE', 'CRITIC')
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            conn.close()


if __name__ == "__main__":
    # Simulare flux live pe pompa industriala antrenata anterior
    import numpy as np

    processor = TelemetryStreamProcessor(
        machine_type="Pompa_Industriala_Hala1",
        model_name="LSTM",
    )

    rng = np.random.default_rng(7)
    total_life = 95
    print("Simulare flux telemetrie live pentru POMPA-LIVE-01:")
    for cycle in range(1, total_life + 1):
        wear = (cycle / total_life) ** 2
        packet = {
            "vibratie_rms": float(1.2 + 3.8 * wear + rng.normal(0, 0.1)),
            "temp_rulment_c": float(58.0 + 34.0 * wear + rng.normal(0, 0.7)),
            "presiune_bar": float(6.5 - 1.9 * wear + rng.normal(0, 0.08)),
            "turatie_rpm": float(1480.0 - 95.0 * wear + rng.normal(0, 5.0)),
        }
        res = processor.ingest_reading("POMPA-LIVE-01", cycle=cycle, sensor_readings=packet)
        if cycle in {1, 20, 50, 70, 85, 95}:
            print(
                f"  Ciclu {cycle:2d}/{total_life} -> RUL Prezis: {res.rul_predicted:5.1f} | "
                f"Stare: {res.status:7s} | Ferestra activa: {res.n_samples_used}/{processor.engine.window_size}"
            )

    alerts = processor.get_active_alerts(limit=3)
    print(f"\nUltimele alerte salvate in SQLite ({len(alerts)}):")
    for a in alerts:
        print(" ", a)