"""
api_service.py
--------------
Strat REST API (FastAPI) pentru backend-ul universal de mentenanta predictiva.

Expune:
- GET  /machines          : listeaza profilurile de masinarii si modelele din models/
- POST /predict/rul       : calculeaza RUL pentru un istoric JSON trimis direct
- POST /telemetry/ingest  : preia o citire live (ciclu cu ciclu) si salveaza alertele
- GET  /alerts            : returneaza ultimele alerte ATENTIE / CRITIC din SQLite
- POST /machines/train    : antreneaza un profil nou dintr-un fisier CSV incarcat
"""

from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from pdm.inference.inference_engine import RULInferenceEngine
from pdm.inference.telemetry_stream import TelemetryStreamProcessor
from pdm.training.universal_trainer import train_machine_profile
from pdm.models.checkpointing import sanitize_machine_type
from pdm.config import MODELS_DIR, DB_PATH

app = FastAPI(
    title="PdM Universal RUL Backend API",
    version="0.1.0-alpha",
    description=(
        "Backend agnostic de tipul echipamentului pentru mentenanta predictiva: "
        "antrenare pe orice masinarie industriala, inferenta RUL si ingestie telemetrie live."
    ),
)

# Cache in memorie pentru motoarele de inferenta si procesoarele de flux
_engines: Dict[str, RULInferenceEngine] = {}
_processors: Dict[str, TelemetryStreamProcessor] = {}


def _get_engine(machine_type: str, model_name: str) -> RULInferenceEngine:
    machine_type = sanitize_machine_type(machine_type)
    key = f"{machine_type}::{model_name}"
    if key not in _engines:
        _engines[key] = RULInferenceEngine(
            machine_type=machine_type,
            model_name=model_name,
            models_dir=MODELS_DIR,
        )
    return _engines[key]


def _get_processor(machine_type: str, model_name: str) -> TelemetryStreamProcessor:
    machine_type = sanitize_machine_type(machine_type)
    key = f"{machine_type}::{model_name}"
    if key not in _processors:
        _processors[key] = TelemetryStreamProcessor(
            machine_type=machine_type,
            model_name=model_name,
            db_path=DB_PATH,
            models_dir=MODELS_DIR,
        )
    return _processors[key]


# ---------------------------------------------------------------------------
# Scheme Pydantic (contractele de intrare REST)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    machine_type: str = Field(..., example="Pompa_Industriala_Hala1")
    model_name: str = Field(default="LSTM", example="LSTM")
    unit_id: str = Field(default="UTILAJ-01")
    cycle_col: Optional[str] = Field(default="time_cycles")
    column_mapping: Optional[Dict[str, str]] = None
    readings: List[Dict[str, float]] = Field(
        ..., description="Lista cronologica de masuratori ale senzorilor."
    )


class TelemetryIngestRequest(BaseModel):
    machine_type: str = Field(..., example="Pompa_Industriala_Hala1")
    model_name: str = Field(default="LSTM", example="LSTM")
    unit_id: str = Field(..., example="POMPA-LIVE-01")
    cycle: int = Field(..., example=1)
    sensor_readings: Dict[str, float] = Field(
        ...,
        example={
            "vibratie_rms": 1.25,
            "temp_rulment_c": 58.4,
            "presiune_bar": 6.45,
            "turatie_rpm": 1478.0,
        },
    )
    column_mapping: Optional[Dict[str, str]] = None
    persist: bool = True


# ---------------------------------------------------------------------------
# Endpoint-uri REST
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> Dict[str, object]:
    """ruta root: status scurt si legaturi utile (docs, health)."""
    return {
        "service": "PdM Universal RUL Backend API",
        "version": "0.1.0-alpha",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "machines": "/machines",
    }


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "version": "0.1.0-alpha"}


@app.get("/machines")
def list_machines() -> Dict[str, List[Dict[str, object]]]:
    p = Path(MODELS_DIR)
    if not p.exists():
        return {"profiles": []}

    profiles: List[Dict[str, object]] = []
    for f in sorted(p.iterdir()):
        if f.suffix not in {".pt", ".joblib"} or "_" not in f.stem:
            continue
        machine_type, model_name = f.stem.rsplit("_", 1)
        try:
            eng = _get_engine(machine_type, model_name)
            profiles.append(
                {
                    "machine_type": machine_type,
                    "model_name": model_name,
                    "window_size": eng.window_size,
                    "n_features": len(eng.active_features),
                    "active_features": eng.active_features,
                }
            )
        except Exception as exc:
            profiles.append(
                {
                    "machine_type": machine_type,
                    "model_name": model_name,
                    "error": str(exc),
                }
            )
    return {"profiles": profiles}


@app.post("/predict/rul")
def predict_rul(req: PredictRequest) -> Dict[str, object]:
    try:
        engine = _get_engine(req.machine_type, req.model_name)
        df = pd.DataFrame(req.readings)
        result = engine.predict_unit(
            df,
            unit_id=req.unit_id,
            cycle_col=req.cycle_col,
            column_mapping=req.column_mapping,
        )
        return asdict(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/telemetry/ingest")
def ingest_telemetry(req: TelemetryIngestRequest) -> Dict[str, object]:
    try:
        processor = _get_processor(req.machine_type, req.model_name)
        result = processor.ingest_reading(
            unit_id=req.unit_id,
            cycle=req.cycle,
            sensor_readings=req.sensor_readings,
            column_mapping=req.column_mapping,
            persist=req.persist,
        )
        return asdict(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/alerts")
def get_alerts(
    machine_type: str = "Pompa_Industriala_Hala1",
    model_name: str = "LSTM",
    limit: int = 20,
) -> Dict[str, object]:
    try:
        processor = _get_processor(machine_type, model_name)
        alerts = processor.get_active_alerts(limit=limit)
        return {"count": len(alerts), "alerts": alerts}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/machines/train")
async def train_machine_endpoint(
    file: UploadFile = File(...),
    machine_type: str = Form(...),
    unit_col: str = Form("unit_number"),
    cycle_col: str = Form("time_cycles"),
    target_col: str = Form("RUL"),
    model_name: str = Form("LSTM"),
    window_size: int = Form(20),
    epochs: int = Form(20),
) -> Dict[str, object]:
    try:
        # M3: validam machine_type inainte de a scrie orice fisier
        machine_type = sanitize_machine_type(machine_type)
        raw_bytes = await file.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
        report = train_machine_profile(
            df=df,
            machine_type=machine_type,
            unit_col=unit_col,
            cycle_col=cycle_col,
            target_col=target_col,
            model_name=model_name,
            window_size=window_size,
            epochs=epochs,
            models_dir=MODELS_DIR,
            db_path=DB_PATH,
        )
        # Invalidam cache-ul pentru a incarca imediat noul checkpoint
        key = f"{machine_type}::{model_name}"
        _engines.pop(key, None)
        _processors.pop(key, None)
        return asdict(report)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc