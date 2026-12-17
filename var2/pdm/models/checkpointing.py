"""
checkpointing.py
----------------
salvare si incarcare checkpoint-uri pentru modele (pytorch si sklearn)
impreuna cu scaler-ul si metadatele necesare la inferenta.
"""

import os
import re
import joblib
import torch

from pdm.config import MODELS_DIR

# M3: nume de profil permis doar cu caractere sigure (fara path traversal)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def sanitize_machine_type(name):
    """
    valideaza machine_type: accepta doar [A-Za-z0-9_-]+ si interzice orice
    secventa care ar putea iesi din folderul models/ (path traversal).
    """
    if not isinstance(name, str) or not _SAFE_NAME.match(name):
        raise ValueError(
            f"machine_type invalid: '{name}'. "
            f"sunt permise doar litere, cifre, '_' si '-' (fara spatii, '/', '\\', '..')."
        )
    return name


def _safe_checkpoint_path(models_dir, filename):
    """
    construieste calea checkpoint-ului si verifica ca ramane in interiorul models_dir.
    """
    os.makedirs(models_dir, exist_ok=True)
    base = os.path.abspath(models_dir)
    full = os.path.abspath(os.path.join(base, filename))
    if os.path.commonpath([base, full]) != base:
        raise ValueError(f"cale checkpoint in afara folderului permis: {full}")
    return full


def save_nn_checkpoint(
    model_state_dict,
    subset,
    model_name,
    input_size,
    hidden_size,
    num_layers,
    dropout,
    bidirectional,
    window_size,
    active_features,
    scaler=None,
    best_val_loss=None,
    models_dir=MODELS_DIR,
    rul_cap=125.0,
    warn_threshold=50.0,
    crit_threshold=30.0,
    regime_normalizer=None,
):
    subset = sanitize_machine_type(subset)
    path = _safe_checkpoint_path(models_dir, f"{subset}_{model_name}.pt")
    payload = {
        "model_name": model_name,
        "subset": subset,
        "state_dict": {k: v.cpu() for k, v in model_state_dict.items()},
        "model_config": {
            "input_size": input_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "bidirectional": bidirectional,
        },
        "window_size": window_size,
        "active_features": list(active_features),
        "scaler": scaler,
        "best_val_loss": best_val_loss,
        # M1/M2: parametri per profil salvati in checkpoint
        "rul_cap": rul_cap,
        "warn_threshold": warn_threshold,
        "crit_threshold": crit_threshold,
        # M6: normalizator conditionat pe regim (None daca regim unic)
        "regime_normalizer": regime_normalizer,
    }
    torch.save(payload, path)
    return path


def load_nn_checkpoint(subset, model_name, map_location="cpu", models_dir=MODELS_DIR):
    path = os.path.join(models_dir, f"{subset}_{model_name}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nu exista checkpoint-ul: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def save_rf_checkpoint(
    estimator,
    subset,
    window_size,
    active_features,
    scaler=None,
    model_name="RandomForest",
    models_dir=MODELS_DIR,
    rul_cap=125.0,
    warn_threshold=50.0,
    crit_threshold=30.0,
    regime_normalizer=None,
    temporal_features=False,
):
    subset = sanitize_machine_type(subset)
    path = _safe_checkpoint_path(models_dir, f"{subset}_{model_name}.joblib")
    payload = {
        "model_name": model_name,
        "subset": subset,
        "estimator": estimator,
        "window_size": window_size,
        "active_features": list(active_features),
        "scaler": scaler,
        # M1/M2: parametri per profil
        "rul_cap": rul_cap,
        "warn_threshold": warn_threshold,
        "crit_threshold": crit_threshold,
        # M6: normalizator conditionat pe regim
        "regime_normalizer": regime_normalizer,
        # M5: flag feature engineering temporal pentru random forest
        "temporal_features": temporal_features,
    }
    joblib.dump(payload, path)
    return path


def load_rf_checkpoint(subset, model_name="RandomForest", models_dir=MODELS_DIR):
    path = os.path.join(models_dir, f"{subset}_{model_name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nu exista checkpoint-ul: {path}")
    return joblib.load(path)