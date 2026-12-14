"""
checkpointing.py
----------------
salvare si incarcare checkpoint-uri pentru modele (pytorch si sklearn)
impreuna cu scaler-ul si metadatele necesare la inferenta.
"""

import os
import joblib
import torch

MODELS_DIR = "models"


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
):
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{subset}_{model_name}.pt")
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
):
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{subset}_{model_name}.joblib")
    payload = {
        "model_name": model_name,
        "subset": subset,
        "estimator": estimator,
        "window_size": window_size,
        "active_features": list(active_features),
        "scaler": scaler,
    }
    joblib.dump(payload, path)
    return path


def load_rf_checkpoint(subset, model_name="RandomForest", models_dir=MODELS_DIR):
    path = os.path.join(models_dir, f"{subset}_{model_name}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nu exista checkpoint-ul: {path}")
    return joblib.load(path)