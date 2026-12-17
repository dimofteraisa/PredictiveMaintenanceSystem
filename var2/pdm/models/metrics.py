import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def compute_nasa_score(y_true, y_pred):
    d = y_pred - y_true
    scores = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_critical_zone_rmse(y_true, y_pred, threshold=30):
    mask = y_true <= threshold
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])))


# alias canonic cu prag configurabil, folosit si de universal_trainer.py
# pentru a evita duplicarea implementarii nasa / crit rmse
def compute_critical_rmse(y_true, y_pred, crit_threshold=30.0):
    return compute_critical_zone_rmse(y_true, y_pred, threshold=crit_threshold)


def evaluate_predictions(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "nasa_score": compute_nasa_score(y_true, y_pred),
        "crit_rmse": compute_critical_zone_rmse(y_true, y_pred, threshold=30)
    }