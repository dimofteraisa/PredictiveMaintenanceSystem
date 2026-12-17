"""
nn_train.py
-----------
modul comun de antrenare si evaluare pentru lstm si bilstm
este apelat de lstm_train.py si bilstm_train.py cu configuratii diferite
nu modifica si nu suprascrie rezultatele random forest din baza de date
"""

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pdm.data.preprocessing import discover_subsets, prepare_subset
from pdm.models.metrics import evaluate_predictions
from pdm.training.database import get_connection, save_results
from pdm.models.nn_model import LSTMRegressor
from pdm.models.checkpointing import save_nn_checkpoint
from pdm.config import PLOTS_DIR, SEED


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_tensor(arr):
    """conversie numpy -> tensor float32, fara copie daca e deja contiguous"""
    return torch.from_numpy(np.ascontiguousarray(arr)).float()


def train_model(
    x_train, y_train,
    input_size,
    bidirectional=False,
    hidden_size=64,
    num_layers=2,
    dropout=0.2,
    epochs=40,
    batch_size=512,
    lr=1e-3,
    device=None,
    patience=7
):
    """
    antreneaza modelul lstm sau bilstm si returneaza (model, best_val_loss).

    split intern 90/10 pentru validare
    tensorii sunt pre-alocati o singura data; batch-urile se genereaza
    prin permutare de indici cu generator seeded (fara overhead dataloader)
    early stopping cu patience=7 pe val_loss.
    pastreaza MSELoss, Adam, ReduceLROnPlateau si gradient clipping max_norm=1.0
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # seteaza thread-uri cpu o singura data (ignorat pe cuda)
    if device.type == "cpu":
        n_threads = min(os.cpu_count() or 4, 8)
        torch.set_num_threads(n_threads)

    set_seed(SEED)

    # --- split validare intern 90/10 ---
    n = len(x_train)
    n_val = max(1, int(n * 0.1))
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(n)
    idx_val, idx_tr = idx[:n_val], idx[n_val:]

    # pre-alocare tensori (o singura data, inainte de loop)
    tx_tr = _to_tensor(x_train[idx_tr]).to(device)   # (n_tr, T, F)
    ty_tr = _to_tensor(y_train[idx_tr]).to(device)   # (n_tr,)
    tx_val = _to_tensor(x_train[idx_val]).to(device) # (n_val, T, F)
    ty_val = _to_tensor(y_train[idx_val]).to(device) # (n_val,)

    n_tr = len(tx_tr)
    # generator pytorch seeded pentru permutari reproductibile per epoca
    gen = torch.Generator(device="cpu")
    gen.manual_seed(SEED)

    model = LSTMRegressor(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-5
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # --- antrenare cu permutare manuala de indici ---
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        train_loss = 0.0
        for start in range(0, n_tr, batch_size):
            idx_b = perm[start: start + batch_size]
            xb, yb = tx_tr[idx_b], ty_tr[idx_b]
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(idx_b)
        train_loss /= n_tr

        # --- validare (fara gradient) ---
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for start in range(0, len(tx_val), batch_size):
                xb = tx_val[start: start + batch_size]
                yb = ty_val[start: start + batch_size]
                val_loss += criterion(model(xb), yb).item() * len(xb)
            val_loss /= len(tx_val)

        scheduler.step(val_loss)
        elapsed = time.time() - t0

        # --- early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"  epoch {epoch:3d}/{epochs} | "
            f"train={train_loss:.4f} | val={val_loss:.4f} | "
            f"{elapsed:.1f}s"
            + (" *" if no_improve == 0 else ""),
            flush=True
        )

        if no_improve >= patience:
            print(f"  early stopping la epoca {epoch} (patience={patience})", flush=True)
            break

    model.load_state_dict(best_state)
    print(f"  cel mai bun val_loss: {best_val_loss:.4f}", flush=True)
    return model, best_val_loss


@torch.no_grad()
def predict(model, x_np, batch_size, device):
    """inferenta pe array numpy, returneaza array numpy."""
    model.eval()
    tx = _to_tensor(x_np).to(device)
    preds = []
    for start in range(0, len(tx), batch_size):
        preds.append(model(tx[start: start + batch_size]).cpu().numpy())
    return np.concatenate(preds)


def generate_plots(conn, subsets, model_name):
    """grafic 2x2: rul real vs prezis pentru toate subsetele."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for idx, sub in enumerate(subsets[:4]):
        df_sub = pd.read_sql_query(
            "SELECT unit_number, rul_real, rul_predicted FROM predictions "
            "WHERE subset = ? AND model_name = ? ORDER BY unit_number",
            conn, params=(sub, model_name)
        )
        metrics_row = pd.read_sql_query(
            "SELECT rmse, nasa_score FROM metrics_summary "
            "WHERE subset = ? AND model_name = ?",
            conn, params=(sub, model_name)
        )
        if df_sub.empty:
            continue

        ax = axes[idx]
        df_plot = df_sub.head(60)
        ax.plot(df_plot["unit_number"], df_plot["rul_real"],
                label="rul real", marker="o", markersize=3)
        ax.plot(df_plot["unit_number"], df_plot["rul_predicted"],
                label=f"rul prezis ({model_name.lower()})",
                marker="x", markersize=3, linestyle="--")
        rmse_v = metrics_row["rmse"].iloc[0]
        nasa_v = metrics_row["nasa_score"].iloc[0]
        ax.set_title(f"set {sub} | rmse={rmse_v:.2f} | nasa s={nasa_v:.0f}")
        ax.set_xlabel("id motor")
        ax.set_ylabel("rul (cicluri)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(PLOTS_DIR, f"comparatie_{model_name}_{stamp}.png")
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"grafic salvat in: {output_path}", flush=True)


def run(
    model_name,
    bidirectional,
    hidden_size=64,
    num_layers=2,
    dropout=0.2,
    epochs=40,
    batch_size=512,
    lr=1e-3,
    subsets=None
):
    """
    functia principala: incarcare date, antrenare, evaluare,
    salvare checkpoint si sqlite si generare grafice.

    parametri:
        model_name   : "LSTM" sau "BiLSTM"
        bidirectional: False pentru lstm, True pentru bilstm
        subsets      : lista de subseturi (ex. ["FD001"]) sau None pt. toate
        restul       : hiperparametri de antrenare
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== {model_name} | device: {device} ===\n", flush=True)

    all_subsets = discover_subsets()
    if not all_subsets:
        print("nu s-au gasit fisierele nasa c-mapss in folderul data/", flush=True)
        return

    # filtrare subseturi la cerere
    if subsets is None:
        subsets_to_run = all_subsets
    else:
        subsets_to_run = [s for s in subsets if s in all_subsets]
        if not subsets_to_run:
            print(f"niciunul din subsetele cerute {subsets} nu a fost gasit.", flush=True)
            return

    conn = get_connection()
    t_total = time.time()

    for sub in subsets_to_run:
        print(f"[{sub}] preprocesare date...", flush=True)
        t_sub = time.time()
        data = prepare_subset(sub)

        n_feat = len(data["active_features"])
        x_tr = data["x_win_train"]   # (n_windows, T=30, F)
        y_tr = data["y_win_train"]   # (n_windows,)
        x_te = data["x_win_test"]    # (n_test_units, T=30, F)
        y_te = data["y_test"]        # (n_test_units,)  rul real neplafonat
        units = data["test_units"]

        print(
            f"[{sub}] ferestre train={x_tr.shape} | test={x_te.shape} | "
            f"trasaturi={n_feat}",
            flush=True
        )

        print(f"[{sub}] antrenare {model_name}...", flush=True)
        model, best_val_loss = train_model(
            x_tr, y_tr,
            input_size=n_feat,
            bidirectional=bidirectional,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device
        )

        ckpt_path = save_nn_checkpoint(
            model_state_dict=model.state_dict(),
            subset=sub,
            model_name=model_name,
            input_size=n_feat,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            window_size=x_tr.shape[1],
            active_features=data["active_features"],
            scaler=data.get("scaler"),
            best_val_loss=best_val_loss,
        )
        print(f"[{sub}] checkpoint salvat in: {ckpt_path}", flush=True)

        y_pred = predict(model, x_te, batch_size, device)
        y_pred = np.clip(y_pred, 0, None)   # rul nu poate fi negativ

        res = evaluate_predictions(y_te, y_pred)
        t_sub_elapsed = time.time() - t_sub
        print(
            f"[{sub}] rmse={res['rmse']:.2f} | mae={res['mae']:.2f} | "
            f"nasa_s={res['nasa_score']:.2f} | crit_rmse={res['crit_rmse']:.2f} | "
            f"timp={t_sub_elapsed:.1f}s\n",
            flush=True
        )

        save_results(conn, sub, model_name, n_feat, units, y_te, y_pred, res)

    print(f"timp total: {time.time() - t_total:.1f}s", flush=True)

    # sumar din baza de date (toate modelele)
    summary = pd.read_sql_query(
        "SELECT subset, model_name, n_features, n_test_units, "
        "rmse, mae, nasa_score, crit_rmse "
        "FROM metrics_summary ORDER BY subset, model_name",
        conn
    )
    print("\n--- sumar metrici (toate modelele din db) ---")
    print(summary.to_string(index=False), flush=True)

    generate_plots(conn, subsets_to_run, model_name)
    conn.close()