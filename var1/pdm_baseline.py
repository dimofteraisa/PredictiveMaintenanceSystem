import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==============================================================================
# 1. CONFIGURARE CAI SI COLOANE OFICIALE NASA C-MAPSS (FD001)
# ==============================================================================
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

train_path = os.path.join(DATA_DIR, "train_FD001.txt")
test_path = os.path.join(DATA_DIR, "test_FD001.txt")
rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")

# Cele 26 de coloane oficiale din fisierele NASA
COL_NAMES = ["unit_number", "time_cycles", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]

# Cei 14 senzori informativi (eliminam cei 7 senzori constanti: 1, 5, 6, 10, 16, 18, 19)
USEFUL_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21"
]

RUL_CAP = 125  # Plafonarea RUL (piecewise-linear RUL)


# ==============================================================================
# FUNCTIE AUXILIARA: Genereaza date demo daca nu ai pus inca fisierele NASA
# ==============================================================================
def ensure_data_exists():
    if os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(rul_path):
        print("[OK] Am gasit fisierele reale NASA C-MAPSS in folderul 'data/'.")
        return

    print("[INFO] Nu am gasit fisierele NASA in 'data/'. Generez un set demonstrativ compatibil...")
    np.random.seed(42)

    def simulate_units(n_units, truncate=False):
        rows, true_ruls = [], []
        for unit in range(1, n_units + 1):
            total_life = np.random.randint(150, 260)
            end_cycle = np.random.randint(60, total_life - 10) if truncate else total_life
            if truncate:
                true_ruls.append(total_life - end_cycle)

            for cycle in range(1, end_cycle + 1):
                deg = (cycle / total_life) ** 2
                s1, s2, s3 = 0.0, 0.0, 100.0
                sensors = []
                for idx in range(1, 22):
                    if idx in [1, 5, 6, 10, 16, 18, 19]:
                        val = 100.0  # Senzor constant
                    elif idx in [2, 3, 4, 8, 9, 11, 13, 14, 15, 17]:
                        val = 500.0 + idx * 10 + (25.0 * deg) + np.random.normal(0, 0.8)
                    else:
                        val = 300.0 + idx * 5 - (15.0 * deg) + np.random.normal(0, 0.6)
                    sensors.append(round(val, 4))
                rows.append([unit, cycle, s1, s2, s3] + sensors)
        return pd.DataFrame(rows), true_ruls

    df_tr, _ = simulate_units(80, truncate=False)
    df_te, ruls = simulate_units(20, truncate=True)

    df_tr.to_csv(train_path, sep=" ", index=False, header=False)
    df_te.to_csv(test_path, sep=" ", index=False, header=False)
    pd.DataFrame(ruls).to_csv(rul_path, index=False, header=False)
    print("[OK] Fisierele demonstrative au fost salvate in 'data/'.\n")


# ==============================================================================
# 2. INCARCAREA SI PREPROCESAREA DATELOR
# ==============================================================================
ensure_data_exists()

train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=COL_NAMES)
test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=COL_NAMES)
rul_truth = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])

# --- Calculul etichetei RUL pentru setul de antrenare ---
max_cycles = train_df.groupby("unit_number")["time_cycles"].max().reset_index()
max_cycles.rename(columns={"time_cycles": "max_cycle"}, inplace=True)
train_df = train_df.merge(max_cycles, on="unit_number")

train_df["RUL"] = train_df["max_cycle"] - train_df["time_cycles"]
# Plafonam RUL la 125 cicluri (cand motorul e nou, uzura nu e inca vizibila)
train_df["RUL"] = train_df["RUL"].clip(upper=RUL_CAP)

# --- Pregatirea setului de testare (luam ultimul ciclu cunoscut al fiecarui motor) ---
test_last_cycles = test_df.groupby("unit_number").last().reset_index()
y_test = rul_truth["RUL"].clip(upper=RUL_CAP).values

# --- Normalizarea Z-score (strict pe datele de antrenare pentru a evita data leakage) ---
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[USEFUL_SENSORS])
y_train = train_df["RUL"].values

X_test = scaler.transform(test_last_cycles[USEFUL_SENSORS])

print(f"Dimensiune date antrenare: {X_train.shape[0]} inregistrari x {X_train.shape[1]} senzori utili")
print(f"Dimensiune date testare:   {X_test.shape[0]} motoare evaluate\n")


# ==============================================================================
# 3. ANTRENAREA PRIMULUI MODEL AI (BASELINE: RANDOM FOREST REGRESSOR)
# ==============================================================================
print("Antrenez modelul AI de referinta (Random Forest)...")
model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Predictii pe motoarele din setul de test
y_pred = model.predict(X_test)


# ==============================================================================
# 4. EVALUAREA PERFORMANTEI (RMSE & MAE)
# ==============================================================================
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("=" * 45)
print(f"REZULTATE MODEL BASELINE (Random Forest):")
print(f"  -> RMSE (Eroare Medie Patratica): {rmse:.2f} cicluri")
print(f"  -> MAE  (Eroare Medie Absoluta):  {mae:.2f} cicluri")
print("=" * 45)

# Afisam cateva exemple concrete: Realitate vs. Predictie AI
print("\nExemple pe primele 5 motoare din setul de test:")
for i in range(min(5, len(y_test))):
    print(f"  Motor {i+1}: RUL Real = {y_test[i]:.0f} cicluri | RUL Prezis AI = {y_pred[i]:.1f} cicluri")


# ==============================================================================
# 5. VIZUALIZARE GRAFICA (REALITATE VS. PREDICTIE AI)
# ==============================================================================
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(y_test) + 1), y_test, label="RUL Real (Ground Truth)", marker="o", linestyle="-", color="navy")
plt.plot(range(1, len(y_pred) + 1), y_pred, label="RUL Prezis (Random Forest AI)", marker="x", linestyle="--", color="crimson")
plt.title(f"Estimarea RUL pe setul de test NASA FD001 (RMSE = {rmse:.2f} cicluri)")
plt.xlabel("ID Motor (Test)")
plt.ylabel("Cicluri de viata ramase (RUL)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()