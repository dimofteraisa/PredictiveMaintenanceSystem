# Jurnal de Experimente — Mentenanta Predictiva (NASA C-MAPSS)

**Proiect:** Sistem Inteligent de Mentenanta Predictiva bazat pe Inteligenta Artificiala si Telemetrie Industriala  
**Dataset:** NASA C-MAPSS (`FD001`, `FD002`, `FD003`, `FD004`)  
**Mediu de executie:** Conda `pdm` (Python 3.11.18, PyTorch `2.15.0+cpu`, scikit-learn, pandas, matplotlib) — rulare pe CPU  
**Reproductibilitate:** `SEED = 42` (`random`, `numpy`, `torch`)

---

## Metodologie comuna (mentinuta identic in experimentele standard)

- **Ferestre glisante:** `T = 30` cicluri de functionare per esantion (cu edge-padding pentru unitatile de test mai scurte de 30 cicluri).
- **Plafonare RUL (Piece-wise Linear RUL):** `RUL_max = 125` aplicat **exclusiv** pe setul de antrenare (`train`); evaluarea oficiala pe setul de test (`test`) se face pe RUL-ul real neplafonat.
- **Preprocesare fara data leakage:** Eliminarea coloanelor constante ($\sigma \le 10^{-6}$) si standardizare (Z-score) ajustata (`fit`) exclusiv pe `train` si aplicata ulterior pe `test`.
- **Split validare interna (retele neuronale):** `90%` antrenare / `10%` validare pentru monitorizarea `val_loss` si selectia `best_state`.
- **Metrici de evaluare:**
  - **RMSE** (Root Mean Squared Error)
  - **MAE** (Mean Absolute Error)
  - **NASA Score ($S$)** (penalizare asimetrica — penalizeaza exponential predictiile intarziate fata de alarmele timpurii)
  - **Critical RMSE (`Crit. RMSE`)** (eroarea calculata pe unitatile aflate in zona critica, `RUL <= 30` cicluri)
- **Persistenta:** Rezultatele sunt salvate in SQLite (`pdm_database.db`) pe cheia `(subset, model_name)`, fara suprascrierea rularilor altor modele.

---

## Istoricul rularilor si al optimizarilor

### Experiment 01 — Prototip initial Random Forest pe `FD001` (14 senzori)
* **Data:** noiembrie 2026
- **Configurare:** `RandomForestRegressor` pe `FD001` (`20631` inregistrari antrenare x `14` senzori utili, `100` motoare testate).
- **Rezultate `FD001`:** `RMSE = 17.21` cicluri | `MAE = 12.08` cicluri.
- **Predictii primele 5 motoare (`FD001`):**
  - Motor 1: Real = `112` | Prezis = `120.0`
  - Motor 2: Real = `98` | Prezis = `116.4`
  - Motor 3: Real = `69` | Prezis = `67.5`
  - Motor 4: Real = `82` | Prezis = `95.9`
  - Motor 5: Real = `91` | Prezis = `103.3`
---

### Experiment 02 — Generalizare preprocesare & Persistenta SQLite pe `FD001` (17 trasaturi)
* **Data:** noiembrie 2026
- **Configurare:** Detectie automata a trasaturilor active (`17` din `24` pe `FD001`) si salvare in `pdm_database.db`.
- **Rezultate `FD001` (test plafonat la 125):** `RMSE = 16.82` cicluri | `MAE = 11.83` cicluri.
- **Predictii primele 5 motoare (`FD001`):**
  - Motor 1: Real = `112.0` | Prezis = `119.92` | Eroare abs = `7.92`
  - Motor 2: Real = `98.0` | Prezis = `116.66` | Eroare abs = `18.66`
  - Motor 3: Real = `69.0` | Prezis = `65.37` | Eroare abs = `3.63`
  - Motor 4: Real = `82.0` | Prezis = `93.70` | Eroare abs = `11.70`
  - Motor 5: Real = `91.0` | Prezis = `100.48` | Eroare abs = `9.48`

---

### Experiment 03 — Baseline complet Random Forest (`baseline_rf.py`, `FD001`–`FD004`)
- **Data:** noiembrie 2026
- **Configurare:** `RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)`, fereastra `T = 30`.
- **Comparatie protocol preliminar (Tabela 5 — test plafonat la 125) vs. protocol standard (neplafonat):**
  - **`FD001`** (`17/24` trasaturi, `20631` inregistrari, ferestre `Train=(17731, 30, 17)`, `Test=(100, 30, 17)`, `min_test=31`, `padding=0`):
    - Plafonat 125: `RMSE = 16.82` | `MAE = 11.83` | `NASA S = 840.19`
    - Standard (neplafonat): `RMSE = 17.78` | `MAE = 12.90` | `NASA S = 870.47` | `Crit. RMSE (<=30) = 16.84`
  - **`FD002`** (`24/24` trasaturi, `53759` inregistrari, ferestre `Train=(46219, 30, 24)`, `Test=(259, 30, 24)`, `min_test=21`, `padding=6`):
    - Plafonat 125: `RMSE = 17.43` | `MAE = 13.22` | `NASA S = 2878.56`
    - Standard (neplafonat): `RMSE = 29.34` | `MAE = 20.71` | `NASA S = 11400.06` | `Crit. RMSE (<=30) = 12.53`
  - **`FD003`** (`18/24` trasaturi, `24720` inregistrari, ferestre `Train=(21820, 30, 18)`, `Test=(100, 30, 18)`, `min_test=38`, `padding=0`):
    - Plafonat 125: `RMSE = 20.15` | `MAE = 14.83` | `NASA S = 1938.99`
    - Standard (neplafonat): `RMSE = 21.19` | `MAE = 16.39` | `NASA S = 1978.49` | `Crit. RMSE (<=30) = 10.16`
  - **`FD004`** (`24/24` trasaturi, `61249` inregistrari, ferestre `Train=(54028, 30, 24)`, `Test=(248, 30, 24)`, `min_test=19`, `padding=11`):
    - Plafonat 125: `RMSE = 19.99` | `MAE = 14.81` | `NASA S = 3608.00`
    - Standard (neplafonat): `RMSE = 31.06` | `MAE = 23.50` | `NASA S = 8754.57` | `Crit. RMSE (<=30) = 15.63`

---

### Experiment 04 — Configurare mediu PyTorch & Primele incercari LSTM (nefinalizate)
- **Data:** 10.12.2026
- **Configurare initiala testata:** `LSTMRegressor` (`bidirectional=False`, `hidden_size=128`, `num_layers=2`, `dropout=0.2`, `epochs=50`, `batch_size=256`, `lr=1e-3`, `DataLoader` recreat per epoca, logare la fiecare 10 epoci).
- **Probleme identificate si rezolvate:**
  1. Confuzie de interpretoare in terminalul IDE-ului intre Python 3.14 global (fara `torch`) si mediul Conda `pdm` (Python 3.11 cu `torch 2.15.0+cpu`).
  2. Eroare `SyntaxError: unicodeescape` din cauza cailor Windows in docstrings (rezolvata).
  3. Rulare lenta pe CPU si lipsa de vizibilitate in consola intre epocile multipli de 10 (intrerupta manual la epoca 1/50 pe `FD001`, unde `train_loss=6633.4398`, `val_loss=4195.6252`).
---

### Experiment 05 — Optimizare pipeline CPU & Test rapid LSTM pe `FD001`
- **Data:** 10.12.2026
- **Optimizari aplicate (fara modificarea matematicii sau a metodologiei):**
  - Setare explicita thread-uri CPU: `torch.set_num_threads(min(cpu_count, 8))`.
  - Pre-alocare tensori (`tx_tr`, `ty_tr`, `tx_val`, `ty_val`) si generare batch-uri prin permutare determinista (`torch.randperm` cu `Generator` pe `SEED = 42`), eliminand overhead-ul `DataLoader`.
  - Ajustare hiperparametri pentru CPU: `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `batch_size=512`, `epochs=40`, `lr=1e-3`, scheduler `ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-5)`, gradient clipping `max_norm=1.0`, `early stopping` cu `patience=7`.
  - Afisare la fiecare epoca cu `flush=True` si masurarea timpului per epoca/subset.
- **Rezultat test rapid (`FD001`, 40 epoci):**
  - `cel mai bun val_loss`: `66.0625` (epoca 40)
  - Metrici test: `RMSE = 17.21`, `MAE = 13.05`, `NASA Score = 535.71`, `Crit. RMSE = 3.77`, `timp = 68.4s`
  - Grafic partial generat: `plots/comparatie_LSTM_20261212_131752.png` *(rulare partiala doar pe FD001; stearsa ulterior)*.ic generat:** `plots/comparatie_BiLSTM_20261212_135230.png`

---

### Experiment 06 — Prima antrenare completa LSTM (`lstm_train.py`, `FD001`–`FD004`)
- **Data:** 12.12.2026
- **Configurare:** `LSTMRegressor(bidirectional=False, hidden_size=64, num_layers=2, dropout=0.2)`, `epochs=40`, `batch_size=512`, `lr=1e-3`, `patience=7`.
- **Detalii pe subseturi:**
  - **`FD001`** (`train=(17731, 30, 17)`, `test=(100, 30, 17)`, `17` trasaturi): `best val_loss = 66.0625` | `RMSE = 17.21` | `MAE = 13.05` | `NASA Score = 535.71` | `Crit. RMSE = 3.77` | `timp = 68.4s` *(in sumarul DB de la finalul sesiunii aparea o rulare anterioara cu `18.75 / 14.10 / 715.30 / 4.91`)*
  - **`FD002`** (`train=(46219, 30, 24)`, `test=(259, 30, 24)`, `24` trasaturi): `best val_loss = 243.9051` | `RMSE = 30.20` | `MAE = 19.82` | `NASA Score = 27963.26` | `Crit. RMSE = 5.47` | `timp = 186.4s`
  - **`FD003`** (`train=(21820, 30, 18)`, `test=(100, 30, 18)`, `18` trasaturi): `best val_loss = 55.5463` | `RMSE = 18.51` | `MAE = 12.82` | `NASA Score = 782.95` | `Crit. RMSE = 3.71` | `timp = 65.3s`
  - **`FD004`** (`train=(54028, 30, 24)`, `test=(248, 30, 24)`, `24` trasaturi): `best val_loss = 277.1927` | `RMSE = 30.84` | `MAE = 21.93` | `NASA Score = 10183.39` | `Crit. RMSE = 9.24` | `timp = 233.5s`
- **Timp total rulare:** `553.7s` (~9.2 minute)
- **Grafic generat:** `plots/comparatie_LSTM_20261212_132724.png`

---

### Experiment 07 — Antrenare completa BiLSTM (`bilstm_train.py`, `FD001`–`FD004`)
- **Data:** 12.12.2026
- **Configurare:** `LSTMRegressor(bidirectional=True, hidden_size=64, num_layers=2, dropout=0.2)`, `epochs=40`, `batch_size=512`, `lr=1e-3`, `patience=7`.
- **Detalii pe subseturi:**
  - **`FD001`** (`train=(17731, 30, 17)`, `test=(100, 30, 17)`, `17` trasaturi): `best val_loss = 52.3573` | `RMSE = 17.68` | `MAE = 13.23` | `NASA Score = 553.70` | `Crit. RMSE = 4.34` | `timp = 156.7s`
  - **`FD002`** (`train=(46219, 30, 24)`, `test=(259, 30, 24)`, `24` trasaturi): `best val_loss = 115.0094` | `RMSE = 30.71` | `MAE = 21.44` | `NASA Score = 18283.13` | `Crit. RMSE = 6.07` | `timp = 582.3s`
  - **`FD003`** (`train=(21820, 30, 18)`, `test=(100, 30, 18)`, `18` trasaturi): `best val_loss = 56.6986` | `RMSE = 17.30` | `MAE = 12.46` | `NASA Score = 673.60` | `Crit. RMSE = 5.34` | `timp = 178.8s`
  - **`FD004`** (`train=(54028, 30, 24)`, `test=(248, 30, 24)`, `24` trasaturi): `best val_loss = 137.9921` | `RMSE = 32.61` | `MAE = 25.03` | `NASA Score = 16566.94` | `Crit. RMSE = 14.95` | `timp = 576.6s`
- **Timp total rulare:** `1494.5s` (~24.9 minute)
- **Grafic generat:** `plots/comparatie_BiLSTM_20261212_135230.png` (si grafic agregat `plots/comparatie_toate_modelele_20261212_135241.png`)

---

### Experiment 08 — Persistenta checkpoint-uri & Rulare completa actualizata LSTM
- **Data:** 14.12.2026
- **Modificari de infrastructura / cod:**
  - Crearea modulului `checkpointing.py` (`save_nn_checkpoint`, `load_nn_checkpoint`, `save_rf_checkpoint`, `load_rf_checkpoint`) pentru salvarea greutatilor (`state_dict` / estimator), hiperparametrilor, `window_size`, `active_features`, `scaler` si `best_val_loss` in `models/`.
  - Integrarea salvarii checkpoint-urilor in `nn_train.py` (`train_model` intoarce si `best_val_loss`; `run` salveaza `models/{subset}_{model_name}.pt`) si in `baseline_rf.py` (`models/{subset}_{model_name}.joblib`).
  - Invocarea explicita a interpretorului Conda `pdm` (`C:\Users\Admin\miniconda3\envs\pdm\python.exe`).
- **Test preliminar rapid (`FD001`, `epochs=2`):**
  - Verificare salvare `models\FD001_LSTM.pt` (`timp = 11.9s`, `best val_loss = 6090.7279`, `RMSE = 74.17`, `MAE = 62.27`, `NASA Score = 189138.15`, `Crit. RMSE = 8.15`, grafic partial `plots/comparatie_LSTM_20261214_124727.png`).
  - Rezultatul a fost ulterior suprascris in `pdm_database.db` si `models\FD001_LSTM.pt` de rularea completa de 40 epoci.
- **Rulare completa actualizata LSTM (`lstm_train.py`, `epochs=40`, `batch_size=512`, `hidden_size=64`, `num_layers=2`, `patience=7`):**
  - **`FD001`** (`17` trasaturi): `best val_loss = 66.0625` | `RMSE = 17.21` | `MAE = 13.05` | `NASA Score = 535.71` | `Crit. RMSE = 3.77` | `timp = 132.2s` -> `models\FD001_LSTM.pt` (`240,117` bytes)
  - **`FD002`** (`24` trasaturi): `best val_loss = 243.9051` | `RMSE = 30.20` | `MAE = 19.82` | `NASA Score = 27963.26` | `Crit. RMSE = 5.47` | `timp = 715.0s` -> `models\FD002_LSTM.pt` (`247,413` bytes)
  - **`FD003`** (`18` trasaturi): `best val_loss = 55.5463` | `RMSE = 18.51` | `MAE = 12.82` | `NASA Score = 782.95` | `Crit. RMSE = 3.71` | `timp = 211.7s` -> `models\FD003_LSTM.pt` (`241,141` bytes)
  - **`FD004`** (`24` trasaturi): `best val_loss = 277.1927` | `RMSE = 30.84` | `MAE = 21.93` | `NASA Score = 10183.39` | `Crit. RMSE = 9.24` | `timp = 699.5s` -> `models\FD004_LSTM.pt` (`247,413` bytes)
  - **Timp total rulare:** `1758.5s` (~29.3 minute)
  - **Grafic generat:** `plots/comparatie_LSTM_20261214_131935.png`

---

### Experiment 09 — Generare checkpoint-uri Baseline Random Forest (`baseline_rf.py`)
- **Data:** 14.12.2026
- **Configurare:** `RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)` + `save_rf_checkpoint`.
- **Artefacte salvate in `models/` (`336,622,640` bytes total pentru toate cele 8 fisiere):**
  - `models\FD001_RandomForest.joblib` (`75,941,879` bytes) — `RMSE = 17.78` | `MAE = 12.90` | `NASA Score = 870.47` | `Crit. RMSE = 16.84`
  - `models\FD002_RandomForest.joblib` (`92,276,457` bytes) — `RMSE = 29.34` | `MAE = 20.71` | `NASA Score = 11400.06` | `Crit. RMSE = 12.53`
  - `models\FD003_RandomForest.joblib` (`81,686,051` bytes) — `RMSE = 21.19` | `MAE = 16.39` | `NASA Score = 1978.49` | `Crit. RMSE = 10.16`
  - `models\FD004_RandomForest.joblib` (`85,742,169` bytes) — `RMSE = 31.06` | `MAE = 23.50` | `NASA Score = 8754.57` | `Crit. RMSE = 15.63`
- **Grafic generat:** `plots/comparatie_RandomForest_20261214_132036.png`

---

## Tabel comparativ centralizat (stare curenta in `pdm_database.db` — 14.12.2026)

| Subset | Model | Trasaturi | Unitati Test | RMSE | MAE | NASA Score ($S$) | Crit. RMSE ($\le 30$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | BiLSTM | 17 | 100 | 17.68 | 13.23 | 553.70 | 4.34 |
| **FD001** | **LSTM** | 17 | 100 | **17.21** | 13.05 | **535.71** | **3.77** |
| **FD001** | RandomForest | 17 | 100 | 17.78 | **12.90** | 870.47 | 16.84 |
| **FD002** | BiLSTM | 24 | 259 | 30.71 | 21.44 | 18283.13 | 6.07 |
| **FD002** | LSTM | 24 | 259 | 30.20 | **19.82** | 27963.26 | **5.47** |
| **FD002** | **RandomForest** | 24 | 259 | **29.34** | 20.71 | **11400.06** | 12.53 |
| **FD003** | **BiLSTM** | 18 | 100 | **17.30** | **12.46** | **673.60** | 5.34 |
| **FD003** | LSTM | 18 | 100 | 18.51 | 12.82 | 782.95 | **3.71** |
| **FD003** | RandomForest | 18 | 100 | 21.19 | 16.39 | 1978.49 | 10.16 |
| **FD004** | BiLSTM | 24 | 248 | 32.61 | 25.03 | 16566.94 | 14.95 |
| **FD004** | **LSTM** | 24 | 248 | **30.84** | **21.93** | 10183.39 | **9.24** |
| **FD004** | RandomForest | 24 | 248 | 31.06 | 23.50 | **8754.57** | 15.63 |

---

## Concluzii intermediare si directii urmatoare

1. **Avantajul modelelor recurente pe regim unic (`FD001`, `FD003`):** `LSTM` obtine cel mai bun scor pe `FD001` (`RMSE = 17.21`, `NASA Score = 535.71`, `Crit. RMSE = 3.77`), iar `BiLSTM` domina `FD003` (`RMSE = 17.30`, `MAE = 12.46`, `NASA Score = 673.60`). In zona critica (`RUL <= 30`), retelele recurente reduc eroarea de **2 pana la 4 ori** fata de `RandomForest`.
2. **Impactul protocolului de evaluare si al regimurilor multiple (`FD002`, `FD004`):** Evaluarea corecta pe RUL neplafonat arata o crestere semnificativa a erorii pe `FD002` si `FD004` fata de evaluarea plafonata din Tabela 5 (`17.43` -> `29.34` la RF), deoarece cele 6 regimuri de operare nu sunt inca separate prin normalizare conditionata pe regim.
3. **Urmatorii pasi planificati:**
   - Salvarea checkpoint-urilor pentru `BiLSTM` (`bilstm_train.py`, folosind noul `nn_train.py` cu `checkpointing.py`).
   - Implementarea motorului de inferenta (`inference_engine.py`), a simulatorului de telemetrie si a interfetei Streamlit pentru prototipul **alpha-alpha** folosind checkpoint-urile deja salvate in `models/`.
   - Experimente pe configuratii multiple (normalizare conditionata pe regimuri de operare pentru `FD002`/`FD004`, variatii ale ferestrei `T` si ale dimensiunii `hidden_size`).