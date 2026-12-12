# Jurnal de Experimente — Mentenanta Predictiva (NASA C-MAPSS)

**Proiect:** Sistem Inteligent de Mentenanta Predictiva bazat pe Inteligenta Artificiala si Telemetrie Industriala  
**Dataset:** NASA C-MAPSS (`FD001`, `FD002`, `FD003`, `FD004`)  
**Mediu de executie:** Conda `pdm` (Python 3.11.18, PyTorch `2.15.0+cpu`, scikit-learn, pandas, matplotlib) — rulare pe CPU  
**Reproductibilitate:** `SEED = 42` (`random`, `numpy`, `torch`)

---

## Metodologie comuna (mentinuta identic in toate experimentele)

* **Ferestre glisante:** `T = 30` cicluri de functionare per esantion.
* **Plafonare RUL (Piece-wise Linear RUL):** `RUL_max = 125` aplicat **exclusiv** pe setul de antrenare (`train`); evaluarea pe setul de test (`test`) se face pe RUL-ul real neplafonat.
* **Preprocesare fara data leakage:** Eliminarea senzorilor constanti si standardizare (Z-score) ajustata (`fit`) exclusiv pe `train` si aplicata ulterior pe `test`.
* **Split validare interna (retele neuronale):** `90%` antrenare / `10%` validare pentru monitorizarea `val_loss` si selectia `best_state`.
* **Metrici de evaluare:**
  * **RMSE** (Root Mean Squared Error)
  * **MAE** (Mean Absolute Error)
  * **NASA Score ($S$)** (penalizare asimetrica — penalizeaza exponential predictiile intarziate fata de alarmele timpurii)
  * **Critical RMSE (`Crit. RMSE`)** (eroarea calculata pe unitatile aflate in zona critica, `RUL <= 30` cicluri)
* **Persistenta:** Rezultatele sunt salvate in SQLite (`pdm_database.db`) pe cheia `(subset, model_name)`, fara suprascrierea rularilor anterioare.

---

## Istoricul rularilor si al optimizarilor

### Experiment 01 — Baseline: Random Forest (`baseline_rf.py`)
* **Data:** Noiembrie 2026 
* **Arhitectura / Configurare:** `RandomForestRegressor` (baseline tabular pe ferestre aplatizate / trasaturi extrase)
* **Status:** Finalizat si salvat in `pdm_database.db` (`model_name='RandomForest'`)
* **Grafic generat:** `plots/comparatie_baseline_toate_seturile.png`
* **Observatii:** Model de referinta rapid; ofera o baza solida si se comporta surprinzator de stabil pe subseturile multi-regim (`FD002`, `FD004`), dar are erori mai mari in zona critica (`Crit. RMSE` intre `10.16` si `16.84`).

---

### Experiment 02 — Configurare mediu PyTorch & Primele incercari LSTM (nefinalizate)
* **Data:** 10.12.2026
* **Configurare initiala testata:** `LSTMRegressor` (`bidirectional=False`, `hidden_size=128`, `num_layers=2`, `dropout=0.2`, `epochs=50`, `batch_size=256`, `lr=1e-3`, `DataLoader` recreat per epoca, logare la fiecare 10 epoci).
* **Probleme identificate si rezolvate:**
  1. Confuzie de interpretoare in terminalul IDE-ului intre Python 3.14 global (fara `torch`) si mediul Conda `pdm` (Python 3.11 cu `torch 2.15.0+cpu`).
  2. Eroare `SyntaxError: unicodeescape` din cauza cailor Windows in docstrings (rezolvata).
  3. Rulare lenta pe CPU si lipsa de vizibilitate in consola intre epocile multipli de 10 (intrerupta manual la epoca 1/50 pe `FD001`, unde `train_loss=6633.4398`, `val_loss=4195.6252`).

---

### Experiment 03 — Optimizare pipeline CPU & Test rapid LSTM pe `FD001`
* **Data:** 10.12.2026
* **Optimizari aplicate (fara modificarea matematicii sau a metodologiei):**
  * Setare explicita thread-uri CPU: `torch.set_num_threads(min(cpu_count, 8))`.
  * Pre-alocare tensori (`tx_tr`, `ty_tr`, `tx_val`, `ty_val`) si generare batch-uri prin permutare determinista (`torch.randperm` cu `Generator` pe `SEED = 42`), eliminand overhead-ul `DataLoader`.
  * Ajustare hiperparametri pentru CPU: `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `batch_size=512`, `epochs=40`, `lr=1e-3`, scheduler `ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-5)`, gradient clipping `max_norm=1.0`, `early stopping` cu `patience=7`.
  * Afisare la fiecare epoca cu `flush=True` si masurarea timpului per epoca/subset.
* **Rezultat test rapid (`FD001`, 40 epoci):**
  * `cel mai bun val_loss`: `66.0625` (epoca 40)
  * Metrici test: `RMSE = 17.21`, `MAE = 13.05`, `NASA Score = 535.71`, `Crit. RMSE = 3.77`, `timp = 68.4s`
  * Grafic partial generat: `plots/comparatie_LSTM_20261212_131752.png` *(rulare partiala doar pe FD001; inlocuita ulterior de rularea completa)*.

---

### Experiment 04 — Antrenare completa LSTM (`lstm_train.py`, `FD001`–`FD004`)
* **Data:** 12.12.2026
* **Configurare:** `LSTMRegressor(bidirectional=False, hidden_size=64, num_layers=2, dropout=0.2)`, `epochs=40`, `batch_size=512`, `lr=1e-3`, `patience=7`.
* **Detalii pe subseturi:**
  * **`FD001`** (`train=(17731, 30, 17)`, `test=(100, 30, 17)`, `17` trasaturi): `best val_loss = 66.0625`
  * **`FD002`** (`train=(46219, 30, 24)`, `test=(259, 30, 24)`, `24` trasaturi): `best val_loss = 243.9051` | `timp = 186.4s`
  * **`FD003`** (`train=(21820, 30, 18)`, `test=(100, 30, 18)`, `18` trasaturi): `best val_loss = 55.5463` | `timp = 65.3s`
  * **`FD004`** (`train=(54028, 30, 24)`, `test=(248, 30, 24)`, `24` trasaturi): `best val_loss = 277.1927` | `timp = 233.5s`
* **Timp total rulare:** `553.7s` (~9.2 minute)
* **Grafic generat:** `plots/comparatie_LSTM_20261212_132724.png`

---

### Experiment 05 — Antrenare completa BiLSTM (`bilstm_train.py`, `FD001`–`FD004`)
* **Data:** 12.12.2026
* **Configurare:** `LSTMRegressor(bidirectional=True, hidden_size=64, num_layers=2, dropout=0.2)`, `epochs=40`, `batch_size=512`, `lr=1e-3`, `patience=7`.
* **Detalii pe subseturi:**
  * **`FD001`** (`17` trasaturi): `best val_loss = 52.3573` | `timp = 156.7s`
  * **`FD002`** (`24` trasaturi): `best val_loss = 115.0094` | `timp = 582.3s`
  * **`FD003`** (`18` trasaturi): `best val_loss = 56.6986` | `timp = 178.8s`
  * **`FD004`** (`24` trasaturi): `best val_loss = 137.9921` | `timp = 576.6s`
* **Timp total rulare:** `1494.5s` (~24.9 minute)
* **Grafic generat:** `plots/comparatie_BiLSTM_20261212_135230.png`

---

## Tabel comparativ centralizat (din `pdm_database.db` — 12.12.2026)

Grafic comparativ agregat: `plots/comparatie_toate_modelele_20261212_135241.png`

| Subset | Model | Trasaturi | Unitati Test | RMSE | MAE | NASA Score ($S$) | Crit. RMSE ($\le 30$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | **BiLSTM** | 17 | 100 | **17.68** | 13.23 | **553.70** | **4.34** |
| **FD001** | LSTM | 17 | 100 | 18.75 | 14.10 | 715.30 | 4.91 |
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

1. **Avantajul modelelor recurente pe regim unic (`FD001`, `FD003`):** `BiLSTM` obtine cel mai bun `RMSE` si cel mai bun `NASA Score` pe ambele subseturi, iar atat `LSTM`, cat si `BiLSTM` reduc eroarea in zona critica (`Crit. RMSE`) de **2 pana la 4 ori** fata de `RandomForest`.
2. **Provocarea regimurilor multiple (`FD002`, `FD004`):** Desi `val_loss` pe ferestrele plafonate scade semnificativ (pana la `115.0` si `137.9` la `BiLSTM`), pe RUL-ul real neplafonat eroarea globala ramane in jurul valorii `30–32`, iar `NASA Score` creste din cauza catorva predictii supraestimate (intarziate) intre cele 6 regimuri de operare.
3. **Urmatorii pasi planificati:**
   * Salvarea checkpoint-urilor antrenate (`models/` / `checkpoints/`) pentru inferenta rapida fara reantrenare.
   * Implementarea normalizarii conditionate pe regimuri de operare (clustering pe `op_setting_1..3` pentru `FD002` si `FD004`) pentru reducerea erorii pe date multi-regim.
   * Studiu de ablatie pe lungimea ferestrei (`T = 15, 30, 50`) si integrarea modulului de alerte / interfata de vizualizare.