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

### Experiment 10 — Audit ML si reparare probleme critice C1–C5 (rigurozitate metodologica)
- **Data:** 14.12.2026
- **Context:** audit tehnic complet al pipeline-ului universal (agnostic de utilaj). Au fost identificate si reparate cinci probleme critice de corectitudine ML/statistica plus un bug de forma a tensorului.

**Probleme critice reparate:**
15.12.2026, 16.12.2026
1. **C1 — bias optimist (metrici raportate pe validare).** Inainte, `universal_trainer.py` facea doar split Train/Val, iar `best_state`/early stopping si metrica finala (`TrainingReport` + SQLite) se calculau pe acelasi set de validare -> metrica optimista prin constructie.
   - **Reparat:** split strict pe `unit_col` in trei seturi **Train / Validation / Test** (utilaje distincte, fara suprapunere). `best_state` si early stopping strict pe **Validation**; `TrainingReport` si logarea SQLite se calculeaza **o singura data pe Test**.
   - Trei strategii de split: (a) `test_df` separat furnizat explicit (protocolul oficial C-MAPSS); (b) `use_group_kfold=True` (GroupKFold pe utilaje, pentru fabrici cu putine utilaje distincte); (c) split aleatoriu 3-way implicit (`val_ratio=0.15`, `test_ratio=0.15`).
   - In tabela `universal_experiments` s-a adaugat coloana **`eval_split`** (marcata `'test'` pentru rulari noi; rularile vechi raman `NULL`, deci nu se amesteca). Nota auxiliara `strategie_split=...`.

2. **C2 — scaler-ul nu se salva in checkpoint-urile C-MAPSS.** `prepare_subset()` din `preprocessing.py` nu returna cheia `"scaler"`, iar `nn_train.py`/`baseline_rf.py` primeau `None` din `data.get("scaler")`. Confirmat empiric: `FD001_LSTM scaler is None: True`, `FD001_RF scaler is None: True`.
   - **Reparat:** `prepare_subset()` include acum `"scaler"` (StandardScaler fit-uit strict pe train). Verificat: `scaler type: StandardScaler`, `n_features_in_: 17` pe FD001. De acum, orice rulare `lstm_train.py`/`bilstm_train.py`/`baseline_rf.py` persista scaler-ul real in `.pt`/`.joblib`.

3. **C3 — inferenta pe date nenormalizate.** `inference_engine.py` cadea silentios pe date brute cand `scaler is None` si nu existau date de referinta.
   - **Reparat:** daca nici checkpoint-ul si nici datele de referinta nu ofera un scaler, `RULInferenceEngine` ridica acum `ValueError` explicit, in loc sa prezica pe date nenormalizate.

4. **C4 — data leakage la eliminarea senzorilor constanti.** `active_features` se calcula pe tot `work_df` (train+val+test) inainte de split.
   - **Reparat:** selectia senzorilor activi (`_select_active_features`) se face strict pe `train_df`, dupa split. Confirmat pe setul sintetic: `senzor_constant` este eliminat corect, raman `['vibratie_rms', 'temp_rulment_c', 'presiune_bar', 'turatie_rpm']`.

5. **C5 — NASA score duplicat.** Existau doua implementari independente (`metrics.py` si `universal_trainer.py`).
   - **Reparat:** implementare canonica unica in `metrics.py` (`compute_nasa_score`, `compute_critical_rmse`); `universal_trainer.py` le importa. Formula ramane identica (constante 13 pentru sub-estimare / alarma timpurie, 10 pentru supra-estimare / predictie tardiva).

6. **Bug suplimentar — dublu `.squeeze(-1)`.** `LSTMRegressor.forward` face deja `squeeze(-1)`, iar `universal_trainer` aplica inca un `.squeeze(-1)` pe iesire -> risc de colaps al dimensiunii la `batch=1`.
   - **Reparat:** eliminat `.squeeze(-1)` din trainer; iesirea modelului este folosita direct, iar la evaluare se aplica `np.ravel()` defensiv.

**Imbunatatiri de antrenare NN aliniate cu `nn_train.py`:** bucla de antrenare din `universal_trainer` foloseste acum `Adam` + `MSELoss` + `ReduceLROnPlateau(patience=5, factor=0.5)` + gradient clipping `max_norm=1.0` + early stopping (`patience=7`), cu permutare determinista (`torch.Generator` pe `SEED=42`).

**Verificare end-to-end (set sintetic, 25 pompe industriale, LSTM, `window=20`, `epochs=15`, split aleatoriu 3-way pe utilaje):**
- Metrici **pe setul de TEST neatins** (utilaje care nu au participat nici la antrenare, nici la selectia `best_state`): `RMSE = 12.72` | `MAE = 9.94` | `NASA Score = 862.23` | `Crit. RMSE = 6.50`.
- `scaler is None in checkpoint: False` (C2 confirmat).
- Inferenta end-to-end: `RUL prezis = 22.55`, `status = CRITIC` pentru un utilaj cu RUL real = 15 (flux complet trainer -> checkpoint cu scaler -> inferenta, fara erori de forma la `batch=1`).
- Logat in `universal_experiments` cu `eval_split='test'`, `strategie_split=random_3way`.

> **Observatie importanta privind comparabilitatea:** metricile din Experiment 10 sunt calculate pe un **set de test separat, neatins** (bias eliminat), spre deosebire de rularile anterioare care raportau pe validare. Prin urmare, cifrele nu sunt direct comparabile numeric cu cele anterioare — reflecta un protocol de evaluare mai strict si mai onest. Coloana `eval_split` din baza de date permite filtrarea clara intre cele doua regimuri.

---

### Experiment 11 — Reparatii probleme medii M1-M6 si restructurare in pachetul `pdm/`
- **Data:** 17.12.2026

**Probleme medii reparate:**

1. **M3 (path traversal).** `checkpointing.py` sanitizeaza acum `machine_type` prin regex `^[A-Za-z0-9_-]+$` (`sanitize_machine_type`) si verifica, prin `os.path.commonpath`, ca fisierul salvat ramane in interiorul `models/`. `api_service.py` valideaza `machine_type` la `/machines/train`, `_get_engine` si `_get_processor`. Verificat: `../etc/passwd`, `a/b`, `x..y`, `sp ace` respinse; `Pompa_Hala-1` acceptat.
2. **M4 (concurenta SQLite).** `telemetry_stream.py` foloseste un helper `_connect()` cu `timeout=30.0` si `PRAGMA journal_mode=WAL` + `PRAGMA synchronous=NORMAL` pentru toate conexiunile (init, persist, citire alerte).
3. **M1 & M2 (parametri per profil).** `rul_cap`, `warn_threshold`, `crit_threshold` sunt configurabile in `train_machine_profile` si se salveaza in checkpoint (`checkpointing.py`). `inference_engine.py` le citeste din checkpoint cu fallback la valorile din `config.py` pentru checkpoint-urile vechi. Verificat: `warn/crit = 40.0/20.0` salvate si reincarcate corect.
4. **M5 (feature engineering temporal pentru RandomForest).** `preprocessing.extract_temporal_features` calculeaza per trasatura media, deviatia standard, minimul, maximul si panta pe fereastra (F*5 trasaturi). Opt-in via `rf_temporal_features=True`; flag-ul se salveaza in checkpoint si inferenta aplica exact aceeasi transformare. Verificat end-to-end.
5. **M6 (normalizare conditionata pe regim).** Clasa `preprocessing.RegimeNormalizer` (KMeans pe coloanele de regim + scaler z-score separat per regim), fit strict pe train, picklabila in checkpoint. Opt-in via `use_regime_normalization=True` (nu afecteaza profilurile cu un singur regim). Test sintetic cu 2 regimuri: `RMSE = 8.90` (LSTM), `RMSE = 8.40` (RF temporal) pe setul de test.

**Restructurare in pachetul `pdm/`:**
- intreg codul sursa a fost mutat in pachetul `pdm/` pe responsabilitati: `pdm/data/` (preprocessing), `pdm/models/` (nn_model, checkpointing, metrics), `pdm/training/` (universal_trainer, nn_train, baseline_rf, database, compare_models, lstm_train, bilstm_train), `pdm/inference/` (inference_engine, telemetry_stream), `pdm/api/` (api_service);
- `pdm/config.py` este sursa unica pentru caile absolute (`DATA_DIR`, `MODELS_DIR`, `PLOTS_DIR`, `DB_PATH`) si constante (`RUL_CAP`, `WINDOW_SIZE`, `SEED`, praguri); toate caile relative hardcodate au fost inlocuite cu aceste constante;
- importurile interne folosesc acum pachetul `pdm.*`; adaugate `__init__.py` in fiecare subpachet;
- `data/`, `models/`, `plots/`, `pdm_database.db` raman la radacina (neatinse); `EXPERIMENT_LOG.md` mutat in `docs/`; adaugat `README.md` la radacina cu structura si comenzile exacte;
- scripturile se ruleaza ca module: `python -m pdm.training.lstm_train`, `python -m pdm.inference.telemetry_stream`, `uvicorn pdm.api.api_service:app --reload` etc.

**Verificari end-to-end pe noua structura (toate trecute):**
- compilare completa a pachetului `pdm/` fara erori;
- import `pdm.api.api_service` reusit; `list_machines()` vede cele 9 checkpoint-uri reale din `models/` (FD001-FD004 LSTM + RandomForest, Pompa_Industriala_Hala1 LSTM);
- `python -m pdm.training.universal_trainer`: antrenare 3-way + checkpoint cu cale absoluta corecta + inferenta; metrici pe TEST `RMSE = 10.86`, `MAE = 7.94`, `NASA = 602.27`, `Crit. RMSE = 5.39`, `eval_split='test'`;
- `python -m pdm.inference.telemetry_stream`: 95 evenimente scrise in `pdm_database.db` (ultimul ciclu RUL ~5.9, status CRITIC), degradare monotona corecta;
- caile `config.PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `DB_PATH` rezolva corect indiferent de directorul de rulare.

> **Nota de compatibilitate:** checkpoint-urile care au picklat un `RegimeNormalizer` sub vechiul layout (doua artefacte de test din Experiment 10) nu mai pot fi incarcate dupa mutare, deoarece referinta de modul s-a schimbat (`preprocessing` -> `pdm.data.preprocessing`); au fost eliminate. Checkpoint-urile C-MAPSS si pompa (StandardScaler sklearn sau `scaler=None`) nu sunt afectate. Checkpoint-urile noi se salveaza sub calea de modul `pdm.*` si se incarca corect.

---

### Experiment 12 — Regenerare completa a checkpoint-urilor C-MAPSS cu scaler (validare fix C2) pe structura `pdm/`
- **Data:** 17.12.2026
- **Mediu:** Conda `pdm` (Python 3.11, PyTorch 2.15.0+cpu), rulare pe CPU, `SEED = 42`.
- **Context:** toate cele 12 checkpoint-uri C-MAPSS (`FD001`-`FD004` x {LSTM, BiLSTM, RandomForest}) au fost reantrenate pe noua structura de pachet `pdm/`, pentru ca fix-ul C2 sa persiste `StandardScaler`-ul real in fiecare artefact (inainte era `scaler=None`).

**Configuratii de antrenare (identice cu experimentele anterioare):**
- LSTM / BiLSTM: `hidden_size=64`, `num_layers=2`, `dropout=0.2`, `epochs=40`, `batch_size=512`, `lr=1e-3`, `ReduceLROnPlateau(patience=5)`, gradient clipping `max_norm=1.0`, early stopping `patience=7`, split intern 90/10 pentru `val_loss`.
- RandomForest: `n_estimators=150`, `max_depth=14`, `random_state=42`; antrenat pe ultimul pas al ferestrei (`window[:, -1, :]`), fara feature engineering temporal (M5 ramane opt-in doar in `universal_trainer`).
- Protocol de evaluare C-MAPSS: antrenare plafonata la `RUL=125`, evaluare pe setul oficial de test cu RUL real neplafonat.

**Timpi:** LSTM total `750.7s`; BiLSTM total `1722.3s`.

**Verificare pe disc si in baza de date (toate confirmate):**
- cele 12 checkpoint-uri din `models/` au `scaler` salvat si diferit de `None`; `n_features_in_` al scaler-ului coincide exact cu numarul de trasaturi active (17 / 24 / 18 / 24);
- `pdm_database.db` (tabela `metrics_summary`) contine exact cele 12 randuri cu valorile de mai jos;
- graficele exista in `plots/`: `comparatie_LSTM_20261217_101645.png`, `comparatie_BiLSTM_20261217_104534.png`, `comparatie_RandomForest_20261217_115827.png`.

**Tabel comparativ (stare curenta in `pdm_database.db`):**

| Subset | Model | Trasaturi | Unitati Test | RMSE | MAE | NASA Score ($S$) | Crit. RMSE ($\le 30$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FD001** | **LSTM** | 17 | 100 | **17.21** | 13.05 | **535.71** | **3.77** |
| **FD001** | BiLSTM | 17 | 100 | 17.68 | 13.23 | 553.70 | 4.34 |
| **FD001** | RandomForest | 17 | 100 | 17.78 | **12.90** | 870.47 | 16.84 |
| **FD002** | LSTM | 24 | 259 | 30.20 | **19.82** | 27963.26 | **5.47** |
| **FD002** | BiLSTM | 24 | 259 | 30.71 | 21.44 | 18283.13 | 6.07 |
| **FD002** | **RandomForest** | 24 | 259 | **29.34** | 20.71 | **11400.06** | 12.53 |
| **FD003** | LSTM | 18 | 100 | 18.51 | 12.82 | 782.95 | **3.71** |
| **FD003** | **BiLSTM** | 18 | 100 | **17.30** | **12.46** | **673.60** | 5.34 |
| **FD003** | RandomForest | 18 | 100 | 21.19 | 16.39 | 1978.49 | 10.16 |
| **FD004** | **LSTM** | 24 | 248 | **30.84** | **21.93** | 10183.39 | **9.24** |
| **FD004** | BiLSTM | 24 | 248 | 32.61 | 25.03 | 16566.94 | 14.95 |
| **FD004** | RandomForest | 24 | 248 | 31.06 | 23.50 | **8754.57** | 15.63 |

**Analiza anomaliilor (cauza comuna: regimurile multiple ne-normalizate pe `FD002`/`FD004`):**

1. **`FD002` LSTM: `NASA = 27963` desi `RMSE = 30.20` si `Crit. RMSE = 5.47`.** NASA score este exponential si asimetric (`exp(d/10)-1` pentru supra-estimare / predictie tardiva, `exp(-d/13)-1` pentru sub-estimare). Cateva unitati pentru care modelul supra-estimeaza RUL cu ~70-80 cicluri contribuie fiecare cu sute-mii de puncte (`exp(80/10)-1 ~ 2980`), dominand suma pe cele 259 de unitati. RMSE (mediere patratica) si Crit. RMSE (doar `RUL <= 30`, valori mici) raman moderate. Cele trei metrici masoara aspecte diferite; nu exista inconsistenta.
2. **BiLSTM are `val_loss` mai mic decat LSTM pe `FD002`/`FD004`, dar RMSE/NASA pe test mai slabe pe `FD004`.** `val_loss` este MSE pe split-ul intern de validare al distributiei de antrenare (plafonata), in timp ce metricile de test sunt pe RUL real neplafonat. Capacitatea mai mare a BiLSTM (bidirectional) fiteaza mai bine validarea in-distribution, dar overfiteaza semnalul cu regimuri amestecate si generalizeaza mai slab pe coada neplafonata a testului. Divergenta validare/test clasica, amplificata de regimurile ne-separate.
3. **RandomForest are `Crit. RMSE` mare pe toate subseturile (16.84 / 12.53 / 10.16 / 15.63).** RF foloseste doar ultimul pas temporal al ferestrei (fara context temporal). In zona critica (`RUL <= 30`) semnalul de degradare este cel mai dinamic, exact unde un model cu un singur instantaneu este cel mai slab; retelele recurente, care vad traiectoria pe 30 de cicluri, reduc `Crit. RMSE` de 2-4 ori.
4. **Regimul unic vs. multiplu.** Pe `FD001` si `FD003` (regim unic) modelele recurente obtin cele mai bune scoruri. Pe `FD002`/`FD004` (6 regimuri) toate modelele se degradeaza; separarea prin normalizare conditionata pe regim (`RegimeNormalizer`, deja disponibil in `universal_trainer` via `use_regime_normalization=True`) nu este inca integrata in pipeline-ul C-MAPSS din `prepare_subset` — directie urmatoare.

---

### Experiment 13 — Verificare REST API pe structura `pdm/` (`GET /machines`, inferenta, alerte) + ruta root
- **Data:** 17.12.2026
- **Mediu:** Conda `pdm` (Python 3.11), FastAPI 0.168.1, Starlette 1.10.0, Uvicorn 0.56.0. Server pornit cu `uvicorn pdm.api.api_service:app --reload`.
- **Context:** validarea stratului REST dupa regenerarea celor 12 checkpoint-uri C-MAPSS cu `scaler` (Experiment 12). `GET /` a intors `404 Not Found` (normal, fara ruta root), iar `GET /machines` a intors `200 OK` cu 13 profiluri (12 C-MAPSS + pompa industriala).

**Verificare `GET /machines` fata de disc si DB (13/13 OK):**
- toate cele 13 checkpoint-uri din `models/` au `scaler` salvat si diferit de `None`;
- `window_size` din raspuns coincide cu checkpoint-ul pe disc (30 pentru C-MAPSS, 20 pentru pompa);
- `n_features` si lista completa `active_features` din raspuns coincid exact cu checkpoint-ul pe disc pentru toate profilurile (inclusiv diferenta corecta `FD001` fara `sensor_10` / `FD003` cu `sensor_10`);
- `n_features` coincide cu `pdm_database.db` (`metrics_summary`) pentru cele 12 profiluri C-MAPSS; pompa apare `n/a` in `metrics_summary` (a fost logata in `universal_experiments`), ceea ce este corect, nu o eroare.

**Verificare flux de inferenta prin endpoint-uri (fara erori):**
- `POST /predict/rul` (FD001 / LSTM, istoric real al unitatii 1 din `test_FD001.txt`): `rul_predicted = 122.94`, `status = NORMAL`, `padded_cycles = 0`, `n_samples_used = 30`;
- `POST /telemetry/ingest` (3 citiri succesive, buffer glisant per utilaj): RUL ~117-119, `status = NORMAL`, fara erori;
- `GET /alerts` (FD001 / LSTM): `200 OK`, intoarce evenimente din `pdm_database.db`;
- `GET /health`: `200 OK`, `{"status":"ok","version":"0.1.0-alpha"}`.
- Verificarea s-a facut apeland direct functiile de endpoint din `pdm.api.api_service` (modulul `httpx` necesar pentru `TestClient` nu este instalat in mediu), acelasi cod executat ca prin HTTP.

**Modificare aplicata — ruta root `GET /`:**
- adaugata o ruta simpla `GET /` care intoarce status scurt si legaturi utile (`/docs`, `/health`, `/machines`), ca `GET /` sa nu mai intoarca `404`; `/health` ramane verificarea de liveness pentru monitorizare. Confirmat: ruta `/` este inregistrata in aplicatie si `root()` intoarce payload-ul asteptat.

---

## Concluzii intermediare si directii urmatoare

1. **Avantajul modelelor recurente pe regim unic (`FD001`, `FD003`):** `LSTM` obtine cel mai bun scor pe `FD001` (`RMSE = 17.21`, `NASA Score = 535.71`, `Crit. RMSE = 3.77`), iar `BiLSTM` domina `FD003` (`RMSE = 17.30`, `MAE = 12.46`, `NASA Score = 673.60`). In zona critica (`RUL <= 30`), retelele recurente reduc eroarea de **2 pana la 4 ori** fata de `RandomForest`.
2. **Impactul protocolului de evaluare si al regimurilor multiple (`FD002`, `FD004`):** Evaluarea corecta pe RUL neplafonat arata o crestere semnificativa a erorii pe `FD002` si `FD004` fata de evaluarea plafonata din Tabela 5 (`17.43` -> `29.34` la RF), deoarece cele 6 regimuri de operare nu sunt inca separate prin normalizare conditionata pe regim.
3. **Urmatorii pasi planificati:**
   1. Conectarea `RegimeNormalizer` in `prepare_subset()` pentru `FD002`/`FD004` si activarea feature engineering-ului temporal pentru `RandomForest` pe C-MAPSS.
  2. Experimente cu variatii ale ferestrei `T` si `hidden_size`.
  3. Validarea `universal_trainer` pe un set real public de la alte utilaje industriale (non-C-MAPSS).
  4. Interfata UI (Streamlit / web) peste REST API, daca va fi necesara pentru demo.