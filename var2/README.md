# PdM Universal RUL Backend

Backend inteligent de mentenanta predictiva (PdM) pentru estimarea duratei de
viata ramase (Remaining Useful Life, RUL) a utilajelor industriale pe baza
datelor de la senzori. NASA C-MAPSS (FD001-FD004) este benchmark-ul initial de
validare, dar arhitectura este agnostica de tipul echipamentului: se poate
antrena pe orice set de date nou si poate rula inferenta RUL in timp real,
ciclu cu ciclu, printr-un REST API (FastAPI).

## Structura proiectului

```
<root>/
├── pdm/                        pachetul python (cod sursa)
│   ├── config.py               cai absolute + constante (sursa unica de adevar)
│   ├── data/
│   │   └── preprocessing.py    incarcare, normalizare globala / pe regim, ferestre glisante
│   ├── models/
│   │   ├── nn_model.py         arhitectura LSTM / BiLSTM
│   │   ├── checkpointing.py    salvare / incarcare checkpoint-uri (+ scaler, metadate)
│   │   └── metrics.py          RMSE, MAE, NASA Score, Crit. RMSE
│   ├── training/
│   │   ├── universal_trainer.py  pipeline agnostic (train/val/test, GroupKFold, test_df)
│   │   ├── nn_train.py           antrenare LSTM / BiLSTM pe C-MAPSS
│   │   ├── baseline_rf.py        baseline Random Forest pe C-MAPSS
│   │   ├── database.py           persistenta SQLite (predictions, metrics_summary)
│   │   ├── compare_models.py     tabel + grafice comparative
│   │   ├── lstm_train.py         entry point LSTM
│   │   └── bilstm_train.py       entry point BiLSTM
│   ├── inference/
│   │   ├── inference_engine.py   motor universal de inferenta RUL
│   │   └── telemetry_stream.py   procesor de telemetrie in timp real
│   └── api/
│       └── api_service.py      stratul REST (FastAPI)
├── data/                       seturile C-MAPSS si CSV-uri de utilaje (nemutat)
├── models/                     checkpoint-uri .pt / .joblib (nemutat)
├── plots/                      grafice generate (nemutat)
├── docs/
│   └── EXPERIMENT_LOG.md        jurnalul de experimente
├── pdm_database.db             baza de date SQLite (nemutat)
└── README.md
```

Toate caile catre `data/`, `models/`, `plots/` si `pdm_database.db` sunt
ancorate absolut in `pdm/config.py` fata de radacina proiectului, deci
comenzile functioneaza indiferent de directorul curent.

## Mediu

Conda `pdm` (Python 3.11, PyTorch CPU, scikit-learn, pandas, matplotlib, fastapi,
uvicorn). Toate comenzile se ruleaza cu interpretorul din acest mediu.

```bat
conda activate pdm
cd D:\Licenta_PdM\cod\var2
```

## Comenzi

Antrenare (ruleaza din radacina proiectului):

```bat
:: pipeline universal agnostic (demo pompa sintetica: train/val/test + inferenta)
python -m pdm.training.universal_trainer

:: antrenare LSTM pe C-MAPSS FD001-FD004
python -m pdm.training.lstm_train

:: antrenare BiLSTM pe C-MAPSS FD001-FD004
python -m pdm.training.bilstm_train

:: baseline Random Forest pe C-MAPSS FD001-FD004
python -m pdm.training.baseline_rf

:: tabel + grafice comparative intre toate modelele din baza de date
python -m pdm.training.compare_models
```

Inferenta si telemetrie:

```bat
:: inferenta RUL pe C-MAPSS FD001 (LSTM si RandomForest)
python -m pdm.inference.inference_engine

:: simulare flux de telemetrie live (ciclu cu ciclu) + salvare alerte in SQLite
python -m pdm.inference.telemetry_stream
```

REST API (FastAPI):

```bat
uvicorn pdm.api.api_service:app --reload
```

Endpoint-uri principale:
- `GET  /health`            stare serviciu
- `GET  /machines`          listeaza profilurile si modelele din `models/`
- `POST /predict/rul`       calculeaza RUL pentru un istoric JSON
- `POST /telemetry/ingest`  preia o citire live si salveaza alertele
- `GET  /alerts`            ultimele alerte ATENTIE / CRITIC
- `POST /machines/train`    antreneaza un profil nou dintr-un CSV incarcat

## Metodologie (pe scurt)

- ferestre glisante `T=30`, pas 1, edge-padding pentru secvente scurte;
- plafonare RUL la 125 doar pe antrenare; validare si test pe RUL real neplafonat;
- fara data leakage: split strict pe utilaje, scaler si selectia senzorilor
  activi fit-uite doar pe train;
- metrici: RMSE, MAE, NASA Score (asimetric), Crit. RMSE (RUL <= 30);
- reproducibilitate: `SEED = 42` (random, numpy, torch).
