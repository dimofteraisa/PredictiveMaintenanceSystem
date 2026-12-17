"""
pdm/config.py
-------------
sursa unica de adevar pentru caile proiectului.

toate caile sunt ancorate absolut fata de radacina proiectului (calculata din
locatia acestui fisier), astfel incat scripturile sa functioneze indiferent de
directorul curent din care sunt rulate.

structura asteptata la radacina (nemodificata de restructurare):
    <root>/data/              seturile c-mapss si csv-uri de utilaje
    <root>/models/            checkpoint-uri (.pt / .joblib)
    <root>/plots/             grafice generate
    <root>/pdm_database.db    baza de date sqlite
"""

import os

# radacina proiectului = folderul care contine pachetul pdm/
# config.py se afla in <root>/pdm/config.py -> urcam doua niveluri
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
DB_PATH = os.path.join(PROJECT_ROOT, "pdm_database.db")

# hiperparametri si constante metodologice (configurabile dintr-un singur loc)
RUL_CAP = 125
WINDOW_SIZE = 30
STEP_SIZE = 1
SEED = 42

# praguri implicite de alertare (pot fi suprascrise per profil in checkpoint)
WARN_THRESHOLD = 50.0
CRIT_THRESHOLD = 30.0
