# lstm_train.py
# punct de intrare pentru antrenarea modelului lstm pe seturile nasa c-mapss
#
# rulare (toate subsetele):
#   conda activate pdm && python lstm_train.py
#
# rulare rapida pe un singur subset:
#   python lstm_train.py  <- modifica subsets=["FD001"] mai jos
#
# rezultatele se salveaza in pdm_database.db cu model_name='LSTM'.
# graficul se salveaza in plots/comparatie_LSTM_<timestamp>.png

from pdm.training.nn_train import run

if __name__ == "__main__":
    run(
        model_name="LSTM",
        bidirectional=False,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        epochs=40,
        batch_size=512,
        lr=1e-3,
        subsets=None   # None = toate FD001-FD004; ex. ["FD001"] pt test rapid
    )
