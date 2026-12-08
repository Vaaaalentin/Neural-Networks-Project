from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sports_10"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

HISTORY_COLUMNS = ["accuracy", "loss", "val_accuracy", "val_loss"]


def model_paths(model_name):
    return MODELS_DIR / f"{model_name}.keras", RESULTS_DIR / f"{model_name}.csv"


def save_history(history, path):
    pd.DataFrame(history.history)[HISTORY_COLUMNS].rename_axis("epoch").to_csv(path)


def predict_test(model, test_ds):
    probs = model.predict(test_ds, verbose=0)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    return y_true, probs.argmax(axis=1), probs
