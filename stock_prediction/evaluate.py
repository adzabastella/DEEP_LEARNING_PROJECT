
import numpy as np
import torch

from config.config import (
    DEVICE,
    ARTIFACTS_DIR,
    STOCK_WINDOW,
    STOCK_MODEL_FILENAME
)
from stock_prediction.model import BiLSTMForecaster


def load_best_model():

    model_path = ARTIFACTS_DIR / STOCK_MODEL_FILENAME

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}. "
            "Lancez d'abord : python -m stock_prediction.train"
        )

    model = BiLSTMForecaster().to(DEVICE)

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def _metrics(true, pred):

    return {
        "MAE": float(np.mean(np.abs(true - pred))),
        "RMSE": float(np.sqrt(np.mean((true - pred) ** 2))),
        "MAPE_%": float(np.mean(np.abs((true - pred) / true)) * 100)
    }


def evaluate_model(model, split, close):
    """
    Évalue le modèle sur le jeu de test, en prix réels (USD),
    et le compare à une baseline naïve (dernier cours reporté
    sur les 20 jours).
    """

    model.eval()

    X_test, y_test = split["test"]
    i_valid = split["indices"][1]

    with torch.no_grad():
        predictions = model(
            torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
        ).cpu().numpy()

    # Cours de référence de chaque fenêtre (dernier jour connu)
    first_predicted_day = np.arange(i_valid, i_valid + len(X_test)) + STOCK_WINDOW
    reference = np.asarray(close)[first_predicted_day - 1][:, None]

    true_prices = reference * (1 + y_test)
    predicted_prices = reference * (1 + predictions)
    naive_prices = np.repeat(reference, y_test.shape[1], axis=1)

    return {
        "bilstm": _metrics(true_prices, predicted_prices),
        "naive": _metrics(true_prices, naive_prices)
    }
