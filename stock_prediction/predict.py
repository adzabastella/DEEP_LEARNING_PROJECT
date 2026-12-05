
import numpy as np
import torch

from config.config import DEVICE, STOCK_WINDOW
from stock_prediction.preprocessing import future_business_days


def forecast(model, close, window=STOCK_WINDOW):
    """
    Prévoit les 20 prochains cours à partir des 'window' derniers.
    Retourne un tableau de prix (USD).
    """

    past = np.asarray(close[-window:], dtype="float64")
    reference = past[-1]

    x = ((past / reference) - 1.0).astype("float32")
    x = torch.tensor(x).reshape(1, window, 1).to(DEVICE)

    model.eval()

    with torch.no_grad():
        relative = model(x).cpu().numpy()[0]

    return reference * (1.0 + relative)


def forecast_with_dates(model, prices):
    """Prévision + dates ouvrées correspondantes (DataFrame 'prices')."""

    values = forecast(model, prices["Close"].values)
    dates = future_business_days(prices.index[-1], len(values))

    return dates, values
