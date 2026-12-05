
import numpy as np
import pandas as pd

from config.config import (
    STOCK_TICKER,
    STOCK_START_DATE,
    STOCK_WINDOW,
    STOCK_HORIZON,
    STOCK_TRAIN_RATIO,
    STOCK_VALID_RATIO,
    STOCK_DATA_DIR
)

STOCK_CSV_PATH = STOCK_DATA_DIR / f"{STOCK_TICKER}.csv"


def load_prices_from_csv(path_or_buffer):
    """
    Lit un fichier CSV contenant au minimum une colonne de date
    et une colonne de cours de clôture (Close).
    Retourne un DataFrame indexé par date avec la colonne 'Close'.
    """

    df = pd.read_csv(path_or_buffer)

    date_column = next(
        c for c in df.columns
        if c.lower() in ("date", "datetime", "unnamed: 0")
    )
    close_column = next(
        c for c in df.columns
        if c.lower() in ("close", "adj close", "adj_close")
    )

    prices = pd.DataFrame({
        "Close": pd.to_numeric(df[close_column], errors="coerce").values
    }, index=pd.to_datetime(df[date_column]))

    prices.index.name = "Date"

    return prices.dropna().sort_index()


def download_prices(ticker=STOCK_TICKER, start=STOCK_START_DATE):
    """
    Télécharge l'historique via yfinance (internet requis),
    le sauvegarde en CSV, et retourne le DataFrame.
    En cas d'échec, relit le CSV local s'il existe.
    """

    try:
        import yfinance as yf

        df = yf.download(
            ticker, start=start, auto_adjust=True, progress=False
        )

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Close"]].dropna()

        if len(df) > STOCK_WINDOW + STOCK_HORIZON + 200:
            STOCK_DATA_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(STOCK_CSV_PATH)
            return df

    except Exception as error:
        print("Téléchargement impossible :", error)

    if STOCK_CSV_PATH.exists():
        return load_prices_from_csv(STOCK_CSV_PATH)

    raise RuntimeError(
        "Aucune donnée disponible : connectez-vous à internet "
        f"ou placez un CSV (Date, Close) dans {STOCK_CSV_PATH}"
    )


def make_windows(close, window=STOCK_WINDOW, horizon=STOCK_HORIZON):
    """
    Construit les couples (entrée, cible) par fenêtre glissante.

    Chaque fenêtre est divisée par son dernier cours puis diminuée de 1 :
    le modèle apprend des variations relatives, indépendantes du niveau
    du prix. La cible contient les 'horizon' jours suivants, exprimés
    de la même façon.

    X : (n, window, 1)   y : (n, horizon)
    """

    close = np.asarray(close, dtype="float64")

    inputs, targets = [], []

    for i in range(window, len(close) - horizon + 1):

        past = close[i - window:i]
        reference = past[-1]

        inputs.append(past / reference - 1.0)
        targets.append(close[i:i + horizon] / reference - 1.0)

    X = np.array(inputs, dtype="float32")[..., None]
    y = np.array(targets, dtype="float32")

    return X, y


def chronological_split(X, y):
    """
    Découpe dans l'ordre du temps (aucun mélange) :
    train / valid / test.
    """

    n = len(X)
    i_train = int(n * STOCK_TRAIN_RATIO)
    i_valid = int(n * (STOCK_TRAIN_RATIO + STOCK_VALID_RATIO))

    return {
        "train": (X[:i_train], y[:i_train]),
        "valid": (X[i_train:i_valid], y[i_train:i_valid]),
        "test": (X[i_valid:], y[i_valid:]),
        "indices": (i_train, i_valid)
    }


def future_business_days(last_date, horizon=STOCK_HORIZON):
    """Dates ouvrées suivant la dernière date connue."""

    return pd.bdate_range(
        pd.Timestamp(last_date) + pd.Timedelta(days=1),
        periods=horizon
    )
