import numpy as np

from stock_prediction.preprocessing import make_windows, chronological_split


def test_windows_shapes_and_normalisation():
    close = np.linspace(100, 200, 300)
    X, y = make_windows(close, window=60, horizon=20)
    assert X.shape == (300 - 60 - 20 + 1, 60, 1)
    assert y.shape == (X.shape[0], 20)
    # le dernier point de chaque fenêtre vaut 0 (cours / cours - 1)
    assert np.allclose(X[:, -1, 0], 0.0)


def test_split_is_chronological():
    X = np.arange(100, dtype="float32").reshape(100, 1, 1)
    y = np.arange(100, dtype="float32").reshape(100, 1)
    s = chronological_split(X, y)
    assert s["train"][0].max() < s["valid"][0].min() < s["test"][0].min()
