import torch

from stock_prediction.model import BiLSTMForecaster


def test_output_shape():
    model = BiLSTMForecaster().eval()
    with torch.no_grad():
        out = model(torch.randn(4, 60, 1))
    assert out.shape == (4, 20)
