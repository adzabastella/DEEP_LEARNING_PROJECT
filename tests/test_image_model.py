import torch

from image_classification.model import FruitCNN


def test_output_shape():
    model = FruitCNN(num_classes=56).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 56)
