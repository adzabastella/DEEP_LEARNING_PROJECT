import torch
import torch.nn as nn

from config.config import DEVICE, ARTIFACTS_DIR
from image_classification.model import FruitCNN

def load_best_model():
    model_path = ARTIFACTS_DIR / "best_fruit_cnn.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    model = FruitCNN().to(DEVICE)

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model

def evaluate_model(model, test_loader):
    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            running_loss += loss.item() * images.size(0)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    test_loss = running_loss / total_samples
    test_accuracy = correct_predictions / total_samples

    return {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "predictions": all_predictions,
        "labels": all_labels
    }

