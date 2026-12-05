
import json

import torch

from config.config import DEVICE, ARTIFACTS_DIR
from image_classification.preprocessing import get_transforms


def load_class_names():
    """Noms des 56 classes, indexés par class_id (artifacts/class_names.json)."""

    path = ARTIFACTS_DIR / "class_names.json"

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def predict_image(model, image, class_names, top_k=5):
    """
    Prédit la classe d'une image PIL avec le même prétraitement
    que la validation/le test (Letterbox + normalisation ImageNet).

    Retourne une liste de (nom_de_classe, probabilité) triée
    par probabilité décroissante.
    """

    transform = get_transforms("test")

    tensor = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    model.eval()

    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]

    values, indices = torch.topk(probabilities, k=top_k)

    return [
        (class_names[i], float(v))
        for v, i in zip(values.cpu(), indices.cpu())
    ]
