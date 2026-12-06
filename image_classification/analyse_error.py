
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import DataLoader

from config.config import (
    DEVICE,
    ARTIFACTS_DIR,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS,
)

from image_classification.dataset import FruitDataset
from image_classification.preprocessing import get_transforms
from image_classification.model import FruitMobileNetV3Small


def load_model():
    """Charge le modèle MobileNetV3-Small entraîné."""

    checkpoint_path = (
        Path(ARTIFACTS_DIR) / "best_fruit_mobilenet_v3_small.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {checkpoint_path}"
        )

    model = FruitMobileNetV3Small(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint
    )

    model.load_state_dict(state_dict)
    model.eval()

    print(f"Modèle chargé depuis : {checkpoint_path}")

    return model


def analyze_errors():
    """Analyse les prédictions du modèle sur le jeu de test."""

    output_dir = (
        Path(ARTIFACTS_DIR) / "mobilenet_evaluation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chargement du jeu de test
    test_dataset = FruitDataset(
        partition="test",
        transform=get_transforms("test")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print(f"Nombre d'images à analyser : {len(test_dataset)}")

    # 2. Construction du dictionnaire des classes
    class_names = {}

    for sample in test_dataset.samples:
        class_id = int(sample["class_id"])
        class_name = sample["class_name"]

        if class_id in class_names:
            if class_names[class_id] != class_name:
                raise ValueError(
                    f"Plusieurs noms associés à la classe {class_id}"
                )

        class_names[class_id] = class_name

    # 3. Chargement du modèle
    model = load_model()

    all_predictions = []
    errors = []

    sample_index = 0

    # 4. Prédictions
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            logits = model(images)

            probabilities = torch.softmax(logits, dim=1)

            confidences, predictions = torch.max(
                probabilities,
                dim=1
            )

            top2_probabilities, top2_indices = torch.topk(
                probabilities,
                k=2,
                dim=1
            )

            for i in range(len(labels)):

                sample = test_dataset.samples[sample_index]

                true_class_id = int(labels[i].item())
                predicted_class_id = int(predictions[i].item())

                true_class_name = class_names[true_class_id]
                predicted_class_name = class_names[predicted_class_id]

                confidence = float(confidences[i].item())

                top2_class_1 = int(top2_indices[i][0].item())
                top2_class_2 = int(top2_indices[i][1].item())

                top2_confidence_1 = float(
                    top2_probabilities[i][0].item()
                )

                top2_confidence_2 = float(
                    top2_probabilities[i][1].item()
                )

                prediction_record = {
                    "image_path": str(sample["image_path"]),
                    "true_class_id": true_class_id,
                    "true_class_name": true_class_name,
                    "predicted_class_id": predicted_class_id,
                    "predicted_class_name": predicted_class_name,
                    "confidence": confidence,
                    "top2_class_name": class_names[top2_class_2],
                    "top2_confidence": top2_confidence_2,
                    "correct": true_class_id == predicted_class_id,
                }

                all_predictions.append(prediction_record)

                if true_class_id != predicted_class_id:

                    error_record = {
                        **prediction_record,
                        "top1_class_name": class_names[top2_class_1],
                        "top1_confidence": top2_confidence_1,
                    }

                    errors.append(error_record)

                sample_index += 1

    # 5. Sauvegarde des résultats
    predictions_df = pd.DataFrame(all_predictions)
    errors_df = pd.DataFrame(errors)

    predictions_path = output_dir / "all_test_predictions.csv"
    errors_path = output_dir / "misclassified_images.csv"

    predictions_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig"
    )

    errors_df.to_csv(
        errors_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 6. Affichage du bilan
    total = len(all_predictions)
    number_errors = len(errors)
    accuracy = (
        (total - number_errors) / total * 100
        if total > 0 else 0
    )

    print("\n" + "=" * 55)
    print("BILAN DE L'ANALYSE DES ERREURS")
    print("=" * 55)

    print(f"Images analysées : {total}")
    print(f"Prédictions correctes : {total - number_errors}")
    print(f"Prédictions incorrectes : {number_errors}")
    print(f"Accuracy recalculée : {accuracy:.2f}%")

    print(f"\nRésultats enregistrés dans : {output_dir}")

    if errors_df.empty:
        print("\nAucune erreur de classification détectée.")
        return

    # 7. Analyse des erreurs par classe réelle
    errors_by_class = (
        errors_df
        .groupby("true_class_name")
        .size()
        .sort_values(ascending=False)
    )

    print("\nClasses les plus souvent mal classées :")
    print(errors_by_class.head(10).to_string())

    # 8. Création d'une galerie des erreurs
    # On privilégie les erreurs faites avec la confiance la plus élevée.
    gallery_df = (
        errors_df
        .sort_values("confidence", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    n_images = len(gallery_df)
    n_cols = 4
    n_rows = (n_images + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 4 * n_rows)
    )

    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, ax in enumerate(axes):

        if i >= n_images:
            ax.axis("off")
            continue

        row = gallery_df.iloc[i]

        image_path = Path(row["image_path"])

        try:
            image = Image.open(image_path).convert("RGB")

            ax.imshow(image)

            ax.set_title(
                f"Réel : {row['true_class_name']}\n"
                f"Prédit : {row['predicted_class_name']}\n"
                f"Confiance : {row['confidence']:.1%}",
                fontsize=9
            )

        except Exception as error:
            ax.text(
                0.5,
                0.5,
                f"Image inaccessible\n{error}",
                ha="center",
                va="center"
            )

        ax.axis("off")

    plt.tight_layout()

    gallery_path = output_dir / "error_gallery.png"

    plt.savefig(
        gallery_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nGalerie des erreurs créée :")
    print(gallery_path)


if __name__ == "__main__":
    analyze_errors()
