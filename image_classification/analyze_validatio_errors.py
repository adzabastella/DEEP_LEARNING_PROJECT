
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

    checkpoint_path = (
        Path(ARTIFACTS_DIR)
        / "best_fruit_mobilenet_v3_small.pth"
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


def analyze_validation_errors():

    output_dir = (
        Path(ARTIFACTS_DIR)
        / "mobilenet_validation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chargement du jeu de validation

    dataset = FruitDataset(
        partition="valid",
        transform=get_transforms("valid")
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print(f"Images de validation : {len(dataset)}")

    # 2. Dictionnaire des classes

    class_names = {}

    for sample in dataset.samples:

        class_id = int(sample["class_id"])
        class_name = sample["class_name"]

        if (
            class_id in class_names
            and class_names[class_id] != class_name
        ):
            raise ValueError(
                f"Noms différents pour la classe {class_id}"
            )

        class_names[class_id] = class_name

    # 3. Chargement du modèle

    model = load_model()

    predictions_records = []
    errors_records = []

    sample_index = 0

    # 4. Prédictions

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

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

                sample = dataset.samples[sample_index]

                true_id = int(labels[i].item())
                predicted_id = int(predictions[i].item())

                true_name = class_names[true_id]
                predicted_name = class_names[predicted_id]

                confidence = float(confidences[i].item())

                record = {
                    "image_path": str(sample["image_path"]),
                    "true_class_id": true_id,
                    "true_class_name": true_name,
                    "predicted_class_id": predicted_id,
                    "predicted_class_name": predicted_name,
                    "confidence": confidence,
                    "top2_class_name": class_names[
                        int(top2_indices[i][1].item())
                    ],
                    "top2_confidence": float(
                        top2_probabilities[i][1].item()
                    ),
                    "correct": true_id == predicted_id
                }

                predictions_records.append(record)

                if true_id != predicted_id:
                    errors_records.append(record)

                sample_index += 1

    # 5. Sauvegarde des résultats

    predictions_df = pd.DataFrame(predictions_records)
    errors_df = pd.DataFrame(errors_records)

    predictions_df.to_csv(
        output_dir / "all_validation_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    errors_df.to_csv(
        output_dir / "validation_misclassified_images.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 6. Bilan général

    total = len(predictions_df)
    correct = int(predictions_df["correct"].sum())
    incorrect = total - correct

    accuracy = correct / total * 100 if total else 0

    print("\n" + "=" * 55)
    print("BILAN DES ERREURS SUR LA VALIDATION")
    print("=" * 55)

    print(f"Images analysées : {total}")
    print(f"Prédictions correctes : {correct}")
    print(f"Prédictions incorrectes : {incorrect}")
    print(f"Accuracy : {accuracy:.2f}%")

    if errors_df.empty:
        print("\nAucune erreur détectée.")
        return

    # 7. Classes les plus souvent mal classées

    errors_by_class = (
        errors_df
        .groupby("true_class_name")
        .size()
        .sort_values(ascending=False)
    )

    print("\nClasses les plus souvent mal classées :")
    print(errors_by_class.head(15).to_string())

    # 8. Confusions les plus fréquentes

    confusions = (
        errors_df
        .groupby([
            "true_class_name",
            "predicted_class_name"
        ])
        .size()
        .reset_index(name="nombre_erreurs")
        .sort_values("nombre_erreurs", ascending=False)
    )

    confusions.to_csv(
        output_dir / "validation_confusions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPrincipales confusions :")
    print(confusions.head(15).to_string(index=False))

    # 9. Galerie des erreurs

    gallery = (
        errors_df
        .sort_values("confidence", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    n_cols = 4
    n_rows = (len(gallery) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 4 * n_rows)
    )

    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, ax in enumerate(axes):

        if i >= len(gallery):
            ax.axis("off")
            continue

        row = gallery.iloc[i]

        try:
            image = Image.open(
                row["image_path"]
            ).convert("RGB")

            ax.imshow(image)

            ax.set_title(
                f"Réel : {row['true_class_name']}\n"
                f"Prédit : {row['predicted_class_name']}\n"
                f"Confiance : {row['confidence']:.1%}",
                fontsize=9
            )

        except Exception as error:
            ax.text(
                0.5, 0.5,
                f"Erreur : {error}",
                ha="center",
                va="center"
            )

        ax.axis("off")

    plt.tight_layout()

    gallery_path = (
        output_dir / "validation_error_gallery.png"
    )

    plt.savefig(
        gallery_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nGalerie créée : {gallery_path}")
    print(f"Résultats enregistrés dans : {output_dir}")


if __name__ == "__main__":
    analyze_validation_errors()
