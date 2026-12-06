
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from config.config import (
    DEVICE,
    ARTIFACTS_DIR,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS
)

from image_classification.model import FruitMobileNetV3Small
from image_classification.dataset import FruitDataset
from image_classification.preprocessing import get_transforms


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_PATH = ARTIFACTS_DIR / "best_fruit_mobilenet_v3_small.pth"

RESULTS_DIR = ARTIFACTS_DIR / "mobilenet_evaluation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. CHARGEMENT DU MODÈLE
# =====================================================

def load_best_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    # Ne pas recharger les poids ImageNet :
    # nous chargeons directement notre checkpoint entraîné.
    model = FruitMobileNetV3Small(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.eval()

    print(f"Modèle chargé : {MODEL_PATH}")

    return model


# =====================================================
# 3. ÉVALUATION DU MODÈLE
# =====================================================

def evaluate_model(model, test_loader):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            running_loss += loss.item() * images.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    total_samples = len(all_labels)

    if total_samples == 0:
        raise ValueError("Le jeu de test est vide.")

    test_loss = running_loss / total_samples

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "test_loss": test_loss,
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1_macro": f1,
        "predictions": all_predictions,
        "labels": all_labels
    }


# =====================================================
# 4. RÉCUPÉRATION DES NOMS DES CLASSES
# =====================================================

def get_class_names(dataset):

    class_mapping = {}

    for sample in dataset.samples:

        class_id = sample["class_id"]
        class_name = sample["class_name"]

        if class_id in class_mapping:
            if class_mapping[class_id] != class_name:
                raise ValueError(
                    f"Classe incohérente pour l'identifiant {class_id}"
                )
        else:
            class_mapping[class_id] = class_name

    expected_ids = set(range(NUM_CLASSES))

    if set(class_mapping.keys()) != expected_ids:
        raise ValueError(
            "Les identifiants du jeu de test ne correspondent "
            "pas aux 56 classes attendues."
        )

    return [
        class_mapping[i]
        for i in range(NUM_CLASSES)
    ]


# =====================================================
# 5. RAPPORT DE CLASSIFICATION
# =====================================================

def save_classification_report(labels, predictions, class_names):

    report = classification_report(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = RESULTS_DIR / "classification_report.csv"

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    print("\nRAPPORT DE CLASSIFICATION")
    print("=" * 60)

    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=class_names,
            zero_division=0
        )
    )

    print(f"Rapport sauvegardé : {report_path}")


# =====================================================
# 6. MATRICE DE CONFUSION
# =====================================================

def save_confusion_matrix(labels, predictions, class_names):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES))
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_names,
        columns=class_names
    )

    csv_path = RESULTS_DIR / "confusion_matrix.csv"

    matrix_df.to_csv(
        csv_path,
        encoding="utf-8-sig"
    )

    plt.figure(figsize=(24, 20))

    plt.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues"
    )

    plt.title(
        "Matrice de confusion - MobileNetV3-Small",
        fontsize=16
    )

    plt.colorbar()

    plt.xticks(
        range(NUM_CLASSES),
        class_names,
        rotation=90,
        fontsize=6
    )

    plt.yticks(
        range(NUM_CLASSES),
        class_names,
        fontsize=6
    )

    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")

    plt.tight_layout()

    image_path = RESULTS_DIR / "confusion_matrix.png"

    plt.savefig(
        image_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Matrice sauvegardée : {csv_path}")
    print(f"Graphique sauvegardé : {image_path}")


# =====================================================
# 7. PROGRAMME PRINCIPAL
# =====================================================

def main():

    print("\n")
    print("=" * 60)
    print("ÉVALUATION DE MOBILENETV3-SMALL")
    print("=" * 60)

    print(f"Device : {DEVICE}")

    # Chargement du jeu de test
    test_dataset = FruitDataset(
        partition="test",
        transform=get_transforms("test")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=str(DEVICE).startswith("cuda")
    )

    class_names = get_class_names(test_dataset)

    print(f"\nImages de test : {len(test_dataset)}")
    print(f"Nombre de classes : {len(class_names)}")

    # Chargement du modèle
    model = load_best_model()

    # Évaluation
    results = evaluate_model(
        model,
        test_loader
    )

    print("\n")
    print("=" * 60)
    print("RÉSULTATS SUR LE JEU DE TEST")
    print("=" * 60)

    print(f"Test Loss       : {results['test_loss']:.4f}")
    print(f"Accuracy        : {results['test_accuracy'] * 100:.2f}%")
    print(f"Precision Macro : {results['test_precision'] * 100:.2f}%")
    print(f"Recall Macro    : {results['test_recall'] * 100:.2f}%")
    print(f"F1 Macro        : {results['test_f1_macro'] * 100:.2f}%")

    # Sauvegarde des métriques globales
    metrics_df = pd.DataFrame([{
        "Model": "MobileNetV3-Small",
        "Test Loss": results["test_loss"],
        "Accuracy": results["test_accuracy"],
        "Precision Macro": results["test_precision"],
        "Recall Macro": results["test_recall"],
        "F1 Macro": results["test_f1_macro"]
    }])

    metrics_path = RESULTS_DIR / "test_metrics.csv"

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Rapport détaillé
    save_classification_report(
        results["labels"],
        results["predictions"],
        class_names
    )

    # Matrice de confusion
    save_confusion_matrix(
        results["labels"],
        results["predictions"],
        class_names
    )

    print("\n")
    print("=" * 60)
    print("ÉVALUATION TERMINÉE")
    print("=" * 60)

    print(f"Résultats disponibles dans : {RESULTS_DIR}")


if __name__ == "__main__":
    main()
