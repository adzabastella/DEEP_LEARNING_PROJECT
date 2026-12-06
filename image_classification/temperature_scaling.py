
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from config.config import (
    DEVICE,
    ARTIFACTS_DIR,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS,
)

from image_classification.model import FruitMobileNetV3Small
from image_classification.dataset import FruitDataset
from image_classification.preprocessing import get_transforms


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_PATH = ARTIFACTS_DIR / "best_fruit_mobilenet_v3_small.pth"

OUTPUT_DIR = ARTIFACTS_DIR / "mobilenet_calibration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TEST_SIZE = 0.30
NUM_BINS = 10


# =====================================================
# 2. REPRODUCTIBILITE
# =====================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# =====================================================
# 3. CHARGEMENT DU MODELE
# =====================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {MODEL_PATH}"
        )

    model = FruitMobileNetV3Small(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "La clé model_state_dict est absente du checkpoint."
        )

    if checkpoint.get("num_classes", NUM_CLASSES) != NUM_CLASSES:
        raise ValueError(
            "Le nombre de classes du checkpoint est incompatible."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Modèle chargé :", MODEL_PATH)
    print("Architecture :", checkpoint.get("architecture", "Non précisée"))
    print("Époque du checkpoint :", checkpoint.get("epoch", "Inconnue"))

    return model


# =====================================================
# 4. EXTRACTION DES LOGITS
# =====================================================

def extract_logits(model, loader):

    all_logits = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    return (
        torch.cat(all_logits, dim=0),
        torch.cat(all_labels, dim=0)
    )


# =====================================================
# 5. CALCUL DES METRIQUES
# =====================================================

def compute_metrics(logits, labels, temperature=1.0):

    scaled_logits = logits / temperature

    probabilities = torch.softmax(
        scaled_logits, dim=1
    )

    predictions = probabilities.argmax(dim=1)

    accuracy = (
        predictions == labels
    ).float().mean().item()

    nll = F.cross_entropy(
        scaled_logits, labels
    ).item()

    confidence = probabilities.max(dim=1).values
    correctness = (predictions == labels).float()

    ece = 0.0
    bins = np.linspace(0, 1, NUM_BINS + 1)

    confidence_np = confidence.numpy()
    correctness_np = correctness.numpy()

    bin_results = []

    for i in range(NUM_BINS):

        lower = bins[i]
        upper = bins[i + 1]

        if i == NUM_BINS - 1:
            mask = (
                (confidence_np >= lower)
                & (confidence_np <= upper)
            )
        else:
            mask = (
                (confidence_np >= lower)
                & (confidence_np < upper)
            )

        count = int(mask.sum())

        if count == 0:
            continue

        mean_confidence = float(
            confidence_np[mask].mean()
        )

        mean_accuracy = float(
            correctness_np[mask].mean()
        )

        gap = abs(mean_confidence - mean_accuracy)

        ece += (count / len(labels)) * gap

        bin_results.append({
            "intervalle": f"{lower:.1f}-{upper:.1f}",
            "nombre_images": count,
            "confiance_moyenne": mean_confidence,
            "accuracy": mean_accuracy,
            "ecart": mean_confidence - mean_accuracy,
        })

    # Brier Score multiclasses
    one_hot = F.one_hot(
        labels,
        num_classes=logits.shape[1]
    ).float()

    brier = (
        (probabilities - one_hot) ** 2
    ).sum(dim=1).mean().item()

    return {
        "accuracy": accuracy,
        "nll": nll,
        "ece": ece,
        "brier_multiclass": brier,
        "bins": bin_results,
        "confidence": confidence_np,
        "correctness": correctness_np,
    }


# =====================================================
# 6. OPTIMISATION DE LA TEMPERATURE
# =====================================================

def optimize_temperature(calibration_logits, calibration_labels):

    log_temperature = torch.nn.Parameter(
        torch.zeros(1, device=calibration_logits.device)
    )

    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.01,
        max_iter=100,
        line_search_fn="strong_wolfe"
    )

    def closure():

        optimizer.zero_grad()

        temperature = torch.exp(log_temperature)

        loss = F.cross_entropy(
            calibration_logits / temperature,
            calibration_labels
        )

        loss.backward()

        return loss

    optimizer.step(closure)

    temperature = torch.exp(
        log_temperature.detach()
    ).item()

    return temperature


# =====================================================
# 7. COURBES DE FIABILITE
# =====================================================

def save_reliability_diagram(before, after):

    plt.figure(figsize=(9, 8))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Calibration parfaite"
    )

    for result, label in [
        (before, "Avant calibration"),
        (after, "Après Temperature Scaling"),
    ]:

        bins = result["bins"]

        if not bins:
            continue

        plt.plot(
            [b["confiance_moyenne"] for b in bins],
            [b["accuracy"] for b in bins],
            marker="o",
            linewidth=2,
            label=label
        )

    plt.xlabel("Confiance moyenne")
    plt.ylabel("Proportion de prédictions correctes")
    plt.title("Fiabilité avant et après calibration")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output = OUTPUT_DIR / "reliability_diagram_before_after.png"

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graphique enregistré :", output)


# =====================================================
# 8. PROGRAMME PRINCIPAL
# =====================================================

def main():

    print("\n")
    print("=" * 65)
    print("TEMPERATURE SCALING - MOBILENETV3-SMALL")
    print("=" * 65)

    print("Device :", DEVICE)

    # Dataset de validation uniquement
    dataset = FruitDataset(
        partition="valid",
        transform=get_transforms("valid")
    )

    indices = np.arange(len(dataset))

    labels = np.array([
        sample["class_id"]
        for sample in dataset.samples
    ])

    # Séparation stratifiée
    calibration_indices, evaluation_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    print("\nNombre total d'images :", len(dataset))
    print("Images pour calibration :", len(calibration_indices))
    print("Images pour évaluation :", len(evaluation_indices))

    calibration_loader = DataLoader(
        Subset(dataset, calibration_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    evaluation_loader = DataLoader(
        Subset(dataset, evaluation_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # Chargement du modèle
    model = load_model()

    # Extraction des logits
    calibration_logits, calibration_labels = extract_logits(
        model, calibration_loader
    )

    evaluation_logits, evaluation_labels = extract_logits(
        model, evaluation_loader
    )

    # Optimisation de T sur la calibration uniquement
    temperature = optimize_temperature(
        calibration_logits,
        calibration_labels
    )

    # Evaluation indépendante avant/après
    before = compute_metrics(
        evaluation_logits,
        evaluation_labels,
        temperature=1.0
    )

    after = compute_metrics(
        evaluation_logits,
        evaluation_labels,
        temperature=temperature
    )

    # Affichage
    print("\n")
    print("=" * 65)
    print("RESULTATS DE CALIBRATION")
    print("=" * 65)

    print(f"Température optimisée : {temperature:.6f}")

    print("\nComparaison sur les images réservées à l'évaluation :")

    print(
        f"{'Métrique':<25}"
        f"{'Avant':>15}"
        f"{'Après':>15}"
    )

    for key, label in [
        ("accuracy", "Accuracy"),
        ("nll", "Cross-Entropy"),
        ("ece", "ECE"),
        ("brier_multiclass", "Brier multiclasses"),
    ]:

        print(
            f"{label:<25}"
            f"{before[key]:>15.6f}"
            f"{after[key]:>15.6f}"
        )

    # Sauvegarde des métriques
    metrics_df = pd.DataFrame([
        {
            "etat": "avant",
            "temperature": 1.0,
            "accuracy": before["accuracy"],
            "nll": before["nll"],
            "ece": before["ece"],
            "brier_multiclass": before["brier_multiclass"],
        },
        {
            "etat": "apres",
            "temperature": temperature,
            "accuracy": after["accuracy"],
            "nll": after["nll"],
            "ece": after["ece"],
            "brier_multiclass": after["brier_multiclass"],
        }
    ])

    metrics_path = OUTPUT_DIR / "calibration_comparison.csv"

    metrics_df.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Sauvegarde de la température et des métadonnées
    temperature_path = OUTPUT_DIR / "temperature_scaling.pth"

    torch.save(
        {
            "temperature": temperature,
            "architecture": "MobileNetV3-Small",
            "num_classes": NUM_CLASSES,
            "random_seed": RANDOM_SEED,
            "calibration_size": len(calibration_indices),
            "evaluation_size": len(evaluation_indices),
        },
        temperature_path
    )

    # Sauvegarde des résultats par intervalle
    bins_df = pd.DataFrame([
        {"etat": "avant", **row}
        for row in before["bins"]
    ] + [
        {"etat": "apres", **row}
        for row in after["bins"]
    ])

    bins_path = OUTPUT_DIR / "calibration_bins_comparison.csv"

    bins_df.to_csv(
        bins_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Courbe
    save_reliability_diagram(before, after)

    print("\nFichiers enregistrés :")
    print(metrics_path)
    print(bins_path)
    print(temperature_path)

    print("\nCALIBRATION TERMINEE")


if __name__ == "__main__":
    main()
