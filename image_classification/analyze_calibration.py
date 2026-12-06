
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Chemins
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT
    / "artifacts"
    / "mobilenet_validation"
    / "all_validation_predictions.csv"
)

OUTPUT_DIR = ROOT / "artifacts" / "mobilenet_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Chargement et vérification des données
# --------------------------------------------------

df = pd.read_csv(INPUT)

required_columns = [
    "true_class_name",
    "predicted_class_name",
    "confidence",
    "correct",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans le CSV : {missing_columns}"
    )

df["confidence"] = pd.to_numeric(
    df["confidence"], errors="raise"
)

# Conversion robuste de la colonne correct
if df["correct"].dtype != bool:
    df["correct"] = (
        df["correct"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "1": True,
            "yes": True,
            "false": False,
            "0": False,
            "no": False,
        })
    )

if df["correct"].isna().any():
    raise ValueError(
        "Certaines valeurs de la colonne correct sont invalides."
    )

if not df["confidence"].between(0, 1).all():
    raise ValueError(
        "Les niveaux de confiance doivent être compris entre 0 et 1."
    )

# --------------------------------------------------
# 3. Calcul des indicateurs globaux
# --------------------------------------------------

n = len(df)

accuracy = df["correct"].mean()
mean_confidence = df["confidence"].mean()

# Brier score binaire sur la justesse de la prédiction.
# Il mesure l'écart entre confiance et résultat (correct/incorrect).
brier_score = np.mean(
    (df["confidence"] - df["correct"].astype(float)) ** 2
)

# --------------------------------------------------
# 4. Analyse par intervalles de confiance
# --------------------------------------------------

bins = np.linspace(0, 1, 11)

df["confidence_bin"] = pd.cut(
    df["confidence"],
    bins=bins,
    include_lowest=True
)

calibration = (
    df.groupby("confidence_bin", observed=False)
    .agg(
        nombre_images=("correct", "size"),
        accuracy_moyenne=("correct", "mean"),
        confiance_moyenne=("confidence", "mean"),
    )
    .reset_index()
)

calibration["ecart_calibration"] = (
    calibration["confiance_moyenne"]
    - calibration["accuracy_moyenne"]
)

calibration["poids"] = (
    calibration["nombre_images"] / n
)

calibration["contribution_ece"] = (
    calibration["poids"]
    * calibration["ecart_calibration"].abs()
)

ece = calibration["contribution_ece"].sum()

# --------------------------------------------------
# 5. Enregistrement des résultats
# --------------------------------------------------

csv_output = OUTPUT_DIR / "validation_calibration.csv"

calibration.to_csv(
    csv_output,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 6. Courbe de fiabilité
# --------------------------------------------------

valid_bins = calibration[
    calibration["nombre_images"] > 0
]

plt.figure(figsize=(8, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Calibration parfaite"
)

plt.plot(
    valid_bins["confiance_moyenne"],
    valid_bins["accuracy_moyenne"],
    marker="o",
    linewidth=2,
    label="MobileNetV3-Small"
)

plt.xlabel("Confiance moyenne")
plt.ylabel("Proportion de prédictions correctes")
plt.title("Courbe de fiabilité - Validation")
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plot_output = OUTPUT_DIR / "validation_reliability_diagram.png"

plt.savefig(
    plot_output,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 7. Rapport console
# --------------------------------------------------

print("\nANALYSE DE CALIBRATION")
print("=" * 65)

print(f"Nombre d'images             : {n}")
print(f"Accuracy                    : {accuracy:.4%}")
print(f"Confiance moyenne           : {mean_confidence:.4%}")
print(f"Expected Calibration Error : {ece:.4%}")
print(f"Brier Score binaire         : {brier_score:.4f}")

print("\nRésultats par intervalle de confiance :")
print(
    calibration[
        [
            "confidence_bin",
            "nombre_images",
            "accuracy_moyenne",
            "confiance_moyenne",
            "ecart_calibration",
        ]
    ].to_string(index=False)
)

print("\nFichiers enregistrés :")
print(csv_output)
print(plot_output)
