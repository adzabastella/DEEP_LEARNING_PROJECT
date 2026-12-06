
from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from config.config import RAW_DATA_DIR, ARTIFACTS_DIR


def read_annotation(label_path):
    """Lit le class_id et le class_name d'un fichier d'annotation."""

    if not label_path.exists():
        return None, None, "Fichier introuvable"

    content = label_path.read_text(encoding="utf-8")

    id_match = re.search(
        r"^\s*(\d+)",
        content,
        re.MULTILINE
    )

    name_match = re.search(
        r"^\s*#\s*class_name\s*:\s*(.+?)\s*$",
        content,
        re.MULTILINE
    )

    if not id_match or not name_match:
        return None, None, "Format invalide"

    return (
        int(id_match.group(1)),
        name_match.group(1).strip(),
        "OK"
    )


def create_gallery(df, output_path, max_images=20):

    if df.empty:
        print("Aucune image à afficher.")
        return

    gallery = (
        df.sort_values("confidence", ascending=False)
        .head(max_images)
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
                0.5, 0.5,
                f"Image inaccessible\n{error}",
                ha="center",
                va="center"
            )

        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def audit_annotations():

    input_path = (
        Path(ARTIFACTS_DIR)
        / "mobilenet_evaluation"
        / "misclassified_images.csv"
    )

    output_dir = (
        Path(ARTIFACTS_DIR)
        / "mobilenet_evaluation"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {input_path}"
        )

    errors_df = pd.read_csv(input_path)

    audit_records = []

    for _, row in errors_df.iterrows():

        image_path = Path(row["image_path"])

        label_path = (
            Path(RAW_DATA_DIR)
            / "test"
            / "labels"
            / f"{image_path.stem}.txt"
        )

        annotated_id, annotated_name, status = (
            read_annotation(label_path)
        )

        csv_id = int(row["true_class_id"])
        csv_name = str(row["true_class_name"])

        if status != "OK":
            consistency = "Annotation invalide"

        elif (
            annotated_id == csv_id
            and annotated_name == csv_name
        ):
            consistency = "Cohérente avec le CSV"

        else:
            consistency = "Incohérence détectée"

        audit_records.append({
            "image_path": str(image_path),
            "label_path": str(label_path),
            "annotated_class_id": annotated_id,
            "annotated_class_name": annotated_name,
            "csv_class_id": csv_id,
            "csv_class_name": csv_name,
            "predicted_class_name": row["predicted_class_name"],
            "confidence": row["confidence"],
            "annotation_status": status,
            "consistency": consistency
        })

    audit_df = pd.DataFrame(audit_records)

    audit_path = output_dir / "annotation_audit.csv"

    audit_df.to_csv(
        audit_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("BILAN DE L'AUDIT DES ANNOTATIONS")
    print("=" * 55)

    print(f"Images examinées : {len(audit_df)}")

    print("\nCohérence des annotations :")
    print(audit_df["consistency"].value_counts().to_string())

    print("\nStatut des fichiers :")
    print(audit_df["annotation_status"].value_counts().to_string())

    print(f"\nRapport enregistré : {audit_path}")

    gallery_path = output_dir / "annotation_audit_gallery.png"

    create_gallery(
        errors_df,
        gallery_path,
        max_images=20
    )

    print(f"Galerie créée : {gallery_path}")


if __name__ == "__main__":
    audit_annotations()
