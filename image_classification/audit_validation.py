
from pathlib import Path
import re

import pandas as pd

from config.config import ARTIFACTS_DIR, RAW_DATA_DIR


def read_annotation(label_path):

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


def audit_validation():

    output_dir = (
        Path(ARTIFACTS_DIR) / "mobilenet_validation"
    )

    predictions_path = (
        output_dir / "validation_misclassified_images.csv"
    )

    if not predictions_path.exists():
        raise FileNotFoundError(predictions_path)

    errors_df = pd.read_csv(predictions_path)

    records = []

    for _, row in errors_df.iterrows():

        image_path = Path(row["image_path"])

        label_path = (
            Path(RAW_DATA_DIR)
            / "valid"
            / "labels"
            / f"{image_path.stem}.txt"
        )

        class_id, class_name, status = (
            read_annotation(label_path)
        )

        if status != "OK":
            consistency = status

        elif (
            class_id == int(row["true_class_id"])
            and class_name == str(row["true_class_name"])
        ):
            consistency = "Cohérente"

        else:
            consistency = "Incohérente"

        records.append({
            "image_path": str(image_path),
            "label_path": str(label_path),
            "annotated_class_id": class_id,
            "annotated_class_name": class_name,
            "csv_class_id": int(row["true_class_id"]),
            "csv_class_name": row["true_class_name"],
            "predicted_class_name": row["predicted_class_name"],
            "confidence": row["confidence"],
            "annotation_status": status,
            "consistency": consistency
        })

    audit_df = pd.DataFrame(records)

    audit_path = output_dir / "validation_annotation_audit.csv"

    audit_df.to_csv(
        audit_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 55)
    print("AUDIT DES ANNOTATIONS - VALIDATION")
    print("=" * 55)

    print(f"Images examinées : {len(audit_df)}")

    print("\nRésultats :")
    print(audit_df["consistency"].value_counts().to_string())

    print(f"\nRapport enregistré : {audit_path}")


if __name__ == "__main__":
    audit_validation()
