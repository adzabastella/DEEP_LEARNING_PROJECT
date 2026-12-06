
from pathlib import Path
import pandas as pd

from config.config import ARTIFACTS_DIR


def main():
    validation_dir = Path(ARTIFACTS_DIR) / "mobilenet_validation"
    input_file = validation_dir / "all_validation_predictions.csv"
    output_file = validation_dir / "validation_class_performance.csv"

    if not input_file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {input_file}")

    df = pd.read_csv(input_file)

    required = {"true_class_name", "correct"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    if df["correct"].dtype != bool:
        df["correct"] = (
            df["correct"].astype(str).str.strip().str.lower()
            .map({"true": True, "false": False, "1": True, "0": False})
        )

    if df["correct"].isna().any():
        raise ValueError("Valeurs invalides dans la colonne correct.")

    results = (
        df.groupby("true_class_name")
        .agg(
            support=("correct", "size"),
            correct=("correct", "sum")
        )
        .reset_index()
    )

    results["errors"] = results["support"] - results["correct"]
    results["accuracy"] = results["correct"] / results["support"]
    results["error_rate"] = results["errors"] / results["support"]

    results = results.sort_values(
        ["accuracy", "errors"],
        ascending=[True, False]
    )

    results.to_csv(output_file, index=False, encoding="utf-8-sig")

    print("\nPERFORMANCES PAR CLASSE — VALIDATION")
    print("=" * 65)
    print(results.head(15).to_string(
        index=False,
        formatters={
            "accuracy": "{:.2%}".format,
            "error_rate": "{:.2%}".format
        }
    ))

    print("\nEffectifs par classe :")
    print(results["support"].value_counts().sort_index())

    print(f"\nRapport enregistré : {output_file}")


if __name__ == "__main__":
    main()
