
from pathlib import Path
import pandas as pd

# Chemins
ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "artifacts" / "mobilenet_validation" / "validation_confusions.csv"
OUTPUT_DIR = ROOT / "artifacts" / "mobilenet_validation"

# Chargement
df = pd.read_csv(INPUT)

df["nombre_erreurs"] = pd.to_numeric(
    df["nombre_erreurs"], errors="raise"
)

# Regroupement des paires sans tenir compte du sens
df["class_a"] = df.apply(
    lambda r: min(r["true_class_name"], r["predicted_class_name"]),
    axis=1
)

df["class_b"] = df.apply(
    lambda r: max(r["true_class_name"], r["predicted_class_name"]),
    axis=1
)

results = []

for (a, b), group in df.groupby(["class_a", "class_b"]):

    a_to_b = group.loc[
        (group["true_class_name"] == a) &
        (group["predicted_class_name"] == b),
        "nombre_erreurs"
    ].sum()

    b_to_a = group.loc[
        (group["true_class_name"] == b) &
        (group["predicted_class_name"] == a),
        "nombre_erreurs"
    ].sum()

    results.append({
        "class_a": a,
        "class_b": b,
        "a_vers_b": int(a_to_b),
        "b_vers_a": int(b_to_a),
        "total_erreurs": int(a_to_b + b_to_a),
        "reciproque": bool(a_to_b > 0 and b_to_a > 0)
    })

result = pd.DataFrame(results)

result = result.sort_values(
    "total_erreurs", ascending=False
)

# Sauvegarde complète
output = OUTPUT_DIR / "validation_reciprocal_confusions.csv"
result.to_csv(output, index=False, encoding="utf-8-sig")

print("\nANALYSE DES CONFUSIONS RECIPROQUES")
print("=" * 65)

print("\nPaires les plus confondues :")
print(result.head(20).to_string(index=False))

print("\nConfusions réciproques uniquement :")
reciprocal = result[result["reciproque"]]

print(
    reciprocal.to_string(index=False)
)

print("\nBilan :")
print("Paires distinctes :", len(result))
print("Paires réciproques :", len(reciprocal))
print("Total des erreurs :", result["total_erreurs"].sum())

print("\nRapport enregistré :", output)
