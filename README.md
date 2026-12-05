# Projet Deep Learning — application web à 2 modules

Ligne 5 du tableau d'attribution : **Fruits Dataset (Kaggle)** · action **GOOGLE (GOOGL)** · modèle **Bi-directional LSTM**.

| Module | Dossier | Contenu |
|---|---|---|
| 1 — Images | `image_classification/` | `FruitCNN` (3 blocs Conv-BN-ReLU-MaxPool), 56 classes, 224×224 avec Letterbox, précision de test **66,07 %** |
| 2 — Bourse | `stock_prediction/` | Bi-LSTM (2 couches, 64 unités), fenêtre de 60 jours, prévision directe des 20 jours suivants |

## Installation
```bash
pip install -r requirements.txt
pip install yfinance        # téléchargement des cours GOOGL
```

## Module 1 : déjà entraîné
Les poids sont dans `artifacts/best_fruit_cnn.pth` ; les noms de classes dans `artifacts/class_names.json`.

## Module 2 : entraînement
```bash
python -m stock_prediction.train
```
Télécharge GOOGL (internet requis, sinon place un CSV `Date,Close` dans `stock_prediction/data/GOOGL.csv`), entraîne avec arrêt anticipé, sauvegarde `artifacts/bilstm_googl.pth` et `artifacts/stock_meta.json` (métriques de test comparées à une baseline naïve).

## Application
```bash
streamlit run app.py
```

## Tests
```bash
pytest tests
```

## Choix méthodologiques (bourse)
- Chaque fenêtre est normalisée par son dernier cours : le modèle apprend des variations relatives, donc il reste valable quand le prix change de niveau.
- Découpage **chronologique** 80 / 10 / 10 (pas de mélange, pour éviter la fuite d'information).
- Évaluation en prix réels (MAE, RMSE, MAPE) et comparaison à la baseline « dernier cours reporté ».
- Projet académique : les prévisions sont indicatives, pas un conseil financier.
