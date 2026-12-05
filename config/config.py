
from pathlib import Path
import torch

# =====================================================
# 1. CHEMINS DU PROJET
# =====================================================

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Classification d'images
IMAGE_ROOT = PROJECT_ROOT / "image_classification"

# Données
IMAGE_DATA_ROOT = IMAGE_ROOT / "data"
RAW_DATA_DIR = IMAGE_DATA_ROOT / "raw" / "Fruits_Dataset_Split"
PROCESSED_DATA_DIR = IMAGE_DATA_ROOT / "processed"

# Modèles et résultats
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


# =====================================================
# 2. PARAMÈTRES DU DATASET
# =====================================================

PARTITIONS = ["train", "valid", "test"]

NUM_CLASSES = 56

IMAGE_SIZE = (224, 224)

# Nombre d'images traitées simultanément
BATCH_SIZE = 16


# =====================================================
# 3. TRANSFORMATIONS ET NORMALISATION
# =====================================================

# Valeurs de normalisation ImageNet
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


# =====================================================
# 4. PARAMÈTRES D'ENTRAÎNEMENT
# =====================================================

RANDOM_SEED = 42

NUM_EPOCHS = 20

LEARNING_RATE = 0.001

# Sous Windows, 0 évite plusieurs problèmes
# liés au multiprocessing lors du chargement.
NUM_WORKERS = 0


# =====================================================
# 5. ENVIRONNEMENT DE CALCUL
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================================
# 6. FONCTION DE CRÉATION DES DOSSIERS
# =====================================================

def create_project_directories():
    """Crée les dossiers nécessaires au projet."""

    directories = [
        PROCESSED_DATA_DIR,
        ARTIFACTS_DIR,
        STOCK_DATA_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# =====================================================
# 7. PREVISION DU COURS BOURSIER (ligne 5 : GOOGLE, Bi-LSTM)
# =====================================================

STOCK_ROOT = PROJECT_ROOT / "stock_prediction"
STOCK_DATA_DIR = STOCK_ROOT / "data"

STOCK_TICKER = "GOOGL"
STOCK_START_DATE = "2015-01-01"

# Nombre de jours d'historique donnés au modèle
STOCK_WINDOW = 60

# Nombre de jours à prédire
STOCK_HORIZON = 20

# Découpage chronologique (le reste = test)
STOCK_TRAIN_RATIO = 0.80
STOCK_VALID_RATIO = 0.10

STOCK_BATCH_SIZE = 32
STOCK_NUM_EPOCHS = 50
STOCK_LEARNING_RATE = 0.001
STOCK_HIDDEN_SIZE = 64
STOCK_NUM_LAYERS = 2
STOCK_DROPOUT = 0.2
STOCK_EARLY_STOPPING_PATIENCE = 8

STOCK_MODEL_FILENAME = "bilstm_googl.pth"
