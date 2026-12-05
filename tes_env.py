
import sys
import torch
import torchvision
import streamlit
import pandas
import sklearn

print("=" * 50)
print("VERIFICATION DE L'ENVIRONNEMENT")
print("=" * 50)

print("Python :", sys.version)
print("PyTorch :", torch.__version__)
print("Torchvision :", torchvision.__version__)
print("Streamlit :", streamlit.__version__)
print("Pandas :", pandas.__version__)
print("Scikit-learn :", sklearn.__version__)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Périphérique :", device)

# Test de création d'un tenseur
tensor = torch.rand(3, 3)

print("\nTenseur de test :")
print(tensor)

print("\nInstallation réussie !")
