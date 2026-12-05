
from pathlib import Path
import json
import html

import streamlit as st
import torch
import torch.nn.functional as F
import plotly.express as px

from PIL import Image

from config.config import DEVICE, ARTIFACTS_DIR
from image_classification.model import FruitCNN
from image_classification.preprocessing import get_transforms


# ============================================================
# 1. CONFIGURATION GÉNÉRALE
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_DIR
    / "image_classification"
    / "data"
    / "raw"
    / "Fruits_Dataset_Split"
)

MODEL_PATH = Path(ARTIFACTS_DIR) / "best_fruit_cnn_letterbox.pth"

st.set_page_config(
    page_title="Deep Learning Studio",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. STYLE CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #FFF9FC;
    color: #35243D;
}

[data-testid="stSidebar"] {
    background: #FFF0F6;
    border-right: 1px solid #F5DCE9;
}

[data-testid="stSidebar"] * {
    color: #49334D;
}

.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    font-weight: 700;
    color: #542C53;
    margin-bottom: 8px;
}

.subtitle {
    color: #876D82;
    font-size: 16px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(120deg, #F9DCEB, #F1E6FA);
    border-radius: 24px;
    padding: 35px;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    color: #542C53;
    font-size: 34px;
    margin: 12px 0;
}

.hero p {
    color: #735C72;
    font-size: 15px;
    max-width: 550px;
}

.hero-label {
    background: #FFFFFF;
    color: #A34D80;
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

.hero-art {
    font-size: 85px;
    min-width: 120px;
    text-align: center;
}

.section-title {
    font-family: 'Playfair Display', serif;
    font-size: 25px;
    color: #542C53;
    margin: 25px 0 15px 0;
}

.module-card {
    background: white;
    border: 1px solid #F1DFE9;
    border-radius: 20px;
    padding: 24px;
    min-height: 205px;
    box-shadow: 0 5px 20px rgba(110, 65, 100, 0.04);
}

.module-card h3 {
    color: #542C53;
    font-size: 19px;
    margin-top: 12px;
}

.module-card p {
    color: #806F7E;
    font-size: 14px;
}

.card-icon {
    font-size: 35px;
}

.metric-card {
    background: white;
    border: 1px solid #F1DFE9;
    border-radius: 17px;
    padding: 20px;
    min-height: 115px;
}

.metric-label {
    color: #90798D;
    font-size: 13px;
}

.metric-value {
    color: #653B65;
    font-size: 27px;
    font-weight: 700;
    margin: 7px 0;
}

.metric-note {
    color: #A58EA0;
    font-size: 11px;
}

.result-card {
    background: #FCECF4;
    border: 1px solid #F2D5E5;
    padding: 22px;
    border-radius: 18px;
    margin: 15px 0;
}

.result-name {
    color: #653B65;
    font-size: 25px;
    font-weight: 700;
}

.result-confidence {
    color: #A34D80;
    font-size: 15px;
}

.status {
    display: inline-block;
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 700;
}

.status-success {
    color: #24764D;
    background: #E3F7EC;
}

.status-warning {
    color: #986A22;
    background: #FFF1D5;
}

.footer {
    border-top: 1px solid #F0DCE8;
    margin-top: 50px;
    padding-top: 20px;
    color: #A18B9E;
    font-size: 12px;
    text-align: center;
}

.stButton > button {
    background: linear-gradient(90deg, #C75A96, #9C6BC4);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    color: white;
    border: none;
    background: linear-gradient(90deg, #AE4783, #8052AD);
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. FONCTIONS HTML
# ============================================================

def render_html(html_content):
    """Affiche correctement un bloc HTML dans Streamlit."""
    st.markdown(html_content, unsafe_allow_html=True)


def display_hero(title, description, category, illustration):
    render_html(f"""
    <div class="hero">
        <div>
            <span class="hero-label">{html.escape(category)}</span>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(description)}</p>
        </div>
        <div class="hero-art">{illustration}</div>
    </div>
    """)


def display_metric(label, value, note):
    render_html(f"""
    <div class="metric-card">
        <div class="metric-label">{html.escape(str(label))}</div>
        <div class="metric-value">{html.escape(str(value))}</div>
        <div class="metric-note">{html.escape(str(note))}</div>
    </div>
    """)


# ============================================================
# 4. RÉCUPÉRATION DES NOMS DE CLASSES
# ============================================================

def load_class_names():
    """
    Récupère les noms des classes à partir du dossier train.
    L'ordre alphabétique correspond à celui d'ImageFolder.
    """

    train_dir = DATASET_DIR / "train"

    if train_dir.exists():
        class_names = sorted([
            folder.name
            for folder in train_dir.iterdir()
            if folder.is_dir()
        ])

        if class_names:
            return class_names

    # Recherche d'un éventuel fichier JSON
    possible_files = [
        PROJECT_DIR / "image_classification" / "class_names.json",
        PROJECT_DIR / "artifacts" / "class_names.json",
        PROJECT_DIR / "class_names.json"
    ]

    for file_path in possible_files:
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, list):
                return data

            if isinstance(data, dict):
                try:
                    return [
                        name for _, name in sorted(
                            data.items(),
                            key=lambda item: int(item[0])
                        )
                    ]
                except (ValueError, TypeError):
                    return list(data.values())

    raise FileNotFoundError(
        "Impossible de trouver les noms des classes. "
        "Vérifie le dossier Fruits_Dataset_Split/train."
    )


# ============================================================
# 5. CHARGEMENT DU MODÈLE
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    class_names = load_class_names()

    model = FruitCNN(num_classes=len(class_names))

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Gestion des différents formats de sauvegarde
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Gestion éventuelle du préfixe DataParallel
    cleaned_state_dict = {}

    for key, value in state_dict.items():
        new_key = key.replace("module.", "", 1) if key.startswith("module.") else key
        cleaned_state_dict[new_key] = value

    model.load_state_dict(cleaned_state_dict)
    model.to(DEVICE)
    model.eval()

    return model, class_names


# ============================================================
# 6. PRÉDICTION
# ============================================================

def predict_image(image, model, class_names):

    transform = get_transforms("test")

    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=min(5, len(class_names)),
        dim=1
    )

    results = []

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        results.append({
            "Classe": class_names[index.item()],
            "Probabilité": float(probability.item())
        })

    return results


# ============================================================
# 7. BARRE LATÉRALE ET NAVIGATION
# ============================================================

with st.sidebar:

    render_html("""
    <div style="text-align:center; padding:20px 5px;">
        <div style="font-size:45px;">🧠</div>
        <h2 style="color:#653B65; margin:5px 0;">
            Deep Learning
        </h2>
        <p style="color:#987F94; font-size:12px;">
            Intelligent Prediction Studio
        </p>
    </div>
    """)

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Choisir une page",
        [
            "Accueil",
            "Classification d'images",
            "Prévision boursière"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.caption("Projet académique – Deep Learning")
    st.caption("Python • PyTorch • Streamlit")


# ============================================================
# 8. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    display_hero(
        title="Explorez le potentiel du Deep Learning",
        description=(
            "Une plateforme expérimentale dédiée à la classification "
            "d'images et à la prévision de séries temporelles."
        ),
        category="INTELLIGENCE ARTIFICIELLE",
        illustration="🧠🍓📈"
    )

    st.markdown(
        '<div class="section-title">Nos modules</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        render_html("""
        <div class="module-card">
            <div class="card-icon">🍓</div>
            <h3>Classification d'images</h3>
            <p>
                Identifiez automatiquement des fruits et légumes
                grâce à un réseau de neurones convolutif (CNN).
            </p>
            <span class="status status-success">
                Module disponible
            </span>
        </div>
        """)

        if st.button(
            "Accéder à la classification",
            key="home_classification",
            use_container_width=True
        ):
            st.session_state["navigation"] = "Classification d'images"
            st.rerun()

    with col2:
        render_html("""
        <div class="module-card">
            <div class="card-icon">📈</div>
            <h3>Prévision boursière</h3>
            <p>
                Un module destiné à l'étude des séries temporelles
                et à la prévision des cours financiers avec un modèle Bi-LSTM.
            </p>
            <span class="status status-warning">
                En préparation
            </span>
        </div>
        """)

        if st.button(
            "Découvrir le module boursier",
            key="home_stock",
            use_container_width=True
        ):
            st.session_state["navigation"] = "Prévision boursière"
            st.rerun()

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Technologies utilisées</div>',
        unsafe_allow_html=True
    )

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        display_metric("Framework", "PyTorch", "Deep Learning")

    with tech2:
        display_metric("Interface", "Streamlit", "Application web")

    with tech3:
        display_metric("Architecture", "CNN", "Classification")

    with tech4:
        display_metric("Données", "Images", "Fruits et légumes")


# ============================================================
# 9. PAGE CLASSIFICATION D'IMAGES
# ============================================================

elif page == "Classification d'images":

    display_hero(
        title="Classification des fruits et légumes",
        description=(
            "Importez une image pour identifier automatiquement "
            "la catégorie correspondante à l'aide de notre modèle CNN."
        ),
        category="VISION PAR ORDINATEUR",
        illustration="🍎🍌🍇"
    )

    try:
        model, class_names = load_model()

        col1, col2, col3 = st.columns(3)

        with col1:
            display_metric(
                "Nombre de classes",
                len(class_names),
                "Catégories disponibles"
            )

        with col2:
            display_metric(
                "Architecture",
                "CNN",
                "Réseau convolutif"
            )

        with col3:
            display_metric(
                "Appareil",
                str(DEVICE).upper(),
                "Exécution du modèle"
            )

        st.markdown(
            '<div class="section-title">Importer une image</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Sélectionnez une image de fruit ou de légume",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            image_col, result_col = st.columns([1, 1])

            with image_col:
                st.image(
                    image,
                    caption="Image importée",
                    use_container_width=True
                )

            with result_col:

                st.markdown("### Résultat de la classification")

                if st.button(
                    "Analyser l'image",
                    use_container_width=True
                ):

                    with st.spinner("Analyse de l'image en cours..."):

                        predictions = predict_image(
                            image,
                            model,
                            class_names
                        )

                    best_prediction = predictions[0]

                    render_html(f"""
                    <div class="result-card">
                        <div style="color:#876D82; font-size:13px;">
                            CLASSE PRÉDITE
                        </div>
                        <div class="result-name">
                            {html.escape(best_prediction["Classe"])}
                        </div>
                        <div class="result-confidence">
                            Confiance :
                            {best_prediction["Probabilité"] * 100:.2f} %
                        </div>
                    </div>
                    """)

                    st.session_state["predictions"] = predictions

            # Affichage des prédictions après analyse
            if "predictions" in st.session_state:

                predictions = st.session_state["predictions"]

                st.markdown(
                    '<div class="section-title">Top 5 des prédictions</div>',
                    unsafe_allow_html=True
                )

                results_df = {
                    "Classe": [p["Classe"] for p in predictions],
                    "Probabilité (%)": [
                        round(p["Probabilité"] * 100, 2)
                        for p in predictions
                    ]
                }

                st.dataframe(
                    results_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig = px.bar(
                    results_df,
                    x="Probabilité (%)",
                    y="Classe",
                    orientation="h",
                    text="Probabilité (%)",
                    title="Probabilités des classes les plus probables"
                )

                fig.update_layout(
                    yaxis={"categoryorder": "total ascending"},
                    plot_bgcolor="white",
                    paper_bgcolor="white",
                    font_color="#653B65"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    except Exception as error:
        st.error(
            f"Impossible de charger le modèle ou de réaliser "
            f"la prédiction : {error}"
        )

        st.info(
            "Vérifie la présence du checkpoint, le nombre de classes "
            "et la compatibilité du modèle avec le prétraitement."
        )


# ============================================================
# 10. PAGE PRÉVISION BOURSIÈRE
# ============================================================

elif page == "Prévision boursière":

    display_hero(
        title="Prévision des cours boursiers",
        description=(
            "Ce module est destiné à l'analyse des séries temporelles "
            "financières et à l'expérimentation d'une architecture Bi-LSTM."
        ),
        category="SÉRIES TEMPORELLES",
        illustration="📈💹"
    )

    render_html("""
    <div class="module-card">
        <div class="card-icon">📊</div>
        <h3>Module Bi-LSTM</h3>
        <p>
            Le module de prévision boursière est en cours de développement.
            Il sera connecté au modèle entraîné dès que les étapes de
            préparation des données, d'entraînement et d'évaluation seront
            finalisées.
        </p>
        <span class="status status-warning">
            En préparation
        </span>
    </div>
    """)

    st.markdown("### Étapes prévues")

    st.markdown("""
    1. Importation des données historiques boursières.
    2. Prétraitement et normalisation des séries temporelles.
    3. Construction des séquences temporelles.
    4. Entraînement du modèle Bi-LSTM.
    5. Évaluation des performances.
    6. Visualisation des prévisions.
    """)


# ============================================================
# 11. PIED DE PAGE
# ============================================================

render_html("""
<div class="footer">
    Deep Learning Studio · Projet académique
    <br>
    Classification d'images et prévision de séries temporelles
</div>
""")
