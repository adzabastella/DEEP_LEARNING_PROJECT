from pathlib import Path
import re
import html

import streamlit as st
import torch
import torch.nn.functional as F
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image

from config.config import (
    DEVICE,
    ARTIFACTS_DIR,
    RAW_DATA_DIR,
    NUM_CLASSES,
    STOCK_TICKER,
    STOCK_WINDOW,
    STOCK_HORIZON,
    STOCK_MODEL_FILENAME
)

from image_classification.model import FruitMobileNetV3Small
from image_classification.preprocessing import get_transforms

from stock_prediction.preprocessing import (
    download_prices,
    load_prices_from_csv
)
from stock_prediction.evaluate import load_best_model
from stock_prediction.predict import forecast_with_dates


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_MODEL_PATH = ARTIFACTS_DIR / "best_fruit_mobilenet_v3_small.pth"

IMAGE_CALIBRATION_PATH = (
    ARTIFACTS_DIR
    / "mobilenet_calibration"
    / "temperature_scaling.pth"
)
STOCK_MODEL_PATH = ARTIFACTS_DIR / STOCK_MODEL_FILENAME

st.set_page_config(
    page_title="Deep Learning Studio",
    page_icon="🧠",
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
# 3. FONCTIONS D'AFFICHAGE
# ============================================================

def render_html(content):
    st.markdown(content, unsafe_allow_html=True)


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
# 4. RÉCUPÉRATION DES CLASSES DU DATASET
# ============================================================

def load_class_names():
    """
    Récupère les noms de classes depuis les annotations .txt.

    Structure attendue :
    train/images
    train/labels
    valid/images
    valid/labels
    test/images
    test/labels

    Chaque annotation contient notamment :
    - un identifiant numérique de classe ;
    - une ligne # class_name: nom_de_classe.
    """

    class_mapping = {}

    partitions = ["train", "valid", "test"]

    for partition in partitions:

        label_dir = RAW_DATA_DIR / partition / "labels"

        if not label_dir.exists():
            raise FileNotFoundError(
                f"Dossier d'annotations introuvable : {label_dir}"
            )

        label_files = list(label_dir.glob("*.txt"))

        if not label_files:
            raise ValueError(
                f"Aucune annotation trouvée dans {label_dir}"
            )

        for label_file in label_files:

            content = label_file.read_text(encoding="utf-8")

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
                raise ValueError(
                    f"Annotation invalide : {label_file}"
                )

            class_id = int(id_match.group(1))
            class_name = name_match.group(1).strip()

            if class_id in class_mapping:
                if class_mapping[class_id] != class_name:
                    raise ValueError(
                        f"Identifiant {class_id} associé à plusieurs "
                        f"classes : {class_mapping[class_id]} et {class_name}"
                    )
            else:
                class_mapping[class_id] = class_name

    expected_ids = set(range(NUM_CLASSES))
    observed_ids = set(class_mapping.keys())

    if observed_ids != expected_ids:

        missing = sorted(expected_ids - observed_ids)
        unexpected = sorted(observed_ids - expected_ids)

        raise ValueError(
            "Les identifiants des classes ne correspondent pas "
            f"aux {NUM_CLASSES} classes attendues. "
            f"Identifiants manquants : {missing}. "
            f"Identifiants inattendus : {unexpected}."
        )

    return [
        class_mapping[class_id]
        for class_id in range(NUM_CLASSES)
    ]


# ============================================================
# 5. CHARGEMENT DU MODÈLE CNN
# ============================================================


@st.cache_resource
def load_image_model():

    if not IMAGE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle MobileNetV3-Small introuvable : {IMAGE_MODEL_PATH}"
        )

    if not IMAGE_CALIBRATION_PATH.exists():
        raise FileNotFoundError(
            f"Fichier de calibration introuvable : {IMAGE_CALIBRATION_PATH}"
        )

    class_names = load_class_names()

    # Chargement du modèle MobileNetV3-Small
    model = FruitMobileNetV3Small(
        num_classes=NUM_CLASSES,
        pretrained=False
    )

    checkpoint = torch.load(
        IMAGE_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    # Chargement de la température optimisée
    calibration = torch.load(
        IMAGE_CALIBRATION_PATH,
        map_location="cpu",
        weights_only=True
    )

    temperature = float(calibration["temperature"])

    # Vérification de la cohérence du fichier de calibration
    if calibration["num_classes"] != NUM_CLASSES:
        raise ValueError(
            "Le nombre de classes du fichier de calibration "
            "ne correspond pas à celui du modèle."
        )

    if temperature <= 0:
        raise ValueError("La température doit être strictement positive.")

    return model, class_names, temperature


# ============================================================
# 6. PRÉDICTION D'IMAGE
# ============================================================


def predict_image(image, model, class_names, temperature):

    transform = get_transforms("test")

    image = image.convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        # Application du Temperature Scaling
        probabilities = F.softmax(
            outputs / temperature,
            dim=1
        )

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
# 7. CHARGEMENT DU MODÈLE BOURSIER
# ============================================================

@st.cache_resource
def load_stock_model():
    """
    Charge le modèle Bi-LSTM déjà entraîné.
    """

    if not STOCK_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle boursier introuvable : {STOCK_MODEL_PATH}. "
            "Lance d'abord l'entraînement du modèle."
        )

    return load_best_model()


# ============================================================
# 8. CHARGEMENT DES DONNÉES BOURSIÈRES
# ============================================================

@st.cache_data(ttl=3600)
def get_stock_data():

    """
    Télécharge les données boursières avec yfinance.
    Si le téléchargement échoue, download_prices()
    tente automatiquement de lire le CSV local.
    """

    prices = download_prices()

    if prices.empty:
        raise ValueError(
            "Le jeu de données boursières est vide."
        )

    if "Close" not in prices.columns:
        raise ValueError(
            "La colonne Close est absente des données."
        )

    return prices.sort_index()


def load_uploaded_stock_data(uploaded_file):

    """
    Charge un fichier CSV importé par l'utilisateur.
    Le fichier doit contenir une date et une colonne Close.
    """

    if uploaded_file is None:
        return None

    prices = load_prices_from_csv(uploaded_file)

    if prices.empty:
        raise ValueError("Le fichier CSV ne contient aucune donnée valide.")

    return prices.sort_index()


# ============================================================
# 9. BARRE LATÉRALE
# ============================================================

def navigate_to(page_name):
    """Callback exécuté AVANT le rerun, donc avant l'instanciation du radio."""
    st.session_state["navigation"] = page_name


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

    pages = [
        "Accueil",
        "Classification d'images",
        "Prévision boursière"
    ]

    if "navigation" not in st.session_state:
        st.session_state["navigation"] = "Accueil"

    page = st.radio(
        "Choisir une page",
        pages,
        key="navigation",
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.caption("Projet académique – Deep Learning")
    st.caption("Python • PyTorch • Streamlit")


# ============================================================
# 10. PAGE ACCUEIL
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

    render_html(
        '<div class="section-title">Nos modules</div>'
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

        st.button(
            "Accéder à la classification",
            key="home_classification",
            use_container_width=True,
            on_click=navigate_to,
            args=("Classification d'images",)
        )

    with col2:

        render_html("""
        <div class="module-card">
            <div class="card-icon">📈</div>
            <h3>Prévision boursière</h3>
            <p>
                Analysez les séries temporelles financières et
                estimez les cours futurs grâce à un modèle Bi-LSTM.
            </p>
            <span class="status status-success">
                Module disponible
            </span>
        </div>
        """)

        st.button(
            "Accéder à la prévision boursière",
            key="home_stock",
            use_container_width=True,
            on_click=navigate_to,
            args=("Prévision boursière",)
        )

    st.markdown("---")

    render_html(
        '<div class="section-title">Technologies utilisées</div>'
    )

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        display_metric("Framework", "PyTorch", "Deep Learning")

    with tech2:
        display_metric("Interface", "Streamlit", "Application web")

    with tech3:
        display_metric("Architecture", "CNN / Bi-LSTM", "Deux modèles")

    with tech4:
        display_metric("Applications", "2", "Vision et séries temporelles")


# ============================================================
# 11. PAGE CLASSIFICATION D'IMAGES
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

        model, class_names, temperature = load_image_model()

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

        render_html(
            '<div class="section-title">Importer une image</div>'
        )

        uploaded_file = st.file_uploader(
            "Sélectionnez une image de fruit ou de légume",
            type=["jpg", "jpeg", "png", "webp"],
            key="fruit_uploader"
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
                    use_container_width=True,
                    key="analyze_image"
                ):

                    with st.spinner("Analyse de l'image en cours..."):

                        predictions = predict_image(
                        image,
                        model,
                        class_names,
                        temperature
                        )

                    st.session_state["predictions"] = predictions

                    st.session_state["last_image_name"] = uploaded_file.name

            if (
                "predictions" in st.session_state
                and st.session_state.get("last_image_name") == uploaded_file.name
            ):

                predictions = st.session_state["predictions"]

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

                render_html(
                    '<div class="section-title">Top 5 des prédictions</div>'
                )

                results_df = pd.DataFrame({
                    "Classe": [p["Classe"] for p in predictions],
                    "Probabilité (%)": [
                        round(p["Probabilité"] * 100, 2)
                        for p in predictions
                    ]
                })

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
            "Vérifie le checkpoint, les annotations des classes "
            "et la structure du dataset."
        )


# ============================================================
# 12. PAGE PRÉVISION BOURSIÈRE
# ============================================================

elif page == "Prévision boursière":

    display_hero(
        title="Prévision des cours boursiers",
        description=(
            "Analysez l'évolution historique du cours de Google "
            "et estimez les 20 prochains jours ouvrés grâce à "
            "une architecture Bi-LSTM."
        ),
        category="SÉRIES TEMPORELLES",
        illustration="📈💹"
    )

    st.markdown(
        "### Paramètres du modèle"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        display_metric(
            "Actif étudié",
            STOCK_TICKER,
            "Google"
        )

    with col2:
        display_metric(
            "Fenêtre historique",
            f"{STOCK_WINDOW} jours",
            "Entrée du Bi-LSTM"
        )

    with col3:
        display_metric(
            "Horizon",
            f"{STOCK_HORIZON} jours",
            "Prévision directe"
        )

    st.markdown("---")

    st.markdown("### Source des données")

    data_source = st.radio(
        "Choisir la source des données",
        [
            "Téléchargement automatique",
            "Importer un fichier CSV"
        ],
        horizontal=True
    )

    prices = None

    try:

        if data_source == "Téléchargement automatique":

            with st.spinner("Chargement des données boursières..."):

                prices = get_stock_data()

        else:

            uploaded_csv = st.file_uploader(
                "Importer un fichier CSV contenant Date et Close",
                type=["csv"],
                key="stock_csv"
            )

            if uploaded_csv is not None:

                prices = load_uploaded_stock_data(uploaded_csv)

        if prices is not None:

            if len(prices) <= STOCK_WINDOW:
                st.error(
                    f"Il faut plus de {STOCK_WINDOW} observations "
                    "pour construire une prévision."
                )
                st.stop()

            st.success(
                f"Données chargées : {len(prices)} observations."
            )

            metric1, metric2, metric3 = st.columns(3)

            with metric1:
                display_metric(
                    "Première date",
                    prices.index.min().strftime("%d/%m/%Y"),
                    "Début de l'historique"
                )

            with metric2:
                display_metric(
                    "Dernière date",
                    prices.index.max().strftime("%d/%m/%Y"),
                    "Dernière observation"
                )

            with metric3:
                display_metric(
                    "Dernier cours",
                    f"{prices['Close'].iloc[-1]:.2f} USD",
                    "Prix de clôture"
                )

            st.markdown("---")

            st.markdown("### Historique du cours")

            history_fig = px.line(
                prices.reset_index(),
                x="Date",
                y="Close",
                title=f"Évolution historique du cours de {STOCK_TICKER}"
            )

            history_fig.update_traces(
                line=dict(width=2)
            )

            history_fig.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font_color="#653B65",
                xaxis_title="Date",
                yaxis_title="Cours de clôture (USD)"
            )

            st.plotly_chart(
                history_fig,
                use_container_width=True
            )

            st.markdown("---")

            st.markdown("### Générer une prévision")

            if st.button(
                "Lancer la prévision Bi-LSTM",
                use_container_width=True,
                key="run_stock_forecast"
            ):

                try:

                    with st.spinner(
                        "Chargement du modèle et calcul des prévisions..."
                    ):

                        stock_model = load_stock_model()

                        forecast_dates, forecast_values = forecast_with_dates(
                            stock_model,
                            prices
                        )

                    forecast_df = pd.DataFrame({
                        "Date": forecast_dates,
                        "Cours prédit (USD)": forecast_values
                    })

                    st.session_state["stock_forecast"] = forecast_df
                    st.session_state["stock_forecast_source_date"] = (
                        prices.index[-1]
                    )

                    st.success("Prévision réalisée avec succès.")

                except Exception as error:

                    st.error(
                        f"Impossible de réaliser la prévision : {error}"
                    )

            if "stock_forecast" in st.session_state:

                forecast_df = st.session_state["stock_forecast"]

                source_date = st.session_state.get(
                    "stock_forecast_source_date"
                )

                if source_date == prices.index[-1]:

                    st.markdown("### Résultats de la prévision")

                    first_forecast = float(
                        forecast_df["Cours prédit (USD)"].iloc[0]
                    )

                    last_forecast = float(
                        forecast_df["Cours prédit (USD)"].iloc[-1]
                    )

                    current_price = float(prices["Close"].iloc[-1])

                    variation = (
                        (last_forecast / current_price) - 1
                    ) * 100

                    result1, result2, result3 = st.columns(3)

                    with result1:
                        display_metric(
                            "Cours actuel",
                            f"{current_price:.2f} USD",
                            "Dernière clôture connue"
                        )

                    with result2:
                        display_metric(
                            "Première prévision",
                            f"{first_forecast:.2f} USD",
                            "Premier jour prédit"
                        )

                    with result3:
                        display_metric(
                            "Variation à l'horizon",
                            f"{variation:+.2f} %",
                            "Par rapport au dernier cours connu"
                        )

                    st.markdown("---")

                    st.markdown("### Historique et prévisions")

                    historical_display = prices.tail(180).reset_index()

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=historical_display["Date"],
                            y=historical_display["Close"],
                            mode="lines",
                            name="Cours historique",
                            line=dict(color="#9C6BC4", width=2)
                        )
                    )

                    # Point de raccordement entre historique et prévision
                    fig.add_trace(
                        go.Scatter(
                            x=[prices.index[-1], *forecast_df["Date"]],
                            y=[
                                current_price,
                                *forecast_df["Cours prédit (USD)"]
                            ],
                            mode="lines+markers",
                            name="Prévision Bi-LSTM",
                            line=dict(color="#C75A96", width=3, dash="dash")
                        )
                    )

                    fig.update_layout(
                        title="Prévision des 20 prochains jours ouvrés",
                        xaxis_title="Date",
                        yaxis_title="Cours (USD)",
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        font_color="#653B65",
                        legend_title="Séries"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.markdown("### Tableau des prévisions")

                    forecast_display = forecast_df.copy()

                    forecast_display["Date"] = (
                        forecast_display["Date"].dt.strftime("%d/%m/%Y")
                    )

                    forecast_display["Cours prédit (USD)"] = (
                        forecast_display["Cours prédit (USD)"].round(2)
                    )

                    st.dataframe(
                        forecast_display,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = forecast_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Télécharger les prévisions (CSV)",
                        data=csv_data,
                        file_name="previsions_boursieres.csv",
                        mime="text/csv"
                    )

                    st.info(
                        "Les valeurs affichées sont des estimations "
                        "produites par le modèle Bi-LSTM. Elles ne "
                        "constituent pas des recommandations d'investissement."
                    )

    except Exception as error:

        st.error(
            f"Impossible de charger les données boursières : {error}"
        )

        st.info(
            "Vérifie ta connexion Internet, la présence du fichier CSV "
            "local et le format des données (Date, Close)."
        )


# ============================================================
# 13. PIED DE PAGE
# ============================================================

render_html("""
<div class="footer">
    Deep Learning Studio · Projet académique
    <br>
    Classification d'images et prévision de séries temporelles
</div>
""")