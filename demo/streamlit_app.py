"""Interface Streamlit pour la démonstration du classifieur de titres."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "classifier_pipeline.joblib"
SOURCE_PATH = ROOT / "data" / "processed" / "dataset_source.json"
DEFAULT_TITLE = "Le club remporte le championnat après une finale disputée"

st.set_page_config(
    page_title="Classification de titres | Sujet 5",
    page_icon="📰",
    layout="centered",
)


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


def main() -> None:
    st.title("Classification de thèmes de presse")
    st.write(
        "Saisissez un titre en français pour obtenir une prédiction parmi "
        "les quatre thèmes du projet."
    )
    st.caption(
        "Prototype pédagogique : la prédiction et le score sont indicatifs; "
        "une vérification humaine est nécessaire."
    )

    if SOURCE_PATH.is_file():
        source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
        if source.get("synthetic"):
            st.warning(
                "Le modèle local a été entraîné sur des titres synthétiques. "
                "Les prédictions ne mesurent pas la performance sur MLSUM réel."
            )
        elif source.get("dataset"):
            st.info(f"Source déclarée du modèle : {source['dataset']}")

    if not MODEL_PATH.is_file():
        st.error("Le modèle entraîné est introuvable.")
        st.markdown(
            "Depuis la racine du dépôt, préparez les données et entraînez le modèle :"
        )
        st.code(
            "python -m src.generate_sample_dataset\n"
            "python src/explore_mlsum.py\n"
            "python src/prepare_dataset.py\n"
            "python src/train_models.py",
            language="bash",
        )
        st.stop()

    model = load_model(str(MODEL_PATH))
    title = st.text_area(
        "Titre à classer",
        value=DEFAULT_TITLE,
        max_chars=1000,
        height=120,
        placeholder="Ex. : Le conseil municipal adopte un nouveau budget",
        help="Entrez un titre, pas un article complet.",
    )

    if st.button("Classer le titre", type="primary"):
        normalized_title = title.strip()
        if not normalized_title:
            st.warning("Saisissez un titre avant de lancer la classification.")
            return

        predicted_topic = model.predict([normalized_title])[0]
        st.subheader("Résultat")
        st.success(f"Thème prédit : **{predicted_topic}**")
        if hasattr(model, "predict_proba"):
            confidence = float(model.predict_proba([normalized_title]).max())
            st.metric("Score brut du modèle", f"{confidence:.1%}")
            st.caption(
                "Ce score n'est pas nécessairement calibré et ne doit pas être "
                "interprété comme une probabilité fiable."
            )

    with st.expander("Comment lancer cette démonstration ?"):
        st.markdown(
            "1. Installez les dépendances avec `python -m pip install -r "
            "requirements.txt`.\n"
            "2. Générez ou récupérez les données puis préparez-les et entraînez "
            "le modèle avec les commandes affichées si le modèle local est absent.\n"
            "3. Depuis la racine du dépôt, lancez `streamlit run "
            "demo/streamlit_app.py`."
        )


if __name__ == "__main__":
    main()
