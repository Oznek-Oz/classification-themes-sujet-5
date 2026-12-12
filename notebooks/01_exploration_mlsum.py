"""
PHASE 1 — Exploration du corpus MLSUM français
Projet : Classification automatique de thèmes dans des titres/articles de presse

Exécution :
    pip install -r requirements_phase1.txt
    python 01_exploration_mlsum.py

Le script :
- charge MLSUM en français ;
- vérifie les splits et les colonnes ;
- calcule les fréquences de topic sur TRAIN uniquement ;
- identifie les 4 thèmes les plus fréquents (sans les inventer) ;
- contrôle les titres manquants et les doublons ;
- compare les fréquences de ces 4 thèmes sur les splits disponibles ;
- sauvegarde des tableaux, un graphique et des métadonnées dans outputs/.

Aucun texte intégral n'est exporté dans les fichiers de résultats.
"""

from pathlib import Path
import json
import re
import unicodedata
from datetime import datetime, timezone

import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

DATASET_ID = "reciTAL/mlsum"
CONFIG = "fr"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

def normalize_title(value):
    """Normalisation destinée au repérage des doublons, sans modifier le corpus."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value).lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w\s]", "", value, flags=re.UNICODE)
    return value

def main():
    print("=" * 72)
    print("PHASE 1 — EXPLORATION MLSUM FR")
    print("=" * 72)
    print(f"Chargement de {DATASET_ID} / configuration {CONFIG} ...")
    print("Le premier téléchargement peut être volumineux (plusieurs Go).")

    dataset = load_dataset(DATASET_ID, CONFIG)

    expected_columns = {"title", "topic", "summary", "text", "url", "date"}
    available_splits = list(dataset.keys())
    print("\nSplits disponibles :", available_splits)

    split_sizes = {name: len(dataset[name]) for name in available_splits}
    print("Tailles des splits :", split_sizes)

    train_columns = set(dataset["train"].column_names)
    missing_columns = expected_columns - train_columns
    if missing_columns:
        raise ValueError(f"Colonnes attendues absentes du split train : {missing_columns}")

    # On ne charge en DataFrame que les colonnes utiles à l'exploration.
    useful_columns = ["title", "topic", "url", "date"]
    frames = {}
    for split_name in available_splits:
        cols = [c for c in useful_columns if c in dataset[split_name].column_names]
        frames[split_name] = dataset[split_name].select_columns(cols).to_pandas()

    train = frames["train"].copy()
    train["topic"] = train["topic"].fillna("").astype(str).str.strip()
    train["title"] = train["title"].fillna("").astype(str)

    # Distribution complète : calculée exclusivement sur TRAIN.
    topic_counts = (
        train.loc[train["topic"].ne(""), "topic"]
        .value_counts()
        .rename_axis("topic")
        .reset_index(name="count")
    )
    topic_counts["percentage"] = (
        topic_counts["count"] / topic_counts["count"].sum() * 100
    ).round(3)
    topic_counts.to_csv(OUTPUT_DIR / "topic_frequencies_train.csv", index=False, encoding="utf-8-sig")

    if len(topic_counts) < 4:
        raise ValueError("Moins de quatre thèmes non vides ont été trouvés.")

    top4 = topic_counts.head(4)["topic"].tolist()
    print("\nTOP 4 THÈMES — calculés sur TRAIN :")
    print(topic_counts.head(4).to_string(index=False))

    # Contrôles qualité des titres sur le split train.
    train["title_normalized"] = train["title"].map(normalize_title)
    missing_title_count = int(train["title_normalized"].eq("").sum())
    duplicate_title_rows = int(
        train["title_normalized"].ne("").sum()
        - train.loc[train["title_normalized"].ne(""), "title_normalized"].nunique()
    )
    duplicate_url_rows = 0
    if "url" in train.columns:
        urls = train["url"].fillna("").astype(str).str.strip()
        urls = urls[urls.ne("")]
        duplicate_url_rows = int(len(urls) - urls.nunique())

    quality = {
        "train_rows": int(len(train)),
        "missing_or_empty_titles": missing_title_count,
        "duplicate_normalized_title_rows": duplicate_title_rows,
        "duplicate_nonempty_url_rows": duplicate_url_rows,
        "empty_topic_rows": int(train["topic"].eq("").sum()),
    }

    # Distribution des quatre thèmes retenus dans chaque split.
    split_top4 = []
    for split_name, frame in frames.items():
        temp = frame.copy()
        temp["topic"] = temp["topic"].fillna("").astype(str).str.strip()
        counts = temp[temp["topic"].isin(top4)]["topic"].value_counts()
        for topic in top4:
            split_top4.append({
                "split": split_name,
                "topic": topic,
                "count": int(counts.get(topic, 0)),
            })
    split_top4_df = pd.DataFrame(split_top4)
    split_top4_df.to_csv(OUTPUT_DIR / "top4_counts_by_split.csv", index=False, encoding="utf-8-sig")

    # Graphique des 20 thèmes les plus fréquents du train.
    plot_data = topic_counts.head(20).sort_values("count", ascending=True)
    plt.figure(figsize=(11, 7))
    plt.barh(plot_data["topic"], plot_data["count"])
    plt.xlabel("Nombre d'exemples")
    plt.ylabel("Thème (topic)")
    plt.title("MLSUM français — 20 thèmes les plus fréquents (train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "distribution_topics_train.png", dpi=180)
    plt.close()

    metadata = {
        "dataset_id": DATASET_ID,
        "configuration": CONFIG,
        "acquisition_date_utc": datetime.now(timezone.utc).isoformat(),
        "split_sizes": split_sizes,
        "available_columns_train": dataset["train"].column_names,
        "top4_topics_selected_from_train": top4,
        "quality_checks_train": quality,
        "note": (
            "Les quatre thèmes sont sélectionnés à partir du split train uniquement. "
            "La validation et le test ne servent pas à choisir les classes."
        ),
        "license_note": (
            "La fiche MLSUM indique un usage réservé à la recherche non commerciale ; "
            "les droits des textes restent ceux des ayants droit d'origine. "
            "Vérifier les conditions avant toute redistribution."
        ),
    }
    with open(OUTPUT_DIR / "exploration_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Petit échantillon anonymisé des titres (sans URL) pour contrôle manuel.
    sample_rows = []
    for topic in top4:
        subset = train.loc[train["topic"].eq(topic), ["title", "topic"]].head(5)
        sample_rows.extend(subset.to_dict(orient="records"))
    pd.DataFrame(sample_rows).to_csv(
        OUTPUT_DIR / "sample_titles_manual_review.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nCONTRÔLES QUALITÉ TRAIN :")
    print(json.dumps(quality, ensure_ascii=False, indent=2))
    print("\nCOMPTAGES TOP 4 PAR SPLIT :")
    print(split_top4_df.pivot(index="topic", columns="split", values="count").fillna(0).to_string())
    print("\nFichiers produits dans :", OUTPUT_DIR.resolve())
    print("- topic_frequencies_train.csv")
    print("- top4_counts_by_split.csv")
    print("- distribution_topics_train.png")
    print("- exploration_metadata.json")
    print("- sample_titles_manual_review.csv")
    print("\nIMPORTANT : examinez les thèmes et les exemples avant de figer les classes.")

if __name__ == "__main__":
    main()
