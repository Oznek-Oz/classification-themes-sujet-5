"""Exploration du sous-ensemble français de MLSUM (Phase 1).

Ce script charge le jeu de données `reciTAL/mlsum` (configuration `fr`) depuis
Hugging Face, vérifie les splits et champs disponibles, calcule les fréquences
réelles des étiquettes `topic` sur le split d'entraînement, génère des
visualisations et sauvegarde les tableaux de synthèse dans `data/metadata/`.
Un manifeste local permet aussi d'identifier sans ambiguïté les jeux synthétiques
utilisés uniquement pour tester le pipeline.
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import DatasetDict, load_dataset

SEED = 42
DATASET_ID = "reciTAL/mlsum"
DATASET_CONFIG = "fr"
REQUIRED_FIELDS = ("title", "topic")
OPTIONAL_FIELDS = ("summary", "text", "date", "url")


def set_seed(seed: int = SEED) -> None:
    """Fixe les graines aléatoires pour assurer la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)


def get_project_root() -> Path:
    """Retourne le répertoire racine du projet."""
    return Path(__file__).resolve().parent.parent


def load_mlsum_fr() -> DatasetDict:
    """Charge MLSUM français depuis les fichiers locaux ou Hugging Face.

    Les shards légers produits par ``fetch_mlsum_light.py`` sont prioritaires :
    ils évitent de charger la colonne ``text`` pour une analyse qui n'en a pas
    besoin.
    """
    root = get_project_root() / "data" / "raw"
    light_dir = root / "mlsum_fr_light"
    light_splits = {
        split: sorted(light_dir.glob(f"{split}_*.parquet"))
        for split in ("train", "validation", "test")
    }
    if all(files for files in light_splits.values()):
        print(f"[Info] Chargement des shards légers locaux depuis {light_dir}")
        return load_dataset(
            "parquet",
            data_files={
                split: [str(path) for path in files]
                for split, files in light_splits.items()
            },
        )

    local_dir = root / "mlsum_fr"
    jsonl_splits = {
        "train": local_dir / "fr_train.jsonl",
        "validation": local_dir / "fr_val.jsonl",
        "test": local_dir / "fr_test.jsonl",
    }
    if all(path.exists() and path.stat().st_size > 0 for path in jsonl_splits.values()):
        print(f"[Info] Chargement hors ligne (JSONL) depuis {local_dir}")
        return load_dataset(
            "json",
            data_files={k: str(p) for k, p in jsonl_splits.items()},
        )

    local_splits = {
        "train": sorted((local_dir / "train").glob("*.parquet")),
        "validation": sorted((local_dir / "validation").glob("*.parquet")),
        "test": sorted((local_dir / "test").glob("*.parquet")),
    }
    if all(len(files) > 0 for files in local_splits.values()):
        print(f"[Info] Chargement hors ligne (Parquet) depuis {local_dir}")
        return load_dataset(
            "parquet",
            data_files={k: [str(p) for p in v] for k, v in local_splits.items()},
        )

    parquet_data_files = {
        "train": "fr/train/*.parquet",
        "validation": "fr/validation/*.parquet",
        "test": "fr/test/*.parquet",
    }
    try:
        dataset = load_dataset(
            DATASET_ID,
            revision="refs/convert/parquet",
            data_files=parquet_data_files,
        )
        return dataset
    except Exception as error:
        raise RuntimeError(
            "Impossible de charger les fichiers Parquet convertis de "
            f"`{DATASET_ID}` (`{DATASET_CONFIG}`): {error}"
        ) from error


def inspect_splits_and_fields(dataset: DatasetDict) -> dict[str, Any]:
    """Vérifie la taille des splits et la disponibilité des champs attendus."""
    summary: dict[str, Any] = {}
    for split_name, split_ds in dataset.items():
        columns = list(split_ds.column_names)
        missing_expected = [col for col in REQUIRED_FIELDS if col not in columns]
        if missing_expected:
            raise ValueError(
                f"Champs requis absents du split {split_name}: {missing_expected}"
            )

        fields_to_check = [
            col for col in (*REQUIRED_FIELDS, *OPTIONAL_FIELDS)
            if col in columns and col in REQUIRED_FIELDS
        ]
        df_fields = split_ds.select_columns(fields_to_check).to_pandas()

        null_or_empty_counts: dict[str, int] = {}
        for col in df_fields.columns:
            series = df_fields[col]
            is_missing = series.isna() | (series.astype(str).str.strip() == "")
            null_or_empty_counts[col] = int(is_missing.sum())

        summary[split_name] = {
            "num_rows": int(len(split_ds)),
            "columns": columns,
            "missing_expected_fields": missing_expected,
            "null_or_empty_counts": null_or_empty_counts,
        }
    return summary


def compute_topic_distribution(df_train: pd.DataFrame) -> pd.DataFrame:
    """Calcule les effectifs et proportions de chaque thème sur un split."""
    topics = df_train["topic"].fillna("<MANQUANT>").astype(str).str.strip()
    topics = topics.replace("", "<VIDE>")

    counts = topics.value_counts(dropna=False)
    total = int(counts.sum())

    dist_df = pd.DataFrame(
        {
            "topic": counts.index,
            "count": counts.values,
            "proportion_pct": (counts.values / total) * 100.0,
        }
    )
    dist_df["cumulative_pct"] = dist_df["proportion_pct"].cumsum()
    dist_df["rank"] = np.arange(1, len(dist_df) + 1)
    return dist_df[["rank", "topic", "count", "proportion_pct", "cumulative_pct"]]


def compute_text_length_stats(df_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calcule les statistiques de longueur des seuls titres nécessaires."""
    lengths = (
        df_train["title"].fillna("").astype(str).str.split().str.len()
    )
    return {
        "title": {
            "min_words": float(lengths.min()),
            "median_words": float(lengths.median()),
            "mean_words": float(lengths.mean()),
            "p95_words": float(lengths.quantile(0.95)),
            "max_words": float(lengths.max()),
        }
    }


def plot_topic_distribution(
    dist_df: pd.DataFrame,
    output_path: Path,
    top_k_display: int = 20,
    source_label: str = "MLSUM (fr)",
) -> None:
    """Sauvegarde un diagramme en barres horizontales des thèmes les plus fréquents."""
    subset = dist_df.head(top_k_display).iloc[::-1]
    colors = [
        "#1f77b4" if rank <= 4 else "#aec7e8"
        for rank in subset["rank"]
    ]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(subset))))
    bars = ax.barh(subset["topic"], subset["count"], color=colors, edgecolor="#333333", linewidth=0.4)

    for bar, pct in zip(bars, subset["proportion_pct"]):
        width = bar.get_width()
        ax.text(
            width + max(subset["count"]) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,} ({pct:.2f}%)".replace(",", " "),
            va="center",
            fontsize=8.5,
        )

    ax.set_title(
        f"{source_label} — Distribution des {len(subset)} thèmes les plus fréquents (split train)\n"
        "(En bleu foncé : top 4 candidats)",
        fontsize=11,
        pad=12,
    )
    ax.set_xlabel("Nombre d'articles")
    ax.set_ylabel("Thème (`topic`)")
    ax.set_xlim(0, max(subset["count"]) * 1.22)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_title_lengths_top4(
    df_train: pd.DataFrame,
    top4_topics: list[str],
    output_path: Path,
    source_label: str = "Corpus MLSUM (fr)",
) -> None:
    """Trace la distribution de longueur des titres (en mots) pour les 4 thèmes retenus."""
    subset = df_train[df_train["topic"].isin(top4_topics)].copy()
    subset["title_words"] = subset["title"].fillna("").astype(str).str.split().str.len()

    fig, ax = plt.subplots(figsize=(9, 5))
    data_by_topic = [
        subset.loc[subset["topic"] == topic, "title_words"].values
        for topic in top4_topics
    ]
    ax.boxplot(data_by_topic, tick_labels=top4_topics, showfliers=False)
    ax.set_title(
        f"{source_label} — Longueur des titres (en mots) — Top 4 thèmes",
        fontsize=11,
    )
    ax.set_xlabel("Thème")
    ax.set_ylabel("Nombre de mots dans `title`")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def extract_examples_top4(
    df_train: pd.DataFrame,
    top4_topics: list[str],
    n_examples: int = 3,
) -> dict[str, list[str]]:
    """Extrait quelques titres représentatifs (reproductibles) pour chaque thème du top 4."""
    examples: dict[str, list[str]] = {}
    for topic in top4_topics:
        sub = df_train[df_train["topic"] == topic].dropna(subset=["title"])
        sample = sub.sample(n=min(n_examples, len(sub)), random_state=SEED)
        examples[topic] = [str(t).strip() for t in sample["title"].tolist()]
    return examples


def run_exploration() -> dict[str, Any]:
    """Exécute l'ensemble de l'analyse exploratoire Phase 1."""
    set_seed(SEED)
    root = get_project_root()
    metadata_dir = root / "data" / "metadata"
    figures_dir = metadata_dir / "figures"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = root / "data" / "raw" / "mlsum_fr_light" / "dataset_manifest.json"
    source_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else None
    )
    if source_manifest and source_manifest.get("synthetic"):
        source_label = "DONNÉES SYNTHÉTIQUES (test technique)"
        print(
            "=== Phase 1 : Chargement de l'échantillon synthétique "
            "(test technique uniquement) ==="
        )
    else:
        source_label = "MLSUM (fr)"
        print("=== Phase 1 : Chargement de reciTAL/mlsum (fr) ===")
    dataset = load_mlsum_fr()

    print("=== Vérification des splits et champs ===")
    splits_summary = inspect_splits_and_fields(dataset)
    for split_name, info in splits_summary.items():
        print(f"- Split '{split_name}': {info['num_rows']} lignes | colonnes={info['columns']}")
        print(f"  Valeurs nulles/vides: {info['null_or_empty_counts']}")

    df_train = dataset["train"].select_columns(["title", "topic"]).to_pandas()

    print("\n=== Distribution des thèmes (`topic`) sur le split train ===")
    dist_df = compute_topic_distribution(df_train)
    dist_csv_path = metadata_dir / "topic_distribution_train.csv"
    dist_df.to_csv(dist_csv_path, index=False, encoding="utf-8")

    # Vérifier aussi sur validation et test (uniquement pour audit descriptif)
    split_top_topics: dict[str, list[dict[str, Any]]] = {}
    for split_name in dataset.keys():
        df_s = dataset[split_name].select_columns(["topic"]).to_pandas()
        s_dist = compute_topic_distribution(df_s)
        s_dist.to_csv(metadata_dir / f"topic_distribution_{split_name}.csv", index=False, encoding="utf-8")
        split_top_topics[split_name] = s_dist.head(10).to_dict(orient="records")

    print(dist_df.head(15).to_string(index=False))

    # Sélection des 4 thèmes valides les plus fréquents (en excluant marqueurs manquants/vides)
    valid_topics_df = dist_df[~dist_df["topic"].isin(["<MANQUANT>", "<VIDE>"])]
    top4_df = valid_topics_df.head(4)
    top4_topics = top4_df["topic"].tolist()

    length_stats = compute_text_length_stats(df_train)
    examples_top4 = extract_examples_top4(df_train, top4_topics, n_examples=3)

    plot_topic_distribution(
        dist_df,
        figures_dir / "phase1_topic_distribution.png",
        top_k_display=min(20, len(dist_df)),
        source_label=source_label,
    )
    plot_title_lengths_top4(
        df_train,
        top4_topics,
        figures_dir / "phase1_title_length_top4.png",
        source_label=source_label,
    )

    summary_payload: dict[str, Any] = {
        "acquisition_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": (
            source_manifest["dataset_name"]
            if source_manifest and source_manifest.get("synthetic")
            else DATASET_ID
        ),
        "dataset_config": (
            None if source_manifest and source_manifest.get("synthetic")
            else DATASET_CONFIG
        ),
        "dataset_url": (
            None if source_manifest and source_manifest.get("synthetic")
            else "https://huggingface.co/datasets/reciTAL/mlsum"
        ),
        "synthetic": bool(source_manifest and source_manifest.get("synthetic")),
        "license_note": (
            source_manifest["warning"]
            if source_manifest and source_manifest.get("synthetic")
            else "Usage de recherche non commerciale uniquement ; les droits des "
            "articles restent ceux des éditeurs d'origine."
        ),
        "seed": SEED,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "datasets": datasets.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "splits": splits_summary,
        "total_unique_topics_train": int(len(dist_df)),
        "top4_topics_train": top4_df.to_dict(orient="records"),
        "top4_cumulative_coverage_pct": float(top4_df["proportion_pct"].sum()),
        "top10_topics_by_split": split_top_topics,
        "text_length_stats_train": length_stats,
        "examples_top4_train": examples_top4,
    }

    summary_json_path = metadata_dir / "phase1_exploration_summary.json"
    safe_metadata = {
        key: value
        for key, value in summary_payload.items()
        if key != "examples_top4_train"
    }
    summary_json_path.write_text(
        json.dumps(safe_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n=== Top 4 thèmes identifiés sur train : {top4_topics} ===")
    print(f"Couverture cumulée sur train : {summary_payload['top4_cumulative_coverage_pct']:.2f}%")
    print(f"Fichiers générés dans : {metadata_dir}")
    return summary_payload


if __name__ == "__main__":
    run_exploration()
