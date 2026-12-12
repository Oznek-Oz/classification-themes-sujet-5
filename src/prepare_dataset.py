from pathlib import Path
import json
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "mlsum_fr_light"
PROCESSED = ROOT / "data" / "processed"
METADATA = ROOT / "data" / "metadata"

CLASSES = ["economie", "idees", "politique", "societe"]
COLUMNS = ["title", "summary", "topic", "date", "url"]


def load_split(name):
    files = sorted(RAW.glob(f"{name}_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier {name}_*.parquet dans {RAW}")

    frames = [pd.read_parquet(file, columns=COLUMNS) for file in files]
    return pd.concat(frames, ignore_index=True)


def normalize(series):
    return (
        series.fillna("")
        .astype(str)
        .str.casefold()
        .str.split()
        .str.join(" ")
    )


def save_parquet(df, filename):
    df.to_parquet(PROCESSED / filename, index=False)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)

    print("Chargement des données...")
    train_raw = load_split("train")
    validation_raw = load_split("validation")
    test_raw = load_split("test")

    report = {
        "classes": CLASSES,
        "source_columns": COLUMNS,
        "normalization": "minuscules et espaces normalisés ; ponctuation et accents conservés",
        "splits": {}
    }

    # Sélection des quatre classes
    train = train_raw[train_raw["topic"].isin(CLASSES)].copy()
    validation = validation_raw[
        validation_raw["topic"].isin(CLASSES)
    ].copy()
    test = test_raw[test_raw["topic"].isin(CLASSES)].copy()

    report["splits"]["train"] = {
        "lignes_brutes": len(train_raw),
        "lignes_quatre_classes": len(train)
    }
    report["splits"]["validation"] = {
        "lignes_brutes": len(validation_raw),
        "lignes_quatre_classes": len(validation)
    }
    report["splits"]["test"] = {
        "lignes_brutes": len(test_raw),
        "lignes_quatre_classes": len(test)
    }

    # Retrait des lignes sans titre ou résumé du train uniquement
    valid_content = (
        train["title"].fillna("").astype(str).str.strip().ne("")
        & train["summary"].fillna("").astype(str).str.strip().ne("")
    )
    train = train.loc[valid_content].copy()
    report["splits"]["train"]["lignes_sans_titre_ou_resume_retirees"] = (
        int((~valid_content).sum())
    )

    # Détection des contenus strictement identiques après normalisation
    normalized_title = normalize(train["title"])
    normalized_summary = normalize(train["summary"])
    train["_content_key"] = normalized_title + "\x1f" + normalized_summary

    label_counts = train.groupby("_content_key")["topic"].nunique()
    ambiguous_keys = label_counts[label_counts > 1].index

    ambiguous = train[train["_content_key"].isin(ambiguous_keys)].copy()
    unambiguous = train[~train["_content_key"].isin(ambiguous_keys)].copy()

    # Une seule occurrence par groupe de contenu et de classe
    before_deduplication = len(unambiguous)
    clean = unambiguous.drop_duplicates(
        subset=["_content_key"], keep="first"
    ).copy()

    removed_duplicates = before_deduplication - len(clean)

    # Retirer la colonne technique
    clean.drop(columns=["_content_key"], inplace=True)
    ambiguous.drop(columns=["_content_key"], inplace=True)

    # Sauvegarde des jeux de données
    save_parquet(clean, "train_clean.parquet")
    save_parquet(ambiguous, "train_ambiguous.parquet")
    save_parquet(validation, "validation_selected.parquet")
    save_parquet(test, "test_selected.parquet")

    # Rapport détaillé
    report["nettoyage_train"] = {
        "groupes_contenu_avec_labels_contradictoires": int(len(ambiguous_keys)),
        "lignes_isolees_pour_ambiguite": int(len(ambiguous)),
        "lignes_supprimees_comme_doublons_exacts_meme_classe": int(removed_duplicates),
        "lignes_finales_train": int(len(clean)),
        "repartition_finale": {
            str(k): int(v)
            for k, v in clean["topic"].value_counts().items()
        },
        "validation_et_test_modifies": False
    }

    report["fichiers_generes"] = [
        "train_clean.parquet",
        "train_ambiguous.parquet",
        "validation_selected.parquet",
        "test_selected.parquet"
    ]

    report_path = METADATA / "cleaning_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nPRÉPARATION TERMINÉE")
    print("--------------------")
    print(f"Train nettoyé : {len(clean):,} lignes")
    print(f"Lignes ambiguës isolées : {len(ambiguous):,}")
    print(f"Doublons retirés : {removed_duplicates:,}")
    print(f"Validation : {len(validation):,} lignes")
    print(f"Test : {len(test):,} lignes")
    print(f"\nRapport : {report_path}")


if __name__ == "__main__":
    main()
