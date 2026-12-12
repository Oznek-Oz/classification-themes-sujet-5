"""Generate a synthetic French title dataset for pipeline tests."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "raw" / "mlsum_fr_light"
SEED = 42
TITLE_TEMPLATES = (
    "{title}",
    "Dans la région, {lower_title}",
    "À la une : {lower_title}",
    "{title} : ce qu'il faut retenir",
    "{title}, un point d'actualité",
    "Pourquoi {lower_title} ?",
    "Les enjeux autour de {lower_title}",
    "Ce que l'on sait : {lower_title}",
    "Le point sur {lower_title}",
    "Un dossier à suivre : {lower_title}",
    "Les acteurs concernés évoquent {lower_title}",
    "Retour sur {lower_title}",
)
TEMPLATES_BY_SPLIT = {
    "train": TITLE_TEMPLATES[:6],
    "validation": TITLE_TEMPLATES[6:9],
    "test": TITLE_TEMPLATES[9:],
}


def build_candidates() -> dict[str, list[str]]:
    culture = []
    events = [
        "les Nuits du Livre", "la Semaine des Arts", "le Festival des Rives",
        "les Rencontres du Théâtre", "la Fête des Images", "le Salon des Voix",
        "les Journées du Patrimoine", "le Printemps des Scènes", "la Biennale du Nord",
        "les Escales Musicales", "le Mois de la Photographie", "les Rencontres du Conte",
    ]
    cities = [
        "Lyon", "Nantes", "Dijon", "Rennes", "Lille", "Tours", "Bordeaux",
        "Grenoble", "Rouen", "Limoges", "Nancy", "Avignon", "Caen", "Metz", "Arles",
    ]
    for event in events:
        for city in cities:
            culture.append(f"{event} attire un public nombreux à {city}")

    museums = [
        "des Rives", "du Vitrail", "des Arts Modernes", "de la Céramique",
        "des Traditions", "du Port", "des Images", "des Civilisations",
        "de la Musique", "des Jardins", "du Papier", "des Métiers",
    ]
    subjects = [
        "la mémoire des villes", "les paysages oubliés", "l'art du quotidien",
        "les créatrices du siècle dernier", "les voyages en Méditerranée",
        "les couleurs de la nuit", "les archives familiales", "la vie des ateliers",
        "les récits de migration", "les formes du vivant", "les objets de l'enfance",
        "la photographie documentaire",
    ]
    for museum in museums:
        for subject in subjects:
            culture.append(
                f"Le musée {museum} consacre une exposition à {subject}"
            )

    economy = []
    companies = [
        "Atelier Boréal", "Groupe des Horizons", "Maison Vermeil",
        "Coopérative des Vallons", "Novacier", "Énergies du Levant",
        "Réseau des Sources", "Manufacture Arpège", "Logistique des Coteaux",
        "Ferme des Trois Prés", "Bâtir Demain", "Techniques Noroît",
        "Papeteries du Canal", "Mobilités Céladon", "Banque des Territoires",
        "Industries Clairval", "Marchés du Centre", "Transports Aurore",
        "Services du Parc", "Filière des Bocages",
    ]
    sectors = [
        "la production locale", "les matériaux recyclés", "la livraison à vélo",
        "les équipements agricoles", "la rénovation des bâtiments",
        "les réseaux de chaleur", "les emballages réutilisables",
        "la transformation du bois", "les véhicules électriques",
        "la distribution alimentaire", "les services numériques",
        "les circuits de proximité",
    ]
    for company in companies:
        for sector in sectors:
            economy.append(
                f"{company} investit dans {sector} pour soutenir sa croissance"
            )

    politics = []
    institutions = [
        "Le gouvernement", "Les députés", "Le conseil municipal",
        "La commission parlementaire", "Les élus régionaux", "Le Sénat",
        "L'Assemblée nationale", "Le ministère", "Les maires",
        "La majorité parlementaire", "Les représentants locaux",
        "Le conseil départemental",
    ]
    policies = [
        "la rénovation des écoles", "l'accès aux soins", "la transition énergétique",
        "le logement social", "les transports publics", "la protection des rivières",
        "la formation professionnelle", "la fiscalité des petites entreprises",
        "la prévention des inondations", "l'accompagnement des familles",
        "la décentralisation", "la rénovation des quartiers",
        "la politique agricole", "le financement des universités",
        "la sécurité routière", "la gestion des déchets",
        "les services publics ruraux", "la rénovation du patrimoine",
    ]
    for institution in institutions:
        for policy in policies:
            politics.append(
                f"{institution} débat d'un nouveau plan consacré à {policy}"
            )

    sport = []
    teams = [
        "les Aigles de l'Est", "le Racing des Dunes", "l'Union des Cèdres",
        "les Loups de la Vallée", "le Club des Remparts", "les Étoiles du Port",
        "l'Avenir des Collines", "le Sporting des Prés", "les Cavaliers du Lac",
        "l'Olympique des Sources", "les Panthères du Centre", "le Stade des Pins",
        "les Faucons du Nord", "l'Entente des Rives", "les Lions de l'Aube",
        "le Volley des Monts", "les Coureurs du Parc", "le Basket des Halles",
    ]
    competitions = [
        "la Coupe régionale", "le championnat national", "la finale de printemps",
        "le tournoi des clubs", "les Jeux universitaires", "le rendez-vous européen",
        "la course des sommets", "le championnat féminin",
        "la compétition interclubs", "le tournoi d'automne",
        "la rencontre décisive", "les épreuves nationales",
    ]
    for team in teams:
        for competition in competitions:
            sport.append(f"{team} se qualifie pour {competition}")

    return {
        "culture": culture,
        "economie": economy,
        "politique": politics,
        "sport": sport,
    }


def build_split_titles(
    base_titles: list[str],
    split: str,
    count: int,
    randomizer: random.Random,
) -> list[str]:
    """Create unique titles using disjoint templates for each data split."""
    templates = TEMPLATES_BY_SPLIT[split]
    titles = []
    for base_title in base_titles:
        lower_title = base_title[:1].lower() + base_title[1:]
        titles.extend(
            template.format(title=base_title, lower_title=lower_title)
            for template in templates
        )
    if len(set(titles)) != len(titles):
        raise ValueError(f"Les variantes synthétiques de {split} ne sont pas uniques")
    if len(titles) < count:
        raise ValueError(
            f"Pas assez de titres synthétiques pour {split}: "
            f"{len(titles)} disponibles, {count} requis"
        )
    randomizer.shuffle(titles)
    return titles[:count]


def generate(
    output_dir: Path = OUTPUT_DIR,
    train_per_class: int = 1250,
    validation_per_class: int = 250,
    test_per_class: int = 250,
    seed: int = SEED,
) -> dict:
    if min(train_per_class, validation_per_class, test_per_class) < 1:
        raise ValueError("Chaque split doit contenir au moins un exemple par classe")

    randomizer = random.Random(seed)
    base_candidates = build_candidates()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_names = ("train", "validation", "test")
    expected_files = {f"{split}_0000.parquet" for split in split_names}
    existing_files = {path.name for path in output_dir.glob("*.parquet")}
    existing_manifest_path = output_dir / "dataset_manifest.json"
    if existing_files and not existing_manifest_path.is_file():
        raise FileExistsError(
            f"{output_dir} contient déjà des Parquet sans manifeste; "
            "choisissez un autre --output-dir pour ne pas écraser des données."
        )
    if existing_manifest_path.is_file():
        existing_manifest = json.loads(
            existing_manifest_path.read_text(encoding="utf-8")
        )
        if not existing_manifest.get("synthetic"):
            raise FileExistsError(
                f"Le manifeste dans {output_dir} ne décrit pas un jeu synthétique."
            )
        if existing_files - expected_files:
            raise FileExistsError(
                f"Des shards supplémentaires existent dans {output_dir}; "
                "choisissez un autre --output-dir."
            )

    sizes = {
        "train": train_per_class,
        "validation": validation_per_class,
        "test": test_per_class,
    }
    split_names = tuple(sizes)
    split_frames = {
        topic: {
            split: build_split_titles(titles, split, sizes[split], randomizer)
            for split in sizes
        }
        for topic, titles in base_candidates.items()
    }

    all_split_title_sets = {
        split: {
            title
            for topic in base_candidates
            for title in split_frames[topic][split]
        }
        for split in sizes
    }
    for left_index, left_split in enumerate(split_names):
        for right_split in split_names[left_index + 1:]:
            duplicates = all_split_title_sets[left_split] & all_split_title_sets[right_split]
            if duplicates:
                raise ValueError(
                    f"Des titres synthétiques sont partagés entre "
                    f"{left_split} et {right_split}"
                )

    for split, per_class in sizes.items():
        rows = [
            {"title": title, "topic": topic}
            for topic in base_candidates
            for title in split_frames[topic][split]
        ]
        randomizer.shuffle(rows)
        pd.DataFrame(rows, columns=["title", "topic"]).to_parquet(
            output_dir / f"{split}_0000.parquet",
            index=False,
        )

    manifest = {
        "synthetic": True,
        "dataset_name": "sujet5_synthetic_french_titles",
        "source": "Généré localement par src/generate_sample_dataset.py",
        "purpose": "Test technique du pipeline uniquement; ne pas présenter comme MLSUM",
        "warning": (
            "Ces titres artificiels ne sont pas des données journalistiques "
            "réelles et ne permettent pas de conclure sur les performances "
            "attendues sur MLSUM."
        ),
        "seed": seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(base_candidates),
        "rows_per_class": sizes,
        "rows_per_split": {
            split: per_class * len(base_candidates)
            for split, per_class in sizes.items()
        },
        "title_generation": (
            "Artificial titles composed from class templates. Train, validation, "
            "and test use separate phrase templates; the resulting data is for "
            "pipeline checks only."
        ),
        "files": [f"{split}_0000.parquet" for split in split_names],
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Génère un jeu synthétique (5 000 train, 1 000 validation, "
            "1 000 test par défaut) pour tester le pipeline."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--train-per-class",
        type=int,
        default=1250,
        help="Titres par classe pour le train (1 250 par défaut, soit 5 000 au total).",
    )
    parser.add_argument(
        "--validation-per-class",
        type=int,
        default=250,
        help="Titres par classe pour la validation (250 par défaut, soit 1 000 au total).",
    )
    parser.add_argument(
        "--test-per-class",
        type=int,
        default=250,
        help="Titres par classe pour le test (250 par défaut, soit 1 000 au total).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    manifest = generate(
        args.output_dir,
        args.train_per_class,
        args.validation_per_class,
        args.test_per_class,
        args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
