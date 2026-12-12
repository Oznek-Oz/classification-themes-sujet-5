"""Generate a small, clearly synthetic French title dataset for pipeline tests."""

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


def generate(
    output_dir: Path = OUTPUT_DIR,
    train_per_class: int = 120,
    validation_per_class: int = 30,
    test_per_class: int = 30,
    seed: int = SEED,
) -> dict:
    if min(train_per_class, validation_per_class, test_per_class) < 1:
        raise ValueError("Chaque split doit contenir au moins un exemple par classe")

    needed = train_per_class + validation_per_class + test_per_class
    randomizer = random.Random(seed)
    candidates = build_candidates()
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

    split_frames = {}
    for topic, titles in candidates.items():
        if len(titles) < needed:
            raise ValueError(
                f"Pas assez de titres synthétiques pour {topic}: "
                f"{len(titles)} disponibles, {needed} requis"
            )
        randomizer.shuffle(titles)
        selected = titles[:needed]
        split_frames[topic] = {
            "train": selected[:train_per_class],
            "validation": selected[
                train_per_class:train_per_class + validation_per_class
            ],
            "test": selected[train_per_class + validation_per_class:],
        }

    sizes = {
        "train": train_per_class,
        "validation": validation_per_class,
        "test": test_per_class,
    }
    for split, per_class in sizes.items():
        rows = [
            {"title": title, "topic": topic}
            for topic in candidates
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
        "classes": list(candidates),
        "rows_per_class": sizes,
        "files": [f"{split}_0000.parquet" for split in split_names],
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère un petit jeu synthétique pour tester le pipeline."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-per-class", type=int, default=120)
    parser.add_argument("--validation-per-class", type=int, default=30)
    parser.add_argument("--test-per-class", type=int, default=30)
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
