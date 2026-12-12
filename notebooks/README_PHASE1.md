# Phase 1 — Exploration MLSUM français

## Installation
Créer un environnement virtuel, puis :

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements_phase1.txt
```

## Exécution
Depuis la racine du dépôt, télécharger les colonnes utiles et préparer les
splits nettoyés :

```bash
python src/fetch_mlsum_light.py
python src/explore_mlsum.py
python src/prepare_dataset.py
python src/train_models.py
```

Le téléchargeur utilise HTTP Range et ne transfère que `title` et `topic`.
Pour tester le pipeline sans connexion, générez un jeu synthétique avec
`python src/generate_sample_dataset.py` (ce jeu n'est pas utilisable comme
résultat MLSUM). Sinon, placer les shards Parquet dans
`data/raw/mlsum_fr_light/` en les nommant
`train_0000.parquet`, `validation_0000.parquet` et `test_0000.parquet` (plus
tous les shards supplémentaires du train). Ces fichiers ne doivent pas être
commités.

## Résultats
Les splits officiels sont conservés. Le nettoyage retire les titres vides,
les doublons normalisés entre splits et les titres portant des étiquettes
contradictoires. Seul l'entraînement est sous-échantillonné de manière
reproductible pour équilibrer les classes ; les proportions naturelles de
validation/test restent visibles dans le rapport.

## À faire après exécution
Les distributions exploratoires et le rapport de nettoyage sont écrits dans
`data/metadata/`. Les résultats de comparaison, matrice de confusion et
courbes du MLP sont dans `outputs/`, ainsi que les erreurs du modèle retenu.
Le modèle retenu est écrit dans
`models/classifier_pipeline.joblib`.

Les quatre classes d'expérience sont sélectionnées selon leurs effectifs dans
le split d'entraînement ; leurs noms et comptes sont enregistrés dans le
rapport de nettoyage. Les résultats produits sont locaux ; aucun texte du
corpus ni modèle entraîné ne doit être publié sans vérification des conditions
de la source.
