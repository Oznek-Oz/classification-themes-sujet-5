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
Depuis le dossier contenant le script :

```bash
python 01_exploration_mlsum.py
```

Le chargement initial de MLSUM peut demander plusieurs Go d'espace disque et une connexion Internet stable.

## Résultats
Les fichiers sont créés dans `outputs/`. Le script calcule les quatre thèmes à partir du split d'entraînement uniquement. Il n'effectue pas encore de sous-échantillonnage ni de séparation personnalisée 70/15/15 : les splits officiels du corpus sont conservés à cette étape pour éviter de mélanger exploration et préparation finale.

## À faire après exécution
Transmettre à l'équipe :
- `topic_frequencies_train.csv`
- `top4_counts_by_split.csv`
- `exploration_metadata.json`
- `distribution_topics_train.png`

Ne pas figer les quatre thèmes avant examen de ces résultats et vérification de leur cohérence sémantique.
