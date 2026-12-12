# Classification automatique de thèmes dans des articles ou titres de presse

## Présentation du projet

Ce dépôt contient le travail de notre équipe pour le **Sujet 5** du TPE pratique en Deep Learning de l'École Nationale Supérieure Polytechnique de Maroua.

**Objectif :** créer un programme capable d'attribuer automatiquement un thème à un titre de presse ou à un court article en français.

Le corpus retenu est le sous-ensemble français de **MLSUM** (`reciTAL/mlsum`,
configuration `fr`). Les quatre classes expérimentales sont déterminées par
leurs fréquences sur le split d'entraînement, puis vérifiées pour leur
cohérence sémantique avant l'évaluation finale.

Le modèle étudiera le texte, apprendra des exemples déjà classés, puis prédira le thème d'un nouveau texte. Il s'agit d'un prototype pédagogique, pas d'un outil de classement professionnel ou d'un système de publication automatisée.

## Équipe

| Membre | Compte GitHub | Branche | Responsabilité principale |
|---|---|---|---|
| Tchikaya | `Oznek-Oz` | `Tchikaya` | Coordination, intégration, corpus, revue finale |
| Nouhou | `Mairamoualhn` | `Nouhou` | Préparation des données et de l'évaluation |
| Onambele | `willyli65106-ai` | `Onambele` | Modélisation, entraînement et démonstrateur |

Nouhou et Onambele doivent soumettre leurs modifications par une pull request vers `main`. Tchikaya valide ces pull requests avant leur fusion.

## Organisation du travail

### Branche `Tchikaya`

- Coordination générale du dépôt
- Gestion du corpus et des règles de validation
- Notebook principal et intégration des contributions
- Revue des pull requests
- Préparation du rapport final et des éléments de présentation

### Branche `Nouhou`

- Constitution du corpus et recherche de sources libres ou autorisées
- Nettoyage des titres et articles
- Répartition des données : entraînement, validation et test
- Vérification de l'équilibre des classes
- Analyse des erreurs et des biais linguistiques

### Branche `Onambele`

- Création du modèle de référence
- Comparaison d'au moins deux approches
- Entraînement et mesure des performances
- Courbes d'apprentissage, matrice de confusion et tableau des résultats
- Développement du démonstrateur de classification

## Problématique

Comment attribuer automatiquement un thème pertinent à partir d'un titre ou d'un court texte de presse ?

## Objectifs

1. Retenir les **4 thèmes les plus récurrents** et clairement distincts du sous-ensemble français de MLSUM.
2. Constituer un corpus équilibré et documenté.
3. Vérifier la qualité des étiquettes.
4. Préparer les données d'entraînement, de validation et de test.
5. Construire un modèle simple de référence.
6. Comparer une approche simple avec une approche plus adaptée au texte.
7. Mesurer les performances par classe.
8. Analyser les confusions, les erreurs, les limites et les biais.
9. Produire un démonstrateur capable de classer un titre saisi par l'utilisateur.

## Approche technique

Le projet pourra utiliser Python avec TensorFlow/Keras ou PyTorch. Les bibliothèques NumPy, pandas, scikit-learn et Matplotlib seront utilisées pour les données, les mesures et les graphiques.

Deux niveaux d'approche sont recommandés :

- **Modèle de référence :** TF-IDF suivi d'un classificateur simple.
- **Approche Deep Learning :** embeddings de phrases suivis d'un réseau dense, ou utilisation légère d'un modèle pré-entraîné multilingue comme extracteur de caractéristiques.

Cette démarche permet d'abord de vérifier les données et d'établir un résultat de comparaison fiable.

## Jeu de données

Le projet s'appuie sur **MLSUM** (*Multilingual Summarization Corpus*), spécifiquement son **sous-ensemble français** disponible sur Hugging Face (`mlsum`, configuration `fr`, dépôt `reciTAL/mlsum`).

Champs exploités :

- `title` : titre de presse (entrée du modèle) ;
- `topic` : étiquette thématique d'origine, utilisée pour retenir les **4 thèmes les plus récurrents**.

Le téléchargeur n'extrait que ces deux colonnes afin de réduire le volume local
et de ne récupérer aucun corps d'article non utilisé par le modèle.

Le corpus préparé devra être :

- filtré sur les **4 thèmes les plus récurrents** du sous-ensemble `fr` ;
- suffisamment équilibré entre ces 4 thèmes (sous-échantillonnage ou stratification documentée) ;
- constitué de données documentées et utilisées dans un cadre strictement académique et non commercial ;
- séparé en ensembles d'entraînement, de validation et de test (sans fuite de données) ;
- vérifié pour éviter les doublons, titres vides et erreurs d'étiquetage ;
- décrit avec sa source, sa taille, sa licence et sa date d'acquisition.

Chaque texte devra conserver uniquement les informations nécessaires au projet. Les données personnelles ou sensibles ne doivent pas être utilisées.

## Méthode proposée

1. Définir les thèmes et les règles d'annotation.
2. Collecter ou sélectionner les textes.
3. Nettoyer les données sans supprimer d'information essentielle.
4. Vérifier l'équilibre des classes.
5. Construire les ensembles d'entraînement, de validation et de test.
6. Créer un modèle de référence.
7. Entraîner et évaluer le modèle Deep Learning.
8. Comparer les résultats avec des métriques cohérentes.
9. Étudier les erreurs du modèle.
10. Préparer le démonstrateur et les documents finaux.

## Évaluation

Les résultats devront au minimum contenir :

- exactitude globale ;
- précision, rappel et score F1 par thème ;
- matrice de confusion ;
- courbes d'entraînement et de validation ;
- taille des ensembles de données ;
- temps d'entraînement ;
- comparaison avec le modèle de référence ;
- exemples de prédictions correctes et incorrectes.

Les métriques seules ne suffisent pas : les résultats devront être expliqués avec des exemples concrets.

## Livrables attendus

- rapport court de 8 à 12 pages ;
- notebook Python propre, commenté et exécutable ;
- corpus documenté ;
- sources des données et licences disponibles ;
- tableau des performances ;
- matrice de confusion ;
- démonstrateur de classification ;
- présentation orale de 8 à 10 minutes ;
- analyse des erreurs, limites, biais et conditions d'utilisation responsable.

## Structure prévue du dépôt

```text
.
├── README.md
├── data/
├── notebooks/
├── src/
├── report/
├── presentation/
└── demo/
```

Cette structure pourra être complétée au cours du projet.

## Règles de collaboration

1. Travailler uniquement sur sa branche personnelle.
2. Faire des commits fréquents et décrits clairement.
3. Ne pas envoyer directement une modification sur `main`.
4. Ouvrir une pull request vers `main`.
5. Attendre la validation de Tchikaya.
6. Utiliser des noms de fichiers simples et cohérents.
7. Versionner le code et les résultats reproductibles.
8. Ne pas publier de données privées, secrets ou identifiants.

## Installation locale

```bash
git clone https://github.com/Oznek-Oz/classification-themes-sujet-5.git
cd classification-themes-sujet-5
python -m venv .venv
# Windows : .venv\Scripts\activate
# macOS/Linux :
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pour travailler sur une branche :

```bash
git switch Tchikaya
# ou
git switch Nouhou
# ou
git switch Onambele
```

## Reproductibilité

Le notebook final devra indiquer :

- les versions principales des bibliothèques ;
- les commandes d'installation nécessaires ;
- la source du corpus ;
- les paramètres d'entraînement ;
- les étapes de préparation des données ;
- les chemins des fichiers ;
- la procédure permettant de relancer les expériences.

## Références

Format suivi pour chaque source : titre, auteur(s) ou organisme, date, URL, licence (si disponible) et date de consultation.

1. **MLSUM: The Multilingual Summarization Corpus**
   - **Auteurs :** Thomas Scialom, Paul-Alexis Dray, Sylvain Lamprier, Benjamin Piwowarski, Jacopo Staiano
   - **Date :** Novembre 2020 (EMNLP 2020)
   - **URL :** https://aclanthology.org/2020.emnlp-main.647/ (prépublication : https://arxiv.org/abs/2004.14900)
   - **Licence :** Usage réservé à la recherche non commerciale (les droits des textes appartiennent aux éditeurs de presse d'origine)
   - **Date de consultation :** 11 décembre 2026

2. **Jeu de données MLSUM sur Hugging Face (`mlsum`, config `fr`)**
   - **Auteurs / Mainteneurs :** reciTAL (`reciTAL/mlsum`)
   - **Date :** 2020 (dépôt Hugging Face Datasets)
   - **URL :** https://huggingface.co/datasets/reciTAL/mlsum
   - **Licence :** Autre / Restreinte — recherche non commerciale uniquement
   - **Date de consultation :** 11 décembre 2026

## Cadre académique

- Enseignant : Dr Touza Isaac
- Établissement : École Nationale Supérieure Polytechnique de Maroua
- Filières : Data Science et Arts et Humanités Numériques
- Niveau : 5
- Année académique : 2026-2027

## Parcours Onambele — préparation, modèles et démonstrateur

Depuis la racine du dépôt, après installation des dépendances :

```bash
python src/fetch_mlsum_light.py
python src/explore_mlsum.py
python src/prepare_dataset.py
python src/train_models.py
python demo/classifier.py "Le club remporte le championnat"
```

Pour vérifier le flux sans téléchargement, un jeu **synthétique** (7 000 titres,
quatre classes équilibrées : 5 000 train, 1 000 validation et 1 000 test)
peut être créé avec
`python -m src.generate_sample_dataset`. Il est écrit dans
`data/raw/mlsum_fr_light/` et marqué comme synthétique dans son manifeste.
Il sert uniquement à valider le code : ses scores ne sont pas des résultats
académiques MLSUM.

Le téléchargeur ne conserve que les champs légers nécessaires, les scripts
reçoivent les trois splits officiels et nettoient les titres vides, doublons
inter-splits et étiquettes contradictoires. Le jeu d'entraînement est équilibré
par sous-échantillonnage reproductible (`seed=42`) ; validation et test gardent
leurs distributions naturelles, rapportées séparément.

`src/train_models.py` compare régression logistique TF-IDF et MLP TF-IDF,
sélectionne par F1 macro de validation, puis mesure le modèle retenu une seule
fois sur test. Les métriques, prédictions, courbes et matrice de confusion sont
écrites localement dans `outputs/`; le pipeline déployable est dans `models/`.
Le notebook associé est `notebooks/02_modelisation_evaluation.ipynb`.
Le notebook exécutable de bout en bout, y compris les diagnostics d'erreurs,
est `notebooks/03_pipeline_complet.ipynb`. Le rapport de synthèse est
`report/rapport_sujet5.md` et la présentation 10 diapositives est
`presentation/rapport_sujet5.pptx` (reproductible avec
`python presentation/generate_slides.py`).

### Démonstrateur Streamlit

Installez les dépendances avec `python -m pip install -r requirements.txt`.
Si le modèle local n'existe pas, générez et préparez l'échantillon, puis
entraînez le classifieur avec les commandes indiquées dans [`demo/README.md`](demo/README.md).
Lancez ensuite `streamlit run demo/streamlit_app.py`; l'application sera
disponible par défaut sur `http://localhost:8501`. Le jeu d'exemple est
synthétique et les scores affichés sont indicatifs, non calibrés.

MLSUM est destiné à la recherche non commerciale et les droits des articles
restent ceux des éditeurs d'origine. Ne pas publier les fichiers de données ni
les textes extraits.
