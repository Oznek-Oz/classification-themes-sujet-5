# Classification automatique des thèmes de titres de presse

## 1. Présentation du projet

Ce projet est réalisé dans le cadre du TPE pratique de Deep Learning (Sujet 5), à l'École Nationale Supérieure Polytechnique de Maroua, niveau 5, année académique 2026-2027.

**Objectif :** développer un système capable d'attribuer automatiquement une catégorie thématique à un titre de presse en langue française.

Le projet porte sur quatre catégories :
- Culture
- Économie
- Politique
- Sport

Il vise à étudier les méthodes de représentation textuelle et de classification automatique, à comparer plusieurs modèles et à analyser leurs erreurs.

## 2. Équipe et organisation

| Membre | Branche | Responsabilités |
|---|---|---|
| Tchikaya | `Tchikaya` | Coordination, intégration, validation et documentation collective |
| Nouhou | `Nouhou` | Constitution et préparation du corpus, séparation des données, analyse des erreurs et des biais |
| Onambele | `Onambele` | Modélisation, entraînement, comparaison et démonstrateur |

Les contributions sont développées sur des branches individuelles et soumises à validation avant leur intégration dans `main`.

## 3. Source et constitution du corpus

Le corpus initial est constitué à partir du jeu de données MLSUM, dans sa version française.

Les titres ont été sélectionnés selon quatre catégories : `culture`, `economie`, `politique` et `sport`.

Après sélection et contrôle, le corpus expérimental comprend **2 000 titres**, répartis de manière équilibrée :

| Catégorie | Nombre de titres |
|---|---:|
| Culture | 500 |
| Économie | 500 |
| Politique | 500 |
| Sport | 500 |
| **Total** | **2 000** |

Les données ont fait l'objet de contrôles portant notamment sur les valeurs manquantes, les doublons, la cohérence des catégories et les dates.

**Qualité de la source :** MLSUM est autorisé pour une utilisation
pédagogique et académique non commerciale. Les droits des articles appartiennent
aux éditeurs d'origine. Le corpus brut ne doit pas être publié dans ce dépôt.
Une référence reproductible doit être conservée avec l'URL de la source, sa
licence et la date d'acquisition.

La période couverte par les titres sélectionnés s'étend du 1er janvier au 15 mai 2010. Cette période constitue une limite à prendre en compte dans l'interprétation des résultats.

**Note sur les données :** les fichiers du corpus ne sont pas publiés dans ce dépôt à ce stade. Les conditions de redistribution de la source doivent être vérifiées avant toute diffusion des données.

## 4. Préparation et séparation des données

Le corpus a été réparti en trois ensembles avec une séparation stratifiée et une graine aléatoire fixée à 42.

| Ensemble | Nombre de titres | Proportion |
|---|---:|---:|
| Entraînement | 1 400 | 70 % |
| Validation | 300 | 15 % |
| Test | 300 | 15 % |
| **Total** | **2 000** | **100 %** |

Chaque ensemble conserve une représentation équilibrée des quatre catégories.

Les intersections entre les ensembles ont été vérifiées afin d'éviter la présence de titres identiques dans plusieurs partitions.

## 5. Approches de modélisation

Deux approches ont été expérimentées à partir d'une représentation TF-IDF des titres.

### 5.1. Modèle de référence : régression logistique

La première approche utilise :
- une vectorisation TF-IDF ;
- les unigrammes et bigrammes ;
- une régression logistique comme classificateur.

Cette approche constitue le modèle de référence pour la comparaison.

### 5.2. Réseau de neurones dense : MLP

Une seconde approche utilise un perceptron multicouche (*Multi-Layer Perceptron*), avec deux couches cachées de 128 et 64 neurones.

Le réseau est entraîné sur les vecteurs TF-IDF.

**Précision méthodologique :** ce modèle est un réseau de neurones appliqué à des caractéristiques TF-IDF. Il ne s'agit pas d'un modèle utilisant des embeddings sémantiques préentraînés.

## 6. Résultats sur l'ensemble de validation

Les performances suivantes ont été obtenues sur les 300 titres de validation.

| Modèle | Exactitude (Accuracy) | F1 macro |
|---|---:|---:|
| Régression logistique TF-IDF | 73,67 % | 0,7380 |
| MLP sur TF-IDF | 73,00 % | 0,7302 |

La régression logistique obtient une exactitude légèrement supérieure au MLP, avec un écart de 0,67 point de pourcentage.

Ces résultats montrent que l'ajout d'un réseau de neurones dense ne garantit pas automatiquement une amélioration des performances.

**Important :** ces résultats correspondent à l'ensemble de validation. L'évaluation finale sur l'ensemble de test reste à effectuer.

## 7. Analyse des erreurs et des limites

L'analyse des prédictions met en évidence plusieurs difficultés :
- confusion entre les catégories culture et économie ;
- difficulté à interpréter certains titres courts ou métaphoriques ;
- présence de références implicites et de noms propres ;
- manque de contexte lorsqu'on utilise uniquement les titres ;
- limites d'une représentation fondée sur les fréquences lexicales.

La catégorie culture constitue notamment une destination fréquente des erreurs des autres catégories.

Ces observations soulignent l'intérêt d'étudier des représentations textuelles capables de mieux prendre en compte le contexte et les relations sémantiques.

## 8. Organisation du dépôt

```text
classification-themes-sujet-5/
│
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_constitution_exploration_corpus.ipynb
│   └── 02_vectorisation_modelisation.ipynb
├── models/
├── src/
├── demo/
├── report/
└── presentation/
```

Les données et les modèles entraînés sont conservés localement pour le moment et ne sont pas inclus dans le dépôt public.

## 9. Technologies utilisées

- Python 3.13
- Jupyter Notebook
- pandas et NumPy
- scikit-learn
- Matplotlib
- Joblib

## 10. Reproductibilité

Les notebooks documentent les principales étapes de constitution du corpus, de préparation des données, de vectorisation, d'entraînement et d'évaluation.

Pour reproduire les expériences, il est nécessaire de disposer des données sources et des fichiers intermédiaires correspondants, conservés localement à ce stade.

Les paramètres et les graines aléatoires utilisés sont indiqués dans les notebooks.

## 11. Livrables et perspectives

Les travaux réalisés comprennent :
- un notebook consacré à la constitution et à l'exploration du corpus ;
- un notebook consacré à la vectorisation et à la modélisation ;
- une comparaison de deux approches de classification ;
- une analyse quantitative et qualitative des erreurs.

Les prochaines étapes collectives portent notamment sur :
- l'évaluation finale sur l'ensemble de test ;
- la consolidation du rapport ;
- l'intégration des contributions ;
- la réalisation et la vérification du démonstrateur ;
- la préparation de la présentation finale.

## 12. Résumé de revue de Nouhou

### Points conformes
- les quatre thèmes culture, économie, politique et sport sont fixés ;
- une séparation 70/15/15 avec une graine 42 est utilisée ;
- les ensembles sont équilibrés à 75 exemples par classe en validation/test ;
- les prédictions finales sont effectuées sur le jeu de test ;
- les confusions sont documentées.

### Manquements corrigés
- une règle de constitution reproductible a été ajoutée dans
  `src/prepare_corpus.py` ;
- un inventaire complet du split d'entraînement remplace l'échantillonnage
  artificiel limité aux 15 000 premières lignes ;
- les titres sont normalisés, nettoyés et dédupliqués avant sous-échantillonnage ;
- les quatre thèmes sont explicitement documentés et paramétrables ;
- les proportions et croisements de titres sont enregistrés dans
  `data/processed/corpus_report.json` ;
- les règles de licence, de redistribution et d'analyse des biais sont
  documentées dans `data/CORPUS_RULES.md`.


## Références

Les références seront ajoutées avec :

- le titre de la source ;
- son auteur ou organisme ;
- sa date ;
- son URL ;
- sa licence, lorsqu'elle est disponible ;
- la date de consultation.

## Cadre académique

- Enseignant : Dr Touza Isaac
- Établissement : École Nationale Supérieure Polytechnique de Maroua
- Filières : Data Science et Arts et Humanités Numériques
- Niveau : 5
- Année académique : 2026-2027
