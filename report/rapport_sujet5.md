# Rapport — Classification automatique de thèmes dans des titres et articles de presse (Sujet 5)

**Équipe :** Tchikaya (`Oznek-Oz`), Nouhou (`Mairamoualhn`), Onambele (`willyli65106-ai`)  
**Encadrement :** Dr Touza Isaac — ENSPM (Data Science & Arts et Humanités Numériques, Niveau 5, 2026-2027)  
**Format cible :** 8 à 12 pages

---

## 1. Introduction et problématique

- Contexte de la veille médiatique et de l'organisation automatique d'articles de presse.
- **Problématique :** Comment attribuer automatiquement un thème pertinent à partir d'un titre ou d'un court texte de presse en français ?
- Portée du prototype : outil pédagogique, sans vocation de publication automatisée ou de modération éditoriale.

## 2. Objectifs du projet

1. Retenir les **4 thèmes les plus récurrents** et clairement distincts du sous-ensemble français de MLSUM.
2. Constituer un corpus nettoyé, dédupliqué, équilibré et documenté.
3. Établir un modèle de référence simple (TF-IDF + classificateur linéaire).
4. Développer et entraîner une approche Deep Learning adaptée au texte en français.
5. Comparer les deux approches à l'aide de métriques cohérentes et analyser les erreurs.
6. Fournir un démonstrateur interactif capable de classer un titre saisi par l'utilisateur.

## 3. Jeu de données : MLSUM (`fr`)

- **Source :** MLSUM (*Multilingual Summarization Corpus*, EMNLP 2020), sous-ensemble français (`reciTAL/mlsum`, configuration `fr` sur Hugging Face).
- **Champs exploités :** `title`, `topic` (et comparaison éventuelle avec `summary`/`text`).
- **Sélection des 4 thèmes :** *(à compléter avec le tableau des fréquences issues de l'exploration par Nouhou)*.
- **Préparation et nettoyage :** suppression des valeurs manquantes, déduplication inter-splits, rééquilibrage et tailles finales de `train`, `validation` et `test`. *(À compléter avec les chiffres exacts).*

## 4. Méthodologie et approches de modélisation

### 4.1 Modèle de référence (Baseline)
- Représentation TF-IDF (n-grammes, filtrage de fréquence) + classificateur simple.
- Justification : vérifier la séparabilité des 4 thèmes et fixer un seuil de comparaison fiable.

### 4.2 Approche Deep Learning
- *(À compléter avec l'architecture retenue par Onambele : embeddings / modèle pré-entraîné multilingue ou français, hyperparamètres, fonction de perte, optimiseur, matériel utilisé).*

## 5. Protocole d'évaluation et résultats

### 5.1 Métriques retenues
- Exactitude globale (*Accuracy*).
- Précision, rappel et score F1 par thème (et moyennes macro/pondérée).
- Matrice de confusion.
- Courbes d'apprentissage (perte et exactitude en entraînement et validation).
- Temps d'entraînement et taille des ensembles.

### 5.2 Tableau comparatif des résultats
*(À compléter après exécution des expériences : Baseline vs Deep Learning).*

### 5.3 Analyse qualitative des prédictions
*(Exemples concrets de titres bien classés et mal classés).*

## 6. Analyse des erreurs, limites, biais et utilisation responsable

- **Confusions fréquentes :** chevauchement sémantique entre certaines rubriques journalistiques (ex. titres courts ou métaphoriques).
- **Limites liées aux données :** biais éditoriaux du journal source dans MLSUM `fr`, évolution temporelle du vocabulaire, restriction à 4 thèmes.
- **Utilisation responsable :** transparence sur le taux d'erreur, usage non commercial conforme à la licence MLSUM, absence de décision automatisée critique.

## 7. Démonstrateur et reproductibilité

- Présentation du démonstrateur (`demo/`).
- Rappel des conditions de reproductibilité (`requirements.txt`, `notebooks/00_pipeline_principal.ipynb`, graine `SEED=42`).

## 8. Conclusion et perspectives

- Synthèse des apports et pistes d'amélioration (intégration du résumé `summary`, fine-tuning complet, extension à davantage de thèmes).

## 9. Références

1. Scialom, T., Dray, P.-A., Lamprier, S., Piwowarski, B., & Staiano, J. (2020). *MLSUM: The Multilingual Summarization Corpus*. Proceedings of EMNLP 2020, 8051–8067. https://aclanthology.org/2020.emnlp-main.647/ (arXiv:2004.14900). Licence : recherche non commerciale uniquement. Consulté le 11 décembre 2026.
2. reciTAL. *MLSUM dataset (`mlsum`, config `fr`)*. Hugging Face Datasets. https://huggingface.co/datasets/reciTAL/mlsum. Licence : autre / restreinte (recherche non commerciale uniquement). Consulté le 11 décembre 2026.
