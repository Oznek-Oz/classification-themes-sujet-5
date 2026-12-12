# Règles du corpus et de validation — MLSUM (`fr`)

## 1. Source retenue

- **Jeu de données :** MLSUM (*Multilingual Summarization Corpus*)
- **Dépôt Hugging Face :** `reciTAL/mlsum` (configuration `fr`)
- **Usage :** strictement pédagogique et académique (recherche non commerciale uniquement).

Un jeu de titres synthétiques peut être généré pour tester l'exécution du
pipeline (`python -m src.generate_sample_dataset`). Il est explicitement marqué
comme synthétique, ne remplace pas MLSUM et ne doit pas servir à rapporter les
performances du projet.

## 2. Sélection des 4 thèmes

1. Compter les occurrences de chaque étiquette `topic` sur le split d'entraînement brut de `mlsum` (`fr`).
2. Retenir exclusivement les **4 thèmes les plus récurrents** (en excluant toute valeur vide, nulle ou générique si non pertinente, avec justification documentée).
3. Figer la liste exacte des 4 thèmes retenus et leur mapping (`label2id` / `id2label`) dans le dépôt avant l'entraînement final.

## 3. Règles de nettoyage et de qualité

- **Champs obligatoires :** conserver `title`, `topic` (et éventuellement `summary` / `text` si utilisés dans une expérience comparative).
- **Valeurs manquantes :** supprimer les lignes où `title` ou `topic` est vide, nul ou composé uniquement d'espaces.
- **Doublons :** supprimer les doublons exacts sur `title` (après normalisation des espaces) afin d'éviter toute fuite entre `train`, `validation` et `test`.
- **Nettoyage léger :** normaliser les espaces multiples et caractères de contrôle sans altérer la casse utile ou les accents avant vectorisation.
- **Données personnelles :** ne stocker aucune information personnelle ou sensible inutile.

## 4. Répartition et équilibre des classes

- **Splits :** utiliser les splits `train`, `validation` et `test` (ou une séparation stratifiée documentée si un rééchantillonnage est appliqué).
- **Équilibre :** vérifier la distribution des 4 thèmes dans chaque split ; en cas de fort déséquilibre, appliquer un sous-échantillonnage reproductible (`random_state=42`) ou documenter l'utilisation de poids de classes (`class_weight`).
- **Sorties attendues dans `data/processed/` :**
  - fichiers nettoyés et prêts pour l'entraînement (ou script de génération reproductible) ;
  - un court bilan chiffré (taille avant/après nettoyage, répartition par classe et par split).

## 5. Critères d'acceptation (revue Tchikaya)

- [ ] Les 4 thèmes les plus récurrents sont clairement listés avec leurs effectifs.
- [ ] Aucun doublon entre `train`, `validation` et `test`.
- [ ] Les proportions des 4 classes sont vérifiées et documentées.
- [ ] Le script ou notebook de préparation est 100 % reproductible (`seed` fixée).
