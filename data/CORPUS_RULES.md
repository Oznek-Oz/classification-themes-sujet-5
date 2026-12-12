# Règles du corpus — MLSUM français

## Source autorisée

- Jeu de données : `reciTAL/mlsum`, configuration `fr`
- Source de secours reproductible : le fichier JSONL officiel du dépôt MLSUM
- Usage : recherche pédagogique non commerciale uniquement
- Droits : les droits des textes appartiennent aux éditeurs d’origine ; ne pas
  redistribuer le corpus brut dans le dépôt public
- Utiliser un fichier MLSUM local avec
  `python src/prepare_corpus.py --input-file data/raw/fr_train.jsonl`.
  Un extrait JSONL local est aussi accepté, à condition d’avoir au moins
  7 titres distincts dans chacune des quatre classes.

## Préparation

1. Charger l’intégralité du split d’entraînement du dépôt source.
2. Compter toutes les classes et sélectionner les quatre thèmes les plus fréquents.
3. Refuser les titres ou thèmes vides.
4. Normaliser Unicode (NFKC), les espaces et les caractères de contrôle.
5. Supprimer les doublons normalisés avant le sous-échantillonnage.
6. Sous-échantillonner avec `random_state=42` jusqu’au minimum disponible.
7. Séparer les données en 70 % entraînement, 15 % validation, 15 % test,
   stratifiées avec `random_state=42`.
8. Vérifier qu’aucune clé normalisée de titre n’apparaît dans deux splits.
9. Sauvegarder un rapport JSON avec les effectifs, les classes, la source et
   la graine aléatoire.

## Analyse linguistique

Les erreurs doivent être analysées au minimum par :

- matrice de confusion ;
- longueur des titres ;
- nombres propres / références implicites lorsque détectables ;
- termes discriminants entre prédictions correctes et erreurs ;
- performances par classe ;
- exemples de prédictions correctes et incorrectes.

Les résultats ne permettent pas d’attribuer automatiquement un biais à une
communauté. Toute conclusion doit distinguer biais observé, données limitées
et limites du corpus.
