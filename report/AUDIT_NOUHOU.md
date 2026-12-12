# Audit du travail de Nouhou

## Résumé

Le travail couvre les axes principaux demandés : constitution du corpus,
nettoyage des titres, séparation des données, équilibre des classes et analyse
qualitative des erreurs. Les résultats enregistrés sont cohérents sur les 2 000
titres annoncés : 70 % entraînement, 15 % validation, 15 % test et 500 titres
par thème.

## Manquements constatés

1. **Reconstitution incomplète du corpus**
   - Les fichiers CSV produits ne sont pas versionnés dans la branche.
   - La sélection précédente ne lisait que les 15 000 premières lignes du
     fichier source au lieu de l'intégralité du split d'entraînement.
2. **Source et licence insuffisamment reproductibles**
   - Le notebook dépendait d'une URL directe et contenait de nombreuses
     cellules de dépannage.
   - La licence non commerciale et la redistribution restreinte n'étaient pas
     centralisées dans une règle de corpus.
3. **Nettoyage incomplet**
   - Les titres étaient normalisés uniquement pour l'audit, pas toujours
     sauvegardés sous leur forme nettoyée.
   - Le script ne vérifiait pas automatiquement tous les croisements de
     doublons normalisés après séparation.
4. **Analyse des biais limitée**
   - L'analyse portait surtout sur la longueur des titres et les termes les plus
     fréquents dans les erreurs.
   - Elle ne produisait pas de bilan automatique vérifiable à partir des fichiers
     versionnés.

## Corrections apportées

- ajout de `src/prepare_corpus.py` pour charger tout le split source,
  compter les thèmes, nettoyer les titres, supprimer les doublons, équilibrer,
  séparer et écrire un rapport JSON reproductible ;
- ajout de `src/analyze_errors.py` pour auditer les tailles, l'équilibre, les
  croisements de titres et les indices linguistiques ;
- ajout de règles explicites dans `data/CORPUS_RULES.md` ;
- ajout de tests unitaires synthétiques dans `tests/test_prepare_corpus.py` ;
- ajout de `seaborn`, `joblib` et Jupyter aux dépendances.

## Vérification

- les deux tests unitaires synthétiques passent ;
- les sources Python compilent ;
- l'exécution réelle du téléchargement est bloquée dans cet environnement par
  l'indisponibilité DNS du site GitLab.
