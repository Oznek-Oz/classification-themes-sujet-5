# Branche Onambele

## Rôle

Cette branche appartient à **Onambele**. Elle est chargée de la modélisation, de l'entraînement, de l'évaluation et du démonstrateur.

## Travaux prévus

- construire un modèle de référence simple ;
- choisir une représentation adaptée aux textes ;
- tester un modèle Deep Learning ;
- préparer l'entraînement reproductible ;
- enregistrer les paramètres et les jeux de données utilisés ;
- produire les courbes d'apprentissage ;
- calculer les résultats par thème ;
- construire la matrice de confusion ;
- comparer les approches testées ;
- analyser les confusions les plus fréquentes ;
- créer un démonstrateur de classification ;
- documenter les limites du modèle ;
- proposer des exemples permettant de tester le modèle.

## Approches possibles

- TF-IDF avec un classificateur simple comme modèle de référence ;
- embeddings de phrases suivis d'un réseau dense ;
- modèle pré-entraîné multilingue utilisé comme extracteur de caractéristiques ;
- comparaison avec les ressources disponibles dans l'environnement d'entraînement.

## Livrables attendus sur cette branche

- notebook d'entraînement ;
- modèle enregistré ;
- courbes d'entraînement ;
- tableau des performances ;
- matrice de confusion ;
- démonstrateur ;
- liste des erreurs importantes ;
- comparaison entre le modèle de référence et le modèle Deep Learning.

## Règles de travail

- commencer par un modèle simple ;
- garder les paramètres reproductibles ;
- enregistrer les résultats de chaque expérience ;
- ne pas modifier directement la branche `main` ;
- demander la validation de Tchikaya par une pull request.
