# Checklist des livrables et revue — Sujet 5

## Suivi par branche

### Branche `Tchikaya` (Coordination & Intégration)
- [x] Synchronisation avec `main` et mise à jour du `README.md` (MLSUM `fr`, 4 thèmes, références)
- [x] Règles du corpus et de validation (`data/CORPUS_RULES.md`)
- [x] Fichier de dépendances (`requirements.txt`)
- [x] Squelette du notebook principal (`notebooks/00_pipeline_principal.ipynb`)
- [x] Squelette du rapport (`report/rapport_sujet5.md`) et de la présentation (`presentation/plan_presentation.md`)
- [x] Intégration finale des contributions de `Nouhou` et `Onambele`
- [x] Exécution complète de bout en bout du notebook final (échantillon synthétique)
- [x] Finalisation du rapport et de la présentation (10 diapositives)

### Branche `Nouhou` (Données & Évaluation des biais)
- [x] Exploration reproductible des splits locaux et des thèmes (synthétiques lors de cette validation)
- [x] Nettoyage, déduplication et séparation `train` / `validation` / `test`
- [x] Vérification et rapport de l'équilibre des 4 classes
- [x] Analyse des erreurs, confusions et proxys de biais linguistiques

### Branche `Onambele` (Modélisation & Démonstrateur — `willyli65106-ai`)
- [x] Modèle de référence (TF-IDF + régression logistique)
- [x] Modèle neuronal (MLP à deux couches sur TF-IDF; sans modèle pré-entraîné)
- [x] Courbes d'apprentissage, matrice de confusion et tableau comparatif des métriques
- [x] Démonstrateur CLI dans `demo/`

## Critères de validation des Pull Requests vers `main`
1. Code exécutable sans erreur avec des chemins relatifs au dépôt.
2. Graine aléatoire fixée (`seed = 42`) pour la reproductibilité.
3. Aucune donnée privée, secret ou fichier temporaire volumineux versionné.
4. Résultats cohérents avec les 4 thèmes retenus sur MLSUM `fr`.

> **Limite de validation des livrables :** le réseau ne permettait pas d'acquérir MLSUM réel. Les tâches ont donc été exécutées sur un jeu synthétique de 7 000 titres (5 000 train, 1 000 validation, 1 000 test), signalé dans tous les manifests et rapports. Les livrables ne présentent pas les métriques synthétiques comme des résultats MLSUM; l'évaluation académique reste à refaire avec des données MLSUM autorisées.
