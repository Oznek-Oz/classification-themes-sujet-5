# Checklist des livrables et revue — Sujet 5

## Suivi par branche

### Branche `Tchikaya` (Coordination & Intégration)
- [x] Synchronisation avec `main` et mise à jour du `README.md` (MLSUM `fr`, 4 thèmes, références)
- [x] Règles du corpus et de validation (`data/CORPUS_RULES.md`)
- [x] Fichier de dépendances (`requirements.txt`)
- [x] Squelette du notebook principal (`notebooks/00_pipeline_principal.ipynb`)
- [x] Squelette du rapport (`report/rapport_sujet5.md`) et de la présentation (`presentation/plan_presentation.md`)
- [ ] Intégration finale des contributions de `Nouhou` et `Onambele`
- [ ] Exécution complète de bout en bout du notebook final
- [ ] Finalisation du rapport (8 à 12 pages) et des slides (8 à 10 min)

### Branche `Nouhou` (Données & Évaluation des biais)
- [ ] Exploration de `reciTAL/mlsum` (`fr`) et identification des 4 thèmes les plus récurrents
- [ ] Nettoyage, déduplication et séparation `train` / `validation` / `test`
- [ ] Vérification de l'équilibre des 4 classes
- [ ] Analyse des erreurs, confusions et biais linguistiques sur les prédictions

### Branche `Onambele` (Modélisation & Démonstrateur — `willyli65106-ai`)
- [ ] Modèle de référence (TF-IDF + classificateur simple)
- [ ] Modèle Deep Learning (embeddings / modèle pré-entraîné multilingue ou français)
- [ ] Courbes d'apprentissage, matrice de confusion et tableau comparatif des métriques
- [ ] Démonstrateur interactif dans `demo/`

## Critères de validation des Pull Requests vers `main`
1. Code exécutable sans erreur avec des chemins relatifs au dépôt.
2. Graine aléatoire fixée (`seed = 42`) pour la reproductibilité.
3. Aucune donnée privée, secret ou fichier temporaire volumineux versionné.
4. Résultats cohérents avec les 4 thèmes retenus sur MLSUM `fr`.
