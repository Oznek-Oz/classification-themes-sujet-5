# Démonstrateur Streamlit

Depuis la racine du dépôt, installez les dépendances :

```bash
python -m pip install -r requirements.txt
```

Le modèle est généré localement et n'est pas inclus dans Git. S'il n'existe pas
encore, créez l'échantillon de démonstration et entraînez le classifieur :

```bash
python -m src.generate_sample_dataset
python src/explore_mlsum.py
python src/prepare_dataset.py
python src/train_models.py
```

Lancez ensuite l'interface web :

```bash
streamlit run demo/streamlit_app.py
```

Streamlit affiche l'adresse locale (habituellement `http://localhost:8501`)
dans le terminal et ouvre le navigateur. Entrez un titre, puis cliquez sur
**Classer le titre**.

L'échantillon fourni par défaut est synthétique et sert uniquement à valider le
fonctionnement technique. Les scores du prototype ne représentent pas ses
performances sur MLSUM réel. Les scores bruts du modèle ne sont pas calibrés;
vérifiez les prédictions par une personne.
