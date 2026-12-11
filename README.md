# ZARA Customer Intelligence

Prototype Streamlit d'analyse de commentaires clients dans l'univers de la mode.

## Lancer localement
1. Installer Python 3.10+.
2. Ouvrir un terminal dans ce dossier.
3. Installer les dépendances :
   `pip install -r requirements.txt`
4. Lancer :
   `streamlit run app.py`

## Déployer publiquement
1. Créer un dépôt GitHub et y envoyer `app.py` et `requirements.txt`.
2. Ouvrir https://share.streamlit.io/
3. Connecter GitHub, choisir le dépôt et le fichier `app.py`.
4. Déployer l'application.

## Format CSV
Colonnes obligatoires : `review_text`, `rating`.
Colonnes facultatives : `product`, `category`, `country`, `language`, `date`, `review_id`.

## Important
- Les classes de sentiment sont dérivées de la note : 1-2 négatif, 3 neutre, 4-5 positif.
- Le modèle est un prototype TF-IDF + Logistic Regression.
- Des données synthétiques ne représentent pas les vrais clients de ZARA.
- Ce projet indépendant n'est ni officiel, ni affilié à ZARA.
- Ne téléversez pas de données personnelles ou confidentielles.
