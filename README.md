# 🏦 Bank Marketing – Machine Learning

Application web interactive (Streamlit) qui analyse les campagnes marketing d'une banque et prédit
si un client va souscrire à un **dépôt bancaire à terme**.

Projet réalisé dans le cadre du TP *Streamlit et Machine Learning* (parcours Ingénierie de données / IA).
Jeu de données : [Bank Marketing – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(`bank-full.csv`, 45 211 clients, 17 variables).

## ✨ Fonctionnalités

| Page | Contenu |
|---|---|
| 🏠 Accueil | Présentation, chiffres clés, parcours conseillé |
| 🗂️ Données | Aperçu, dimensions, types de variables, statistiques, valeurs manquantes, filtre sur l'âge |
| 📊 Visualisation | Souscriptions, distribution de l'âge, taux par profession, solde selon la souscription |
| 🧠 Apprentissage | Régression logistique, arbre de décision, forêt aléatoire, hyperparamètre réglable, équilibrage des classes |
| 📈 Évaluation | Accuracy, Precision, Recall, F1-score, matrice de confusion, comparaison, validation croisée |
| 🎯 Prédiction | Formulaire client, classe prédite et probabilité de souscription, profils de test, historique |

## 🗂️ Structure du projet

```
TP_BankMarketing/
├── app.py                  # application complète (classes + pages)
├── data/
│   └── bank-full.csv       # à télécharger (voir ci-dessous)
├── .streamlit/
│   └── config.toml         # thème (blanc et bleu)
├── requirements.txt
└── README.md
```

## 🚀 Installation et lancement

```bash
# 1. Créer et activer un environnement virtuel
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer l'application
streamlit run app.py
```

Télécharger `bank-full.csv` depuis le lien UCI ci-dessus et le placer dans le dossier `data/`
(séparateur `;`). Un autre fichier CSV de même structure peut aussi être importé depuis
**⚙️ Paramètres** dans la barre latérale.

## 🧱 Architecture (programmation orientée objet)

- **`BankDataset`** : chargement (`load`), description (`describe`), préparation (`prepare`) et construction du préprocesseur.
- **`DataVisualizer`** : graphiques Plotly (`pie`, `histogram`, `bar`, `boxplot`).
- **`BankModel`** : `Pipeline` scikit-learn avec `train`, `predict`, `predict_proba`, `evaluate`, `matrice_confusion`, `cross_validate`.

## 🔬 Choix techniques

- **Variables** : `age`, `balance` (numériques) ; `job`, `marital`, `education`, `housing`, `loan` (catégorielles). Cible : `y` (yes = 1, no = 0).
- **Séparation** : 80 % entraînement / 20 % test, `random_state=42`, `stratify=y` (≈ 11,7 % de souscripteurs dans chaque ensemble).
- **Prétraitement** : `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` dans un `Pipeline`, ajustés uniquement sur l'entraînement (pas de fuite de données).
- **Déséquilibre des classes** (≈ 88 % de « Non ») : option `class_weight="balanced"`. L'Accuracy étant trompeuse, la comparaison des modèles s'appuie sur le **F1-score** et le **Recall**.
- **État** : `st.session_state` conserve les modèles entre les pages, `st.cache_resource` met les données en cache.

## 🎨 Design

Charte blanche et bleue ; **vert** pour les validations, **rouge** pour les erreurs et les alertes.

## 👤 Auteur

Réalisé par : Aïssata KONE – TP encadré par Dr Solemane COULIBALY.