"""
Bank Marketing - Machine Learning
TP Streamlit et Machine Learning : analyse et prédiction des souscriptions bancaires.

Architecture orientée objet (bonus) :
    BankDataset    -> chargement, description, préparation
    DataVisualizer -> graphiques Plotly
    BankModel      -> entraînement, prédiction, évaluation
"""

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.io as pio
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

# =====================================================================
# Palette et libellés
# =====================================================================
BLEU = "#1D4ED8"
BLEU_FONCE = "#1E3A8A"
BLEU_MOYEN = "#3B82F6"
BLEU_CLAIR = "#EFF6FF"
VERT = "#16A34A"
ROUGE = "#DC2626"

pio.templates.default = "plotly_white"
px.defaults.color_discrete_sequence = [BLEU, BLEU_MOYEN, "#93C5FD", BLEU_FONCE]

# Traduction pour l'AFFICHAGE uniquement (le modèle garde les valeurs d'origine)
LIBELLES = {
    "admin.": "Administratif", "blue-collar": "Ouvrier", "entrepreneur": "Entrepreneur",
    "housemaid": "Employé de maison", "management": "Cadre", "retired": "Retraité",
    "self-employed": "Indépendant", "services": "Services", "student": "Étudiant",
    "technician": "Technicien", "unemployed": "Sans emploi", "unknown": "Inconnu",
    "married": "Marié(e)", "single": "Célibataire", "divorced": "Divorcé(e) / veuf(ve)",
    "primary": "Primaire", "secondary": "Secondaire", "tertiary": "Supérieur",
    "yes": "Oui", "no": "Non",
}


def fr(valeur):
    return LIBELLES.get(valeur, valeur)


# =====================================================================
# Classe BankDataset
# =====================================================================
class BankDataset:
    """Chargement, description et préparation du jeu de données Bank Marketing."""

    VARIABLES_NUM = ["age", "balance"]
    VARIABLES_CAT = ["job", "marital", "education", "housing", "loan"]

    def __init__(self, source, sep=";"):
        self.__source = source
        self.__sep = sep
        self.__df = None

    def load(self):
        self.__df = pd.read_csv(self.__source, sep=self.__sep)
        return self.__df

    @property
    def df(self):
        """Accès en lecture seule aux données."""
        return self.__df

    def describe(self):
        return {
            "lignes": self.__df.shape[0],
            "colonnes": self.__df.shape[1],
            "statistiques": self.__df.describe(),
            "manquantes": self.__df.isnull().sum(),
            "taux": (self.__df["y"] == "yes").mean() * 100,
        }

    def prepare(self, test_size=0.2, random_state=42):
        X = self.__df[self.VARIABLES_NUM + self.VARIABLES_CAT]
        y = (self.__df["y"] == "yes").astype(int)
        return train_test_split(X, y, test_size=test_size,
                                random_state=random_state, stratify=y)

    def preprocesseur(self):
        return ColumnTransformer([
            ("num", StandardScaler(), self.VARIABLES_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             self.VARIABLES_CAT),
        ])


# =====================================================================
# Classe DataVisualizer
# =====================================================================
class DataVisualizer:
    """Création des graphiques Plotly du jeu de données."""

    COULEURS_Y = {"Non": BLEU_MOYEN, "Oui": VERT}

    def __init__(self, df):
        self.__df = df.copy()
        self.__df["Souscription"] = self.__df["y"].map(fr)
        self.__df["Profession"] = self.__df["job"].map(fr)

    def pie(self):
        fig = px.pie(self.__df, names="Souscription", hole=0.5,
                     color="Souscription", color_discrete_map=self.COULEURS_Y,
                     title="1. Distribution des souscriptions")
        fig.update_traces(textinfo="percent+label")
        return fig

    def histogram(self, nbins=30):
        fig = px.histogram(self.__df, x="age", nbins=nbins,
                           labels={"age": "Âge"},
                           title="2. Distribution de l'âge des clients")
        fig.update_layout(yaxis_title="Nombre de clients", bargap=0.05)
        return fig

    def bar(self):
        d = self.__df.copy()
        d["y_num"] = (d["y"] == "yes").astype(int)            # yes -> 1, no -> 0
        taux = (d.groupby("Profession")["y_num"].mean() * 100)
        taux = taux.sort_values(ascending=False).reset_index()
        fig = px.bar(taux, x="Profession", y="y_num",
                     text=taux["y_num"].round(1).astype(str) + " %",
                     labels={"y_num": "Taux de souscription (%)"},
                     title="3. Taux de souscription par profession")
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_tickangle=-35)
        return fig

    def boxplot(self, masquer_extremes=True):
        d = self.__df
        if masquer_extremes:
            bas, haut = d["balance"].quantile([0.01, 0.99])
            d = d[(d["balance"] >= bas) & (d["balance"] <= haut)]
        return px.box(d, x="Souscription", y="balance", color="Souscription",
                      color_discrete_map=self.COULEURS_Y,
                      category_orders={"Souscription": ["Non", "Oui"]},
                      labels={"balance": "Solde bancaire (€)"},
                      title="4. Solde bancaire selon la souscription")

    def resume_solde(self):
        r = self.__df.groupby("Souscription")["balance"].agg(["count", "mean", "median"])
        r.columns = ["Effectif", "Moyenne (€)", "Médiane (€)"]
        return r.round(1)


# =====================================================================
# Classe BankModel
# =====================================================================
class BankModel:
    """Un modèle complet : prétraitement + classifieur, avec entraînement et évaluation."""

    def __init__(self, algo, hyperparametre, preprocesseur, equilibrer=False):
        self.__algo = algo
        self.__equilibrer = equilibrer
        poids = "balanced" if equilibrer else None

        if algo == "Logistic Regression":
            classifieur = LogisticRegression(C=hyperparametre, max_iter=1000,
                                             class_weight=poids)
        elif algo == "Decision Tree":
            classifieur = DecisionTreeClassifier(max_depth=hyperparametre,
                                                 random_state=42, class_weight=poids)
        else:
            classifieur = RandomForestClassifier(n_estimators=hyperparametre,
                                                 random_state=42, n_jobs=-1,
                                                 class_weight=poids)

        self.__pipeline = Pipeline([
            ("preprocessing", clone(preprocesseur)),
            ("classifier", classifieur),
        ])

    @property
    def nom(self):
        return f"{self.__algo} (équilibré)" if self.__equilibrer else self.__algo

    def train(self, X_train, y_train):
        self.__pipeline.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self.__pipeline.predict(X)

    def predict_proba(self, X):
        """Probabilité de souscription (classe 1)."""
        return self.__pipeline.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
        }

    def matrice_confusion(self, X_test, y_test):
        return confusion_matrix(y_test, self.predict(X_test), labels=[0, 1])

    def cross_validate(self, X, y, cv=5):
        """F1-score en validation croisée stratifiée (copie non entraînée du pipeline)."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        return cross_val_score(clone(self.__pipeline), X, y, cv=skf, scoring="f1")


# =====================================================================
# Style (CSS) et composants visuels
# =====================================================================
def appliquer_style():
    st.markdown(f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1250px; }}
h1, h2, h3 {{ color: {BLEU_FONCE}; }}
/* ---------- Barre latérale ---------- */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {BLEU_FONCE} 0%, {BLEU} 100%); border-right: none;
}}
[data-testid="stSidebarCollapseButton"] svg {{ color: #FFFFFF; }}
.brand {{
    display: flex; align-items: center; gap: .75rem; background: #FFFFFF;
    border-radius: 14px; padding: .7rem .9rem; margin-bottom: 1.1rem;
}}
.brand .logo {{
    width: 42px; height: 42px; border-radius: 50%; background: {BLEU_CLAIR};
    display: flex; align-items: center; justify-content: center; font-size: 1.4rem;
}}
.brand span {{ color: {BLEU_FONCE}; font-weight: 800; font-size: 1.25rem; }}
.dash {{ color: #FFFFFF; font-weight: 700; font-size: 1.05rem; margin: .2rem 0 .4rem .5rem; }}
.ligne {{ border-top: 1px solid rgba(255,255,255,.35); margin: .3rem 0 .9rem 0; }}
[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: .3rem; }}
[data-testid="stSidebar"] div[role="radiogroup"] label {{
    width: 100%; padding: .6rem .85rem; border-radius: 10px; cursor: pointer;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{ display: none; }}
[data-testid="stSidebar"] div[role="radiogroup"] label p {{
    color: #FFFFFF !important; font-weight: 600; font-size: 1.02rem;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: rgba(255,255,255,.14); }}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: rgba(255,255,255,.28);
}}
[data-testid="stSidebar"] [data-testid="stExpander"] {{
    background: #FFFFFF; border-radius: 12px; border: none;
}}
[data-testid="stSidebar"] .stButton > button {{
    background: transparent; color: #FFFFFF; border: 1px solid rgba(255,255,255,.55);
    width: 100%; text-align: left;
}}
[data-testid="stSidebar"] .stButton > button:hover {{ background: rgba(255,255,255,.18); }}
div[data-testid="stMetric"] {{
    background: #FFFFFF; border: 1px solid #DBEAFE; border-left: 6px solid {BLEU};
    border-radius: 14px; padding: 14px 18px; box-shadow: 0 2px 10px rgba(30,64,175,.08);
}}
div[data-testid="stMetricValue"] {{ color: {BLEU_FONCE}; }}
.stButton > button, .stFormSubmitButton > button {{ border-radius: 10px; font-weight: 600; }}
.hero {{
    background: linear-gradient(135deg, {BLEU_FONCE} 0%, {BLEU} 60%, {BLEU_MOYEN} 100%);
    padding: 2.2rem 2rem; border-radius: 18px; margin-bottom: 1.5rem;
    box-shadow: 0 6px 20px rgba(29,78,216,.25);
}}
.hero h1 {{ color: #FFFFFF !important; margin: 0; font-size: 2.4rem; }}
.hero p {{ color: #DBEAFE !important; margin: .4rem 0 0 0; font-size: 1.1rem; }}
.etape {{
    background: #FFFFFF; border: 1px solid #DBEAFE; border-top: 4px solid {BLEU};
    border-radius: 12px; padding: 14px 16px; height: 100%;
}}
.etape b {{ color: {BLEU_FONCE}; }}
.carte {{ border-radius: 16px; padding: 1.4rem 1.6rem; margin: 1rem 0; }}
.carte .titre {{ font-size: 1.8rem; font-weight: 700; }}
.carte .proba {{ margin: .4rem 0 .8rem 0; color: #334155; font-size: 1.05rem; }}
.carte .barre {{ background: #E2E8F0; border-radius: 999px; height: 12px; overflow: hidden; }}
.carte .barre div {{ height: 100%; border-radius: 999px; }}
</style>
""", unsafe_allow_html=True)


def carte_resultat(souscrit, proba):
    """Vert pour une souscription prévue, bleu sinon (le rouge est réservé aux erreurs)."""
    if souscrit:
        couleur, fond, titre = VERT, "#F0FDF4", "✅ Souscription : Oui"
    else:
        couleur, fond, titre = BLEU, BLEU_CLAIR, "Souscription : Non"
    st.markdown(
        f'<div class="carte" style="background:{fond}; border:2px solid {couleur};">'
        f'<div class="titre" style="color:{couleur};">{titre}</div>'
        f'<div class="proba">Probabilité estimée de souscription : <b>{proba * 100:.1f} %</b></div>'
        f'<div class="barre"><div style="width:{proba * 100:.1f}%; background:{couleur};"></div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# =====================================================================
# Configuration, menu et données
# =====================================================================
st.set_page_config(page_title="Bank Marketing - Machine Learning",
                   page_icon="🏦", layout="wide")
appliquer_style()

ICONES = {
    "Accueil": "🏠 Accueil", "Données": "🗂️ Données", "Visualisation": "📊 Visualisation",
    "Apprentissage": "🧠 Apprentissage", "Évaluation": "📈 Évaluation",
    "Prédiction": "🎯 Prédiction",
}

st.sidebar.markdown(
    '<div class="brand"><div class="logo">🏦</div><span>Bank Marketing</span></div>'
    '<div class="dash">☰ &nbsp;Dashboard</div><div class="ligne"></div>',
    unsafe_allow_html=True,
)
page = st.sidebar.radio("Menu principal", list(ICONES), format_func=ICONES.get,
                        label_visibility="collapsed")
st.sidebar.markdown('<div class="ligne"></div>', unsafe_allow_html=True)
with st.sidebar.expander("⚙️ Paramètres"):
    fichier_importe = st.file_uploader("Importer un fichier CSV", type="csv")
if st.sidebar.button("🔄 Réinitialiser les modèles"):
    st.session_state["modeles"] = {}
    st.session_state["historique"] = []
    st.rerun()


@st.cache_resource
def charger_dataset(source):
    dataset = BankDataset(source)
    dataset.load()
    return dataset


source_csv = fichier_importe if fichier_importe is not None else "data/bank-full.csv"
try:
    dataset = charger_dataset(source_csv)
except FileNotFoundError:
    st.error("Fichier introuvable : placez **bank-full.csv** dans le dossier `data/` "
             "ou importez-le depuis la barre latérale.")
    st.stop()
except Exception as erreur:
    st.error(f"Impossible de lire le fichier : {erreur}")
    st.stop()
df = dataset.df

# Prétraitement (Exercice 4) : séparation reproductible et préprocesseur
X_train, X_test, y_train, y_test = dataset.prepare()
preprocesseur = dataset.preprocesseur()

# Mémoire des modèles entraînés (conservée entre les pages)
if "modeles" not in st.session_state:
    st.session_state["modeles"] = {}
if "historique" not in st.session_state:
    st.session_state["historique"] = []

# Si la source de données change, on efface les anciens modèles
source = fichier_importe.name if fichier_importe is not None else "bank-full.csv"
if st.session_state.get("source") != source:
    st.session_state["source"] = source
    st.session_state["modeles"] = {}
    st.session_state["historique"] = []


# =====================================================================
# Pages
# =====================================================================
if page == "Accueil":
    st.markdown(
        '<div class="hero"><h1>🏦 Bank Marketing</h1>'
        '<p>Machine Learning Dashboard : analyser les campagnes marketing et prédire '
        'la souscription à un dépôt bancaire à terme.</p></div>',
        unsafe_allow_html=True,
    )
    st.header("Bienvenue")
    st.write("Application d'analyse et de prédiction des souscriptions bancaires.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Clients", f"{len(df):,}".replace(",", " "))
    col2.metric("Variables retenues", 8)
    col3.metric("Modèles entraînés", len(st.session_state["modeles"]))

    st.subheader("Parcours conseillé")
    etapes = [
        ("1. Données", "Explorer le jeu de données et filtrer par âge."),
        ("2. Visualisation", "Observer souscriptions, âges, professions et soldes."),
        ("3. Apprentissage", "Choisir un modèle, régler son hyperparamètre, l'entraîner."),
        ("4. Évaluation", "Comparer les modèles sur le même jeu de test."),
        ("5. Prédiction", "Estimer la souscription d'un nouveau client."),
    ]
    for colonne, (titre, texte) in zip(st.columns(5), etapes):
        colonne.markdown(f'<div class="etape"><b>{titre}</b><br>{texte}</div>',
                         unsafe_allow_html=True)

elif page == "Données":
    st.header("🗂️ Données")
    infos = dataset.describe()

    st.subheader("Les 10 premières observations")
    st.dataframe(df.head(10))

    col1, col2, col3 = st.columns(3)
    col1.metric("Nombre de lignes", infos["lignes"])
    col2.metric("Nombre de colonnes", infos["colonnes"])
    col3.metric("Taux de souscription", f"{infos['taux']:.2f} %")

    st.subheader("Types de variables")
    num = df.select_dtypes(include="number").columns.tolist()
    cat = df.select_dtypes(exclude="number").columns.tolist()
    g, d = st.columns(2)
    g.markdown(f"**Numériques ({len(num)})** : " + ", ".join(num))
    d.markdown(f"**Catégorielles ({len(cat)})** : " + ", ".join(cat))

    st.subheader("Statistiques descriptives")
    st.dataframe(infos["statistiques"])

    st.subheader("Valeurs manquantes")
    manquantes = infos["manquantes"]
    if manquantes.sum() == 0:
        st.success("Aucune valeur manquante (NaN) dans le jeu de données.")
    else:
        st.error(f"{int(manquantes.sum())} valeurs manquantes détectées.")
    st.dataframe(manquantes.rename("Valeurs manquantes"))
    inconnues = (df[cat] == "unknown").sum()
    st.caption("Valeurs « unknown » (manquantes déguisées) : " +
               ", ".join(f"{c} = {n}" for c, n in inconnues.items() if n > 0))

    st.subheader("Filtre sur l'âge")
    age_min, age_max = st.slider("Tranche d'âge", int(df["age"].min()),
                                 int(df["age"].max()), (25, 60))
    df_filtre = df[(df["age"] >= age_min) & (df["age"] <= age_max)]
    c1, c2 = st.columns(2)
    c1.metric("Clients dans la tranche", len(df_filtre))
    c2.metric("Taux de souscription", f"{(df_filtre['y'] == 'yes').mean() * 100:.2f} %")
    st.dataframe(df_filtre)

elif page == "Visualisation":
    st.header("📊 Visualisation")
    viz = DataVisualizer(df)

    col_gauche, col_droite = st.columns(2)
    with col_gauche:
        st.plotly_chart(viz.pie())
        part = df["y"].value_counts(normalize=True) * 100
        st.caption(f"Classe majoritaire : **{fr(part.idxmax())}** ({part.max():.1f} %).")
    with col_droite:
        nbins = st.slider("Nombre d'intervalles", 10, 80, 30)
        st.plotly_chart(viz.histogram(nbins))

    col_gauche, col_droite = st.columns(2)
    with col_gauche:
        st.plotly_chart(viz.bar())
    with col_droite:
        masquer = st.checkbox("Masquer les valeurs extrêmes", value=True)
        st.plotly_chart(viz.boxplot(masquer))
    st.markdown("**Solde bancaire selon la souscription (toutes les données)**")
    st.dataframe(viz.resume_solde())

elif page == "Apprentissage":
    st.header("🧠 Apprentissage")

    st.subheader("Préparation des données")
    col1, col2, col3 = st.columns(3)
    col1.metric("Données d'entraînement", len(X_train))
    col2.metric("Données de test", len(X_test))
    col3.metric("Souscripteurs train / test",
                f"{y_train.mean() * 100:.1f} % / {y_test.mean() * 100:.1f} %")

    with st.expander("Voir les données après prétraitement"):
        preprocesseur.fit(X_train)                       # ajusté sur le train seulement
        apercu = preprocesseur.transform(X_train.head(5))
        colonnes = preprocesseur.get_feature_names_out()
        st.write(f"{len(colonnes)} colonnes après encodage :")
        st.dataframe(pd.DataFrame(apercu, columns=colonnes))

    st.subheader("Configuration de l'apprentissage")
    algo = st.selectbox("Algorithme",
                        ["Logistic Regression", "Decision Tree", "Random Forest"])
    equilibrer = st.checkbox("Équilibrer les classes (class_weight='balanced')")

    if algo == "Logistic Regression":
        hp = st.select_slider("Paramètre de régularisation C",
                              options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    elif algo == "Decision Tree":
        hp = st.slider("Profondeur maximale (max_depth)", 1, 30, 5)
    else:
        hp = st.slider("Nombre d'arbres (n_estimators)", 10, 300, 100, step=10)

    if st.button("Entraîner le modèle", type="primary"):
        modele = BankModel(algo, hp, preprocesseur, equilibrer)
        with st.spinner(f"Entraînement de {modele.nom} en cours..."):
            modele.train(X_train, y_train)
        st.session_state["modeles"][modele.nom] = modele
        st.success(f"{modele.nom} entraîné avec succès !")

    if st.button("Entraîner les 6 versions d'un coup (valeurs par défaut)"):
        defauts = {"Logistic Regression": 1.0, "Decision Tree": 5, "Random Forest": 100}
        with st.spinner("Entraînement des 6 modèles en cours..."):
            for nom_algo, valeur in defauts.items():
                for eq in (False, True):
                    m = BankModel(nom_algo, valeur, preprocesseur, eq).train(X_train, y_train)
                    st.session_state["modeles"][m.nom] = m
        st.success("Les 6 modèles sont entraînés !")

    if st.session_state["modeles"]:
        st.subheader("Modèles entraînés")
        for nom in st.session_state["modeles"]:
            st.write(f"✅ {nom}")

elif page == "Évaluation":
    st.header("📈 Évaluation")
    modeles = st.session_state["modeles"]

    if not modeles:
        st.info("Aucun modèle entraîné. Rendez-vous dans la page Apprentissage.")
    else:
        resultats = []
        for nom, modele in modeles.items():
            resultats.append({"Modèle": nom, **modele.evaluate(X_test, y_test)})
        tableau = pd.DataFrame(resultats).set_index("Modèle")

        st.subheader("Métriques sur les données de test")
        st.dataframe(tableau.round(3))

        meilleur = tableau["F1-score"].idxmax()
        st.success(f"Meilleur F1-score : **{meilleur}** ({tableau['F1-score'].max():.3f}) · "
                   f"Meilleure Accuracy : **{tableau['Accuracy'].idxmax()}** "
                   f"({tableau['Accuracy'].max():.3f})")
        for nom in tableau.index[tableau["Recall"] == 0]:
            st.error(f"⚠️ {nom} ne détecte aucun souscripteur (Recall = 0) : "
                     "son Accuracy est trompeuse.")

        st.subheader("Matrice de confusion")
        choix = st.selectbox("Modèle à analyser", list(modeles))
        cm = modeles[choix].matrice_confusion(X_test, y_test)
        fig_cm = px.imshow(
            cm, text_auto=True, x=["Non", "Oui"], y=["Non", "Oui"],
            labels={"x": "Classe prédite", "y": "Classe réelle", "color": "Effectif"},
            color_continuous_scale="Blues",
        )
        fig_cm.update_traces(textfont_size=22)
        st.plotly_chart(fig_cm)
        vn, fp, fn, vp = cm.ravel()
        c = st.columns(4)
        c[0].metric("Vrais négatifs", vn)
        c[1].metric("Faux positifs", fp)
        c[2].metric("Faux négatifs", fn)
        c[3].metric("Vrais positifs", vp)

        st.subheader("Comparaison des modèles")
        tableau_long = tableau.reset_index().melt(
            id_vars="Modèle", var_name="Métrique", value_name="Score")
        fig_comp = px.bar(tableau_long, x="Modèle", y="Score", color="Métrique",
                          barmode="group", range_y=[0, 1],
                          color_discrete_sequence=[BLEU_FONCE, BLEU, BLEU_MOYEN, "#93C5FD"])
        st.plotly_chart(fig_comp)

        st.subheader("Validation croisée (complément)")
        st.caption("F1-score moyen sur 5 plis stratifiés du jeu d'entraînement.")
        if st.button("Lancer la validation croisée"):
            lignes = []
            with st.spinner("Validation croisée en cours..."):
                for nom, modele in modeles.items():
                    scores = modele.cross_validate(X_train, y_train)
                    lignes.append({"Modèle": nom, "F1 moyen": round(scores.mean(), 3),
                                   "Écart-type": round(scores.std(), 3)})
            st.dataframe(pd.DataFrame(lignes).set_index("Modèle"))

else:
    st.header("🎯 Prédiction bancaire")
    modeles = st.session_state["modeles"]

    PROFILS = {
        "Étudiant, 23 ans": dict(age=23, job="student", marital="single",
                                 education="tertiary", balance=1500, housing="no", loan="no"),
        "Ouvrier endetté, 40 ans": dict(age=40, job="blue-collar", marital="married",
                                        education="secondary", balance=150,
                                        housing="yes", loan="yes"),
        "Retraité, 68 ans": dict(age=68, job="retired", marital="married",
                                 education="secondary", balance=6000,
                                 housing="no", loan="no"),
    }
    DEFAUT = dict(age=35, job="technician", marital="married", education="tertiary",
                  balance=2500, housing="no", loan="no")

    def appliquer_profil(profil):
        for cle, valeur in profil.items():
            st.session_state[f"f_{cle}"] = valeur

    if not modeles:
        st.info("Aucun modèle entraîné. Rendez-vous dans la page Apprentissage.")
    else:
        for cle, valeur in DEFAUT.items():
            st.session_state.setdefault(f"f_{cle}", valeur)

        nom_modele = st.selectbox("Modèle utilisé", list(modeles))

        st.markdown("**Profils de test**")
        for colonne, (libelle, profil) in zip(st.columns(len(PROFILS)), PROFILS.items()):
            colonne.button(libelle, on_click=appliquer_profil, args=(profil,))

        jobs = sorted(df["job"].unique())
        statuts = sorted(df["marital"].unique())
        etudes = sorted(df["education"].unique())

        with st.form("formulaire_client"):
            col1, col2 = st.columns(2)
            col1.number_input("Âge", min_value=18, max_value=100, key="f_age")
            col2.selectbox("Profession", jobs, format_func=fr, key="f_job")
            col1.selectbox("Situation matrimoniale", statuts, format_func=fr, key="f_marital")
            col2.selectbox("Niveau d'études", etudes, format_func=fr, key="f_education")
            col1.number_input("Solde bancaire (€)", step=100, key="f_balance")
            col2.selectbox("Crédit immobilier", ["no", "yes"], format_func=fr, key="f_housing")
            col1.selectbox("Prêt personnel", ["no", "yes"], format_func=fr, key="f_loan")
            valider = st.form_submit_button("Prédire la souscription", type="primary")

        if valider:
            # Un DataFrame d'une ligne avec les mêmes colonnes que l'entraînement
            client = pd.DataFrame([{
                "age": st.session_state["f_age"], "balance": st.session_state["f_balance"],
                "job": st.session_state["f_job"], "marital": st.session_state["f_marital"],
                "education": st.session_state["f_education"],
                "housing": st.session_state["f_housing"], "loan": st.session_state["f_loan"],
            }])
            modele = modeles[nom_modele]
            classe = int(modele.predict(client)[0])
            proba = float(modele.predict_proba(client)[0])
            carte_resultat(classe == 1, proba)

            st.session_state["historique"].append({
                "Modèle": nom_modele, "Âge": client.at[0, "age"],
                "Profession": fr(client.at[0, "job"]), "Situation": fr(client.at[0, "marital"]),
                "Études": fr(client.at[0, "education"]), "Solde (€)": client.at[0, "balance"],
                "Crédit immo.": fr(client.at[0, "housing"]),
                "Prêt perso.": fr(client.at[0, "loan"]),
                "Prédiction": "Oui" if classe == 1 else "Non",
                "Probabilité": f"{proba * 100:.1f} %",
            })

        if st.session_state["historique"]:
            st.subheader("Historique des prédictions")
            st.dataframe(pd.DataFrame(st.session_state["historique"]))
            if st.button("Effacer l'historique"):
                st.session_state["historique"] = []
                st.rerun()