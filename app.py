
import re
import html
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ------------------------------------------------------------
# ZARA CUSTOMER INTELLIGENCE
# Independent educational prototype — not an official ZARA app.
# ------------------------------------------------------------

st.set_page_config(
    page_title="ZARA | Customer Intelligence",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f7f7f5; color: #151515; }
header[data-testid="stHeader"] { background: rgba(247,247,245,.9); }
.block-container { padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1450px; }
[data-testid="stSidebar"] { background: #111111; }
[data-testid="stSidebar"] * { color: #f4f4f1 !important; }
.brand { font-family: 'Playfair Display', serif; font-size: 2.4rem; letter-spacing: .16em; font-weight: 600; }
.brand-sub { font-size: .68rem; letter-spacing: .23em; color: #777; margin-top: -.35rem; }
.eyebrow { letter-spacing: .18em; font-size: .68rem; color: #777; font-weight: 700; }
.hero { background:#111; color:#fff; padding:2rem 2.2rem; border-radius:3px; margin: .5rem 0 1.5rem 0; }
.hero h1 { color:#fff; font-family:'Playfair Display',serif; font-size:2.2rem; font-weight:500; margin:0; }
.hero p { color:#c9c9c5; margin:.55rem 0 0 0; }
.metric { background:#fff; border:1px solid #e6e6e2; padding:1.1rem 1.2rem; min-height:112px; }
.metric-label { color:#777; font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; }
.metric-value { font-family:'Playfair Display',serif; font-size:2rem; color:#111; margin-top:.25rem; }
.section-title { font-family:'Playfair Display',serif; font-size:1.45rem; margin:1.2rem 0 .8rem; }
.small-note { color:#777; font-size:.78rem; }
div.stButton > button { background:#111; color:#fff; border:1px solid #111; border-radius:0; }
div.stButton > button:hover { background:#444; color:#fff; border-color:#444; }
[data-testid="stFileUploader"] { background:#fff; padding:1rem; border:1px dashed #aaa; }
</style>
""", unsafe_allow_html=True)

def clean_text(value):
    value = html.unescape(str(value))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()

def prepare_data(df):
    required = {"review_text", "rating"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Colonnes obligatoires manquantes : " + ", ".join(sorted(missing)))
    data = df.copy()
    data["review_text"] = data["review_text"].fillna("").astype(str)
    data["clean_text"] = data["review_text"].map(clean_text)
    data["rating"] = pd.to_numeric(data["rating"], errors="coerce")
    data = data.dropna(subset=["rating"])
    data = data[data["rating"].between(1, 5)]
    data = data[data["clean_text"].str.len() > 0]
    data["sentiment"] = np.select(
        [data["rating"] <= 2, data["rating"] == 3, data["rating"] >= 4],
        ["Négatif", "Neutre", "Positif"],
        default="Neutre"
    )
    if "category" not in data.columns:
        data["category"] = "Non précisée"
    if "product" not in data.columns:
        data["product"] = "Non précisé"
    if "country" not in data.columns:
        data["country"] = "Non précisé"
    if "language" not in data.columns:
        data["language"] = "Non précisée"
    return data.reset_index(drop=True)

def train_model(data):
    counts = data["sentiment"].value_counts()
    if len(data) < 8 or counts.min() < 2:
        raise ValueError("Il faut au moins 8 avis et au moins 2 exemples par classe de sentiment.")
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"], data["sentiment"],
        test_size=0.25, random_state=42, stratify=data["sentiment"]
    )
    model = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=12000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1, max_features=12000, sublinear_tf=True))
        ])),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "report": classification_report(y_test, pred, zero_division=0)
    }
    return model, metrics

def metric_card(label, value):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown('<div class="brand">ZARA</div><div style="letter-spacing:.2em;font-size:.65rem;color:#aaa;">CUSTOMER INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("NAVIGATION", [
        "Overview", "Sentiment Analysis", "Product Intelligence",
        "AI Review Analyzer", "Data & Export"
    ])
    st.markdown("---")
    st.caption("INDEPENDENT PROJECT PROTOTYPE")
    st.caption("Not affiliated with or endorsed by ZARA.")

# Header
st.markdown('<div class="eyebrow">CUSTOMER EXPERIENCE • ANALYTICS PLATFORM</div>', unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Understand every customer voice.</h1><p>Transform fashion customer feedback into actionable insights.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    uploaded = st.file_uploader("IMPORTER LES AVIS (CSV)", type=["csv"])

if uploaded is None:
    st.info("Importez un fichier CSV pour démarrer. Le fichier doit contenir au minimum les colonnes `review_text` et `rating`.")
    st.markdown("**Format conseillé :** `review_id`, `product`, `category`, `rating`, `review_text`, `date`, `source`, `language`, `country`.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
    data = prepare_data(raw)
except Exception as e:
    st.error(f"Impossible de préparer le fichier : {e}")
    st.stop()

if data.empty:
    st.error("Aucun avis exploitable après nettoyage.")
    st.stop()

# Model is trained only when enough examples exist
model = None
metrics = None
try:
    model, metrics = train_model(data)
except Exception as e:
    st.warning(f"Analyse descriptive disponible, mais entraînement IA impossible : {e}")

# Main pages
if page == "Overview":
    st.markdown('<div class="section-title">Customer overview</div>', unsafe_allow_html=True)
    total = len(data)
    positive = (data.sentiment == "Positif").mean() * 100
    negative = (data.sentiment == "Négatif").mean() * 100
    avg_rating = data.rating.mean()
    cols = st.columns(4)
    with cols[0]: metric_card("Total reviews", f"{total:,}")
    with cols[1]: metric_card("Positive feedback", f"{positive:.1f}%")
    with cols[2]: metric_card("Negative feedback", f"{negative:.1f}%")
    with cols[3]: metric_card("Average rating", f"{avg_rating:.2f}/5")
    st.markdown('<div class="section-title">Sentiment distribution</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 1])
    counts = data["sentiment"].value_counts().reindex(["Positif", "Neutre", "Négatif"], fill_value=0).reset_index()
    counts.columns = ["Sentiment", "Nombre d'avis"]
    with c1:
        fig = px.pie(counts, names="Sentiment", values="Nombre d'avis", hole=.62)
        fig.update_layout(margin=dict(t=20,b=20,l=10,r=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        by_cat = data.groupby("category", as_index=False)["rating"].mean().sort_values("rating", ascending=True)
        fig2 = px.bar(by_cat, x="rating", y="category", orientation="h", range_x=[0,5], title="Average rating by category")
        fig2.update_layout(margin=dict(t=50,b=20,l=10,r=10), xaxis_title="Average rating", yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True)
    if metrics:
        st.caption(f"Baseline model evaluation on held-out data — Accuracy: {metrics['accuracy']:.2f} | Macro F1: {metrics['f1']:.2f}")
    st.markdown('<div class="small-note">Les étiquettes de sentiment sont déduites des notes : 1–2 négatif, 3 neutre, 4–5 positif.</div>', unsafe_allow_html=True)

elif page == "Sentiment Analysis":
    st.markdown('<div class="section-title">Sentiment analysis</div>', unsafe_allow_html=True)
    summary = data.groupby("sentiment").size().reset_index(name="Reviews")
    fig = px.bar(summary, x="sentiment", y="Reviews", color="sentiment", title="Customer sentiment overview")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data[["review_text", "rating", "sentiment", "category", "country"]], use_container_width=True, hide_index=True)

elif page == "Product Intelligence":
    st.markdown('<div class="section-title">Product intelligence</div>', unsafe_allow_html=True)
    cats = data.groupby("category").agg(
        reviews=("review_text", "count"),
        average_rating=("rating", "mean"),
        negative_share=("sentiment", lambda s: (s == "Négatif").mean() * 100)
    ).reset_index().sort_values("reviews", ascending=False)
    st.dataframe(cats.style.format({"average_rating":"{:.2f}", "negative_share":"{:.1f}%"}), use_container_width=True, hide_index=True)
    fig = px.scatter(cats, x="average_rating", y="negative_share", size="reviews", hover_name="category",
                     title="Category satisfaction map", labels={"average_rating":"Average rating", "negative_share":"Negative reviews (%)"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Les catégories avec une note faible et une part négative élevée méritent une analyse prioritaire.")

elif page == "AI Review Analyzer":
    st.markdown('<div class="section-title">AI review analyzer</div>', unsafe_allow_html=True)
    st.write("Entrez un commentaire pour obtenir une estimation du sentiment.")
    review = st.text_area("Customer review", placeholder="Example: The quality is good, but the size is too small...", height=130)
    if st.button("ANALYZE REVIEW", use_container_width=False):
        if not review.strip():
            st.warning("Veuillez saisir un commentaire.")
        elif model is None:
            st.error("Le modèle n'a pas pu être entraîné. Importez davantage d'avis équilibrés.")
        else:
            prediction = model.predict([clean_text(review)])[0]
            probabilities = model.predict_proba([clean_text(review)])[0]
            classes = model.named_steps["classifier"].classes_
            st.success(f"Sentiment estimé : {prediction}")
            prob_df = pd.DataFrame({"Sentiment": classes, "Probability": probabilities})
            fig = px.bar(prob_df, x="Sentiment", y="Probability", range_y=[0,1], title="Model confidence scores")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Cette prédiction est indicative et dépend de la qualité et de la représentativité des avis utilisés pour entraîner le modèle.")

elif page == "Data & Export":
    st.markdown('<div class="section-title">Data management & export</div>', unsafe_allow_html=True)
    st.write(f"{len(data)} avis exploitables sur {len(raw)} lignes importées.")
    st.dataframe(data, use_container_width=True, hide_index=True)
    csv = data.to_csv(index=False).encode("utf-8-sig")
    st.download_button("DOWNLOAD ANALYZED DATA (CSV)", data=csv, file_name="zara_customer_intelligence_results.csv", mime="text/csv")
    if metrics:
        st.markdown("**Baseline model evaluation**")
        st.code(metrics["report"])

st.markdown("---")
st.markdown('<div class="small-note">ZARA Customer Intelligence • Academic / portfolio prototype • Not an official ZARA product. Synthetic or user-provided data only.</div>', unsafe_allow_html=True)
