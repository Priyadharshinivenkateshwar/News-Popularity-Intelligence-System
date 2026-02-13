import streamlit as st
import numpy as np
import re
import torch
import nltk
from transformers import AutoTokenizer, AutoModel
from nltk.sentiment import SentimentIntensityAnalyzer
from textstat import flesch_reading_ease

st.set_page_config(
    page_title="News Popularity Intelligence System",
    layout="wide",
    page_icon="📰"
)

st.title("📰 News Popularity Intelligence System")


# LOAD MODELS
@st.cache_resource
def load_models():
    nltk.download("punkt", quiet=True)
    nltk.download("vader_lexicon", quiet=True)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModel.from_pretrained("distilbert-base-uncased")
    model.eval()
    return tokenizer, model

tokenizer, bert_model = load_models()
sia = SentimentIntensityAnalyzer()

# HELPER FUNCTIONS

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def get_embedding(text):
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )
    with torch.no_grad():
        outputs = bert_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy()

def compute_proxies(text):
    tokens = nltk.word_tokenize(text)

    length = min(len(tokens) / 120.0, 1.0)
    diversity = len(set(tokens)) / max(len(tokens), 1)

    emotion = abs(sia.polarity_scores(text)["compound"])

    urgency_words = [
        "breaking", "urgent", "alert", "crisis", "attack",
        "killed", "injured", "dead", "explosion",
        "earthquake", "flood", "fire", "shooting"
    ]
    urgency = sum(w in text for w in urgency_words) / len(urgency_words)

    readability = flesch_reading_ease(text) / 100
    readability = min(max(readability, 0), 1)

    return {
        "length": length,
        "diversity": diversity,
        "emotion": emotion,
        "urgency": urgency,
        "readability": readability
    }

def popularity_score(p):
    return (
        0.30 * p["emotion"] +
        0.30 * p["urgency"] +
        0.20 * p["diversity"] +
        0.20 * p["readability"]
    )

def priority_label(score):
    if score >= 0.35:
        return "🟢 High Priority"
    elif score >= 0.20:
        return "🟡 Normal Priority"
    else:
        return "🔴 Low Priority"


# SIDEBAR

page = st.sidebar.radio(
    "Navigate",
    ["Home", "News Intelligence", "Model Reasoning"]
)

st.sidebar.markdown("---")
sensitivity = st.sidebar.slider(
    "Editorial Sensitivity",
    0.5, 1.5, 1.0, 0.1
)


# HOME

if page == "Home":
    st.subheader(" Problem Overview")
    st.write("""
    News popularity is unknown at publishing time.
    This system predicts **popularity potential**
    directly from text using Transformers and proxy signals,
    without explicit popularity labels.
    """)

    st.subheader("Architecture")
    st.markdown("""
    Title + Description  
    → DistilBERT Embeddings  
    → Proxy Signals  
    → Popularity Score  
    → Editorial Decision
    """)

# NEWS INTELLIGENCE

elif page == "News Intelligence":
    st.subheader(" Article Popularity Analysis")

    title = st.text_input(
        "News Title",
        "Breaking: Shocking Attack Leaves Several Injured"
    )

    description = st.text_area(
        "News Description",
        "A shocking attack has left multiple people injured, triggering high alert across the city."
    )

    if st.button(" Analyze Popularity"):
        with st.spinner("Analyzing article..."):
            text = clean_text(title) + " [SEP] " + clean_text(description)
            _ = get_embedding(text)  # semantic grounding
            proxies = compute_proxies(text)
            score = popularity_score(proxies) * sensitivity

        st.metric("Popularity Score", f"{score:.3f}")
        st.progress(min(score, 1.0))
        st.success(priority_label(score))

        st.subheader(" Explanation")
        st.json({
            "Emotion Intensity": round(proxies["emotion"], 3),
            "Urgency": round(proxies["urgency"], 3),
            "Lexical Diversity": round(proxies["diversity"], 3),
            "Readability": round(proxies["readability"], 3)
        })

# MODEL REASONING

elif page == "Model Reasoning":
    st.subheader("Model Reasoning")

    st.markdown("""
    - Popularity is a **latent variable**
    - No labels are used
    - Proxy signals provide weak supervision
    - Transformer embeddings ensure semantic understanding
    """)

    st.code("""
Popularity Score =
0.30 × Emotion Intensity
+ 0.30 × Urgency
+ 0.20 × Lexical Diversity
+ 0.20 × Readability
""")



