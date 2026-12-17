import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nltk
import streamlit as st
from itertools import islice
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Hate Speech Guardian", page_icon="🛡️", layout="wide")

# Download NLTK data once
@st.cache_resource
def setup_nltk():
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()

stop_words, lemmatizer = setup_nltk()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

# Train and cache the model so it only runs once at startup
@st.cache_resource
def load_model():
    url = "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv"
    df = pd.read_csv(url)
    label_map = {0: "Hate Speech", 1: "Offensive Language", 2: "Clean / Neutral"}
    df["label"] = df["class"].map(label_map)
    df["clean_tweet"] = df["tweet"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_tweet"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    pipeline = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    pipeline.fit(X_train, y_train)

    acc = accuracy_score(y_test, pipeline.predict(X_test))
    feature_names = np.array(vectorizer.get_feature_names_out())
    return pipeline, vectorizer, clf, feature_names, acc

model_pipeline, vectorizer, clf, feature_names, acc = load_model()

def get_trigger_words(cleaned_text, predicted_label, top_k=3):
    if not cleaned_text or predicted_label == "Clean / Neutral":
        return "-"
    vec = vectorizer.transform([cleaned_text])
    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return "-"
    class_idx = list(clf.classes_).index(predicted_label)
    scores = []
    for idx in nonzero_idx:
        contrib = vec[0, idx] * clf.coef_[class_idx, idx]
        if contrib > 0:
            scores.append((contrib, feature_names[idx]))
    scores.sort(reverse=True)
    return ", ".join([w for _, w in scores[:top_k]]) if scores else "-"

def classify_text(raw_text):
    cleaned = clean_text(raw_text)
    if not cleaned:
        return "Clean / Neutral", 100.0, {"Clean / Neutral": 1.0, "Offensive Language": 0.0, "Hate Speech": 0.0}, "-"
    probs = model_pipeline.predict_proba([cleaned])[0]
    classes = model_pipeline.classes_
    conf_dict = {classes[i]: float(probs[i]) for i in range(len(classes))}
    best_idx = probs.argmax()
    top_label = classes[best_idx]
    triggers = get_trigger_words(cleaned, top_label)
    return top_label, float(probs[best_idx]) * 100, conf_dict, triggers

def make_chart(counts, title):
    fig, ax = plt.subplots(figsize=(5, 3))
    labels = ["Clean", "Offensive", "Hate Speech"]
    values = [counts["Clean / Neutral"], counts["Offensive Language"], counts["Hate Speech"]]
    colors = ["#22c55e", "#f59e0b", "#ef4444"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Count")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.1, str(val), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    return fig

# UI Header
st.title("🛡️ Hate Speech Guardian")
st.caption(f"NLP model trained on the Davidson dataset • Validation accuracy: **{acc * 100:.1f}%**")

tab1, tab2 = st.tabs(["📺 YouTube Comment Scanner", "✍️ Quick Text Check"])

with tab1:
    yt_url = st.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
    yt_limit = st.slider("Max Comments to Scan", 10, 100, 30, 10)

    if st.button("Scan Comments", type="primary"):
        if not yt_url or ("youtube.com" not in yt_url and "youtu.be" not in yt_url):
            st.warning("Please enter a valid YouTube link.")
        else:
            with st.spinner("Fetching and analyzing comments..."):
                try:
                    downloader = YoutubeCommentDownloader()
                    raw_comments = list(islice(downloader.get_comments_from_url(yt_url.strip(), sort_by=SORT_BY_POPULAR), int(yt_limit)))
                except Exception as e:
                    st.error(f"Could not fetch comments: {e}")
                    raw_comments = []

                rows = []
                counts = {"Hate Speech": 0, "Offensive Language": 0, "Clean / Neutral": 0}
                for item in raw_comments:
                    text = item.get("text", "").strip()
                    if not text:
                        continue
                    label, conf, _, triggers = classify_text(text)
                    counts[label] += 1
                    badge = "Hate Speech" if label == "Hate Speech" else ("Offensive" if label == "Offensive Language" else "Clean")
                    rows.append({
                        "Status": badge,
                        "Confidence": f"{conf:.1f}%",
                        "Key Terms": triggers,
                        "Author": item.get("author", "Unknown"),
                        "Comment": text
                    })

                if rows:
                    df_res = pd.DataFrame(rows)
                    priority = {"Hate Speech": 0, "Offensive": 1, "Clean": 2}
                    df_res["sort_key"] = df_res["Status"].map(priority)
                    df_res = df_res.sort_values("sort_key").drop(columns=["sort_key"])
                    st.session_state["yt_results"] = df_res
                    st.session_state["yt_counts"] = counts
                else:
                    st.info("No readable comments found.")

    if "yt_results" in st.session_state:
        df_res = st.session_state["yt_results"]
        counts = st.session_state["yt_counts"]
        total = len(df_res)

        c1, c2, c3 = st.columns(3)
        c1.metric("Hate Speech", f"{counts['Hate Speech']} ({counts['Hate Speech']/total*100:.1f}%)")
        c2.metric("Offensive", f"{counts['Offensive Language']} ({counts['Offensive Language']/total*100:.1f}%)")
        c3.metric("Clean", f"{counts['Clean / Neutral']} ({counts['Clean / Neutral']/total*100:.1f}%)")

        st.pyplot(make_chart(counts, "YouTube Comment Classification"))

        show_mode = st.radio("Filter Table", ["All", "Flagged Only"], horizontal=True)
        display_df = df_res[df_res["Status"] != "Clean"] if show_mode == "Flagged Only" else df_res
        st.dataframe(display_df, use_container_width=True)

        csv_bytes = df_res.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV Report", csv_bytes, "youtube_hate_speech_report.csv", "text/csv")

with tab2:
    user_text = st.text_area("Paste a comment or sentence", height=120, placeholder="Type or paste text here...")
    if st.button("Analyze Text", type="primary"):
        if not user_text or len(user_text.strip()) < 2:
            st.warning("Please enter some text first.")
        else:
            top_label, top_score, conf_dict, triggers = classify_text(user_text)
            if top_label == "Hate Speech":
                st.error(f"**Prediction:** {top_label} ({top_score:.1f}% confidence)")
            elif top_label == "Offensive Language":
                st.warning(f"**Prediction:** {top_label} ({top_score:.1f}% confidence)")
            else:
                st.success(f"**Prediction:** {top_label} ({top_score:.1f}% confidence)")

            if triggers != "-":
                st.write(f"**Top Trigger Terms:** `{triggers}`")

            st.bar_chart(pd.Series(conf_dict))

