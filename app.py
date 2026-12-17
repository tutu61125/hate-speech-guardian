import os
import re
import json
import tempfile
from datetime import datetime
from itertools import islice
from urllib.parse import urlparse, parse_qs

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yt_dlp
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from youtube_comment_downloader import SORT_BY_POPULAR, YoutubeCommentDownloader
from youtube_transcript_api import YouTubeTranscriptApi

st.set_page_config(page_title="Hate Speech Guardian", page_icon="🛡️", layout="wide")


# --- Cached NLP Setup & Classifier ---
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


# Lazy-load faster-whisper only when audio transcription is requested (keeps startup fast & RAM low)
@st.cache_resource
def load_whisper_model():
    from faster_whisper import WhisperModel
    return WhisperModel("tiny", device="cpu", compute_type="int8")


model_pipeline, vectorizer, clf, feature_names, acc = load_model()


# --- Classification Helpers ---
def find_custom_matches(raw_text, custom_words):
    if not raw_text or not custom_words:
        return []
    lower_text = str(raw_text).lower()
    matches = []
    for w in custom_words:
        term = w.strip().lower()
        if not term:
            continue
        if term.isascii() and re.match(r"^[a-z0-9\s]+$", term):
            if re.search(r"\b" + re.escape(term) + r"\b", lower_text):
                matches.append(term)
        elif term in lower_text:
            matches.append(term)
    return matches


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


def classify_text(raw_text, custom_words=None):
    custom_hits = find_custom_matches(raw_text, custom_words)
    if custom_hits:
        probs = {"Clean / Neutral": 0.0, "Offensive Language": 0.0, "Hate Speech": 1.0}
        return "Hate Speech", 100.0, probs, f"[custom] {', '.join(custom_hits[:4])}"

    cleaned = clean_text(raw_text)
    if not cleaned:
        return "Clean / Neutral", 100.0, {"Clean / Neutral": 1.0, "Offensive Language": 0.0, "Hate Speech": 0.0}, "-"

    probs_arr = model_pipeline.predict_proba([cleaned])[0]
    classes = model_pipeline.classes_
    conf_dict = {classes[i]: float(probs_arr[i]) for i in range(len(classes))}
    best_idx = int(probs_arr.argmax())
    top_label = classes[best_idx]
    triggers = get_trigger_words(cleaned, top_label)
    return top_label, float(probs_arr[best_idx]) * 100.0, conf_dict, triggers


def to_badge(label):
    if label == "Hate Speech":
        return "Hate Speech"
    if label == "Offensive Language":
        return "Offensive"
    return "Clean"


def calculate_risk_score(counts):
    total = sum(counts.values())
    if total == 0:
        return 0.0, "Unknown"
    weighted = counts["Hate Speech"] * 100.0 + counts["Offensive Language"] * 45.0
    score = min(100.0, round(weighted / total, 1))
    if score >= 50 or counts["Hate Speech"] >= 3:
        verdict = "High Risk"
    elif score >= 15 or counts["Hate Speech"] >= 1 or counts["Offensive Language"] >= 2:
        verdict = "Moderate Risk"
    else:
        verdict = "Low Risk"
    return score, verdict


def format_time(seconds):
    seconds = max(0, int(seconds or 0))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def add_history(source_label, target, total_items, counts):
    risk_score, verdict = calculate_risk_score(counts)
    st.session_state.setdefault("scan_history", [])
    st.session_state["scan_history"].insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Platform": source_label,
        "Target": target[:45] + ("..." if len(target) > 45 else ""),
        "Items": total_items,
        "Risk": f"{risk_score}/100 ({verdict})",
    })
    st.session_state["scan_history"] = st.session_state["scan_history"][:15]


# --- Platform & URL Helpers ---
def detect_platform(url):
    try:
        host = urlparse(url).netloc.lower()
    except Exception:
        return "Unknown"
    if any(d in host for d in ["youtube.com", "youtu.be", "music.youtube.com"]):
        return "YouTube"
    if "instagram.com" in host:
        return "Instagram"
    if any(d in host for d in ["tiktok.com", "vm.tiktok.com"]):
        return "TikTok"
    if any(d in host for d in ["twitter.com", "x.com"]):
        return "X / Twitter"
    if any(d in host for d in ["facebook.com", "fb.watch"]):
        return "Facebook"
    if any(d in host for d in ["reddit.com", "redd.it"]):
        return "Reddit"
    if "vimeo.com" in host:
        return "Vimeo"
    if "dailymotion.com" in host or "dai.ly" in host:
        return "Dailymotion"
    if "soundcloud.com" in host:
        return "SoundCloud"
    if "twitch.tv" in host:
        return "Twitch"
    if any(url.lower().split("?")[0].endswith(ext) for ext in [".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a"]):
        return "Direct Media URL"
    return "Other Web Video"


def extract_youtube_id(url):
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        return parsed.path.strip("/").split("/")[0]
    if "youtube.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            return parts[1]
    return None


def parse_json3_subtitles(raw_text):
    items = []
    try:
        data = json.loads(raw_text)
        for ev in data.get("events", []):
            segs = ev.get("segs")
            if not segs:
                continue
            txt = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
            if txt and txt not in ("[Music]", "[Applause]"):
                start = ev.get("tStartMs", 0) / 1000.0
                dur = ev.get("dDurationMs", 0) / 1000.0
                items.append((start, start + dur, txt))
    except Exception:
        pass
    return items


def parse_vtt_subtitles(raw_text):
    items = []
    last_line = ""
    current_range = ""
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("WEBVTT") or s.startswith("NOTE") or s.isdigit():
            continue
        if "-->" in s:
            current_range = s.split("-->")[0].strip().split(".")[0]
            continue
        clean_line = re.sub(r"<[^>]+>", "", s).strip()
        if clean_line and clean_line != last_line:
            items.append((current_range, clean_line))
            last_line = clean_line
    return items


def fetch_subtitles_from_info(info):
    """Extracts English captions from yt-dlp info dict without downloading media."""
    for bucket_name in ("subtitles", "automatic_captions"):
        bucket = info.get(bucket_name) or {}
        if not bucket:
            continue
        lang_candidates = [k for k in ["en", "en-orig", "en-US", "en-GB", "en-IN"] if k in bucket]
        if not lang_candidates:
            lang_candidates = [k for k in bucket.keys() if k.lower().startswith("en")]
        if not lang_candidates:
            continue

        tracks = bucket[lang_candidates[0]]
        for fmt in ("json3", "vtt"):
            chosen = next((t for t in tracks if t.get("ext") == fmt and t.get("url")), None)
            if not chosen:
                continue
            try:
                resp = requests.get(chosen["url"], timeout=12)
                if resp.status_code != 200:
                    continue
                if fmt == "json3":
                    parsed = parse_json3_subtitles(resp.text)
                    if parsed:
                        return [(f"{format_time(st_t)}-{format_time(en_t)}", txt) for st_t, en_t, txt in parsed]
                else:
                    parsed = parse_vtt_subtitles(resp.text)
                    if parsed:
                        return parsed
            except Exception:
                continue
    return []


def fetch_youtube_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=["en", "en-US", "en-GB", "en-IN"])
        out = []
        for snippet in fetched:
            txt = str(snippet.text).replace("\n", " ").strip()
            if txt:
                start = float(snippet.start)
                end = start + float(snippet.duration)
                out.append((f"{format_time(start)}-{format_time(end)}", txt))
        return out
    except Exception:
        return []


def transcribe_audio_file(audio_path):
    model = load_whisper_model()
    segments, _ = model.transcribe(audio_path, beam_size=1)
    out = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if txt:
            out.append((f"{format_time(seg.start)}-{format_time(seg.end)}", txt))
    return out


def download_and_transcribe_url(url, cookiefile=None, duration_limit_sec=300):
    with tempfile.TemporaryDirectory() as tmpdir:
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": os.path.join(tmpdir, "audio.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "64",
            }],
        }
        if cookiefile:
            ydl_opts["cookiefile"] = cookiefile

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            duration = info.get("duration") or 0
            if duration and duration > duration_limit_sec:
                return [], f"Video is {duration // 60}m long; audio transcription on free hosting is limited to {duration_limit_sec // 60} min."
            ydl.download([url])

        audio_files = [
            os.path.join(tmpdir, f)
            for f in os.listdir(tmpdir)
            if f.lower().endswith((".mp3", ".m4a", ".wav", ".webm", ".opus", ".ogg"))
        ]
        if not audio_files:
            return [], "Could not extract an audio track from this link."
        return transcribe_audio_file(audio_files[0]), None


# --- Visualization Helper ---
def make_chart(counts, title):
    fig, ax = plt.subplots(figsize=(5.5, 3))
    labels = ["Clean", "Offensive", "Hate Speech"]
    values = [counts["Clean / Neutral"], counts["Offensive Language"], counts["Hate Speech"]]
    colors = ["#22c55e", "#f59e0b", "#ef4444"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Count")
    top = max(values) if values else 1
    ax.set_ylim(0, max(top * 1.25, 1))
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05 * max(top, 1), str(val), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    return fig


def render_results_panel(df_res, counts, chart_title, csv_name, filter_key):
    total = len(df_res)
    risk_score, verdict = calculate_risk_score(counts)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk Score", f"{risk_score}/100", verdict)
    c2.metric("Hate Speech", f"{counts['Hate Speech']} ({counts['Hate Speech']/total*100:.1f}%)")
    c3.metric("Offensive", f"{counts['Offensive Language']} ({counts['Offensive Language']/total*100:.1f}%)")
    c4.metric("Clean", f"{counts['Clean / Neutral']} ({counts['Clean / Neutral']/total*100:.1f}%)")

    hate_df = df_res[df_res["Status"] == "Hate Speech"]
    if not hate_df.empty:
        st.subheader("Hate Speech Comments")
        for _, row in hate_df.iterrows():
            author = row["Author / Time"] if "Author / Time" in row and pd.notna(row["Author / Time"]) and str(row["Author / Time"]).strip() else (row["Time"] if "Time" in row else "Unknown")
            comment = row["Text"] if "Text" in row else (row["Spoken Text"] if "Spoken Text" in row else row.get("Comment", ""))
            st.error(f"**Author:** {author}")
            st.text(str(comment))

    fig = make_chart(counts, chart_title)
    st.pyplot(fig)
    plt.close(fig)

    mode = st.radio("Filter Table", ["All", "Flagged Only", "Hate Speech Only"], horizontal=True, key=filter_key)
    if mode == "Flagged Only":
        display_df = df_res[df_res["Status"] != "Clean"]
    elif mode == "Hate Speech Only":
        display_df = df_res[df_res["Status"] == "Hate Speech"]
    else:
        display_df = df_res

    st.dataframe(display_df, width="stretch")

    csv_bytes = df_res.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV Report", csv_bytes, csv_name, "text/csv", key=f"{filter_key}_dl")


# --- Sidebar Controls ---
with st.sidebar:
    st.header("Settings")
    custom_words_raw = st.text_area(
        "Custom Banned Words (comma-separated)",
        placeholder="e.g., slur1, badword, local_term",
        help="Flags exact matches as Hate Speech alongside the English ML model (works with English, Manglish, and Malayalam).",
    )
    custom_words = [w.strip() for w in custom_words_raw.split(",") if w.strip()]

    st.divider()
    st.subheader("Recent Scans (This Session)")
    history = st.session_state.get("scan_history", [])
    if history:
        for h in history[:6]:
            st.caption(f"**{h['Time']}** · {h['Platform']} · {h['Items']} items → **{h['Risk']}**")
    else:
        st.caption("No scans yet.")
    if history and st.button("Clear History"):
        st.session_state["scan_history"] = []
        st.rerun()


# --- Main UI ---
st.title("🛡️ Hate Speech Guardian")
st.caption(f"Multi-platform link, audio, comment & text scanner • Davidson NLP model accuracy: **{acc * 100:.1f}%**")

tab1, tab2, tab3, tab4 = st.tabs([
    "🌐 Any Video Link",
    "🎥 Upload Video / Audio",
    "📋 Batch / Paste Comments",
    "✍️ Quick Text Check",
])


# TAB 1: Universal Video Link Scanner
with tab1:
    st.write("Paste a public video URL from **YouTube, Instagram, TikTok, X/Twitter, Facebook, Reddit, Vimeo, Dailymotion, SoundCloud**, or a direct media link.")
    video_url = st.text_input("Video Link / URL", placeholder="https://...")

    if video_url.strip():
        st.caption(f"Detected platform: **{detect_platform(video_url.strip())}**")

    col_a, col_b = st.columns(2)
    with col_a:
        opt_meta = st.checkbox("Scan Title, Description & Tags", value=True)
        opt_captions = st.checkbox("Scan Subtitles / Auto-Captions", value=True)
    with col_b:
        opt_comments = st.checkbox("Scan Comments (where supported)", value=True)
        opt_audio = st.checkbox("Transcribe Spoken Audio if no captions (max 5 min)", value=False)

    max_comments = st.slider("Max Comments to Fetch", 10, 100, 30, 10)

    with st.expander("Advanced: Optional cookies.txt (for restricted sites)"):
        st.warning("Do **not** commit cookies to GitHub or upload private account cookies on a shared public demo.")
        cookie_upload = st.file_uploader("Upload Netscape-format cookies.txt", type=["txt"])

    if st.button("Scan Video Link", type="primary"):
        url = video_url.strip()
        if not url.startswith(("http://", "https://")):
            st.warning("Please enter a valid URL starting with http:// or https://")
        else:
            platform = detect_platform(url)
            cookie_path = None
            rows = []
            counts = {"Hate Speech": 0, "Offensive Language": 0, "Clean / Neutral": 0}
            notes = []
            meta = {}
            captions_found = False

            def record_item(source_name, author, text):
                txt = str(text).strip()
                if not txt:
                    return
                label, conf, _, triggers = classify_text(txt, custom_words)
                counts[label] += 1
                rows.append({
                    "Source": source_name,
                    "Status": to_badge(label),
                    "Confidence": f"{conf:.1f}%",
                    "Key Terms": triggers,
                    "Author / Time": author,
                    "Text": txt,
                })

            try:
                if cookie_upload is not None:
                    tmp_cookie = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
                    tmp_cookie.write(cookie_upload.getvalue())
                    tmp_cookie.close()
                    cookie_path = tmp_cookie.name

                # 1. Extract metadata via yt-dlp
                info = {}
                with st.spinner(f"Connecting to {platform} and reading video info..."):
                    ydl_opts = {
                        "quiet": True,
                        "no_warnings": True,
                        "skip_download": True,
                        "noplaylist": True,
                    }
                    if cookie_path:
                        ydl_opts["cookiefile"] = cookie_path
                    try:
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            info = ydl.extract_info(url, download=False) or {}
                        meta = {
                            "title": info.get("title") or "Untitled",
                            "uploader": info.get("uploader") or info.get("channel") or "Unknown",
                            "duration": format_time(info.get("duration") or 0),
                            "platform": platform,
                        }
                        if opt_meta:
                            if info.get("title"):
                                record_item("Title", meta["uploader"], info["title"])
                            if info.get("description"):
                                desc_chunks = [c.strip() for c in info["description"].splitlines() if len(c.strip()) > 3]
                                for chunk in desc_chunks[:8]:
                                    record_item("Description", meta["uploader"], chunk)
                            if info.get("tags"):
                                record_item("Tags", meta["uploader"], ", ".join(info["tags"][:25]))
                    except Exception as e:
                        notes.append(f"Metadata extraction limited or blocked by {platform}: {e}")

                # 2. Subtitles / Auto-captions
                if opt_captions:
                    with st.spinner("Checking captions / subtitles..."):
                        cap_items = []
                        if platform == "YouTube":
                            yt_id = extract_youtube_id(url)
                            if yt_id:
                                cap_items = fetch_youtube_transcript(yt_id)
                        if not cap_items and info:
                            cap_items = fetch_subtitles_from_info(info)
                        if cap_items:
                            captions_found = True
                            for ts, txt in cap_items[:150]:
                                record_item("Caption", ts, txt)
                            notes.append(f"Scanned {min(len(cap_items), 150)} caption segments.")
                        else:
                            notes.append("No public English captions found on this link.")

                # 3. Comments
                if opt_comments:
                    with st.spinner("Fetching comments..."):
                        fetched_comments = []
                        if platform == "YouTube":
                            try:
                                dl = YoutubeCommentDownloader()
                                raw_c = list(islice(dl.get_comments_from_url(url, sort_by=SORT_BY_POPULAR), int(max_comments)))
                                fetched_comments = [(c.get("author", "Unknown"), c.get("text", "")) for c in raw_c]
                            except Exception:
                                fetched_comments = []

                        if not fetched_comments and platform != "Direct Media URL":
                            try:
                                c_opts = {
                                    "quiet": True,
                                    "no_warnings": True,
                                    "skip_download": True,
                                    "noplaylist": True,
                                    "getcomments": True,
                                    "extractor_args": {
                                        "youtube": {"max_comments": [str(max_comments), str(max_comments), "0", "0"]}
                                    },
                                }
                                if cookie_path:
                                    c_opts["cookiefile"] = cookie_path
                                with yt_dlp.YoutubeDL(c_opts) as ydl:
                                    c_info = ydl.extract_info(url, download=False) or {}
                                raw_yt = (c_info.get("comments") or [])[: int(max_comments)]
                                fetched_comments = [(c.get("author", "Unknown"), c.get("text", "")) for c in raw_yt]
                            except Exception as e:
                                notes.append(f"Comments could not be scraped from {platform}: {e}")

                        if fetched_comments:
                            for author, c_text in fetched_comments:
                                record_item("Comment", author, c_text)
                            notes.append(f"Scanned {len(fetched_comments)} comments.")
                        else:
                            notes.append(
                                f"No comments retrieved from {platform} (site may disable anonymous scraping, block cloud IPs, or require cookies). "
                                "You can paste comments manually in the **Batch / Paste Comments** tab."
                            )

                # 4. Audio Transcription (only if user opted in and no captions found)
                if opt_audio and not captions_found:
                    with st.spinner("Downloading audio & running Whisper tiny (first run may take ~1 min)..."):
                        audio_items, audio_err = download_and_transcribe_url(url, cookiefile=cookie_path)
                        if audio_err:
                            notes.append(audio_err)
                        elif audio_items:
                            for ts, txt in audio_items:
                                record_item("Audio (Whisper)", ts, txt)
                            notes.append(f"Transcribed & scanned {len(audio_items)} spoken audio segments.")
                        else:
                            notes.append("No spoken speech detected in the audio track.")

            finally:
                if cookie_path and os.path.exists(cookie_path):
                    os.remove(cookie_path)

            if rows:
                df_res = pd.DataFrame(rows)
                priority = {"Hate Speech": 0, "Offensive": 1, "Clean": 2}
                df_res["sort_key"] = df_res["Status"].map(priority)
                df_res = df_res.sort_values("sort_key").drop(columns=["sort_key"])
                st.session_state["link_results"] = df_res
                st.session_state["link_counts"] = counts
                st.session_state["link_meta"] = meta
                st.session_state["link_notes"] = notes
                add_history(platform, meta.get("title", url), len(df_res), counts)
            else:
                st.error("Could not extract any scannable text from this URL.")
                for n in notes:
                    st.caption(f"• {n}")

    if "link_results" in st.session_state:
        meta = st.session_state.get("link_meta", {})
        if meta:
            st.subheader(f"{meta.get('title', 'Video Report')}")
            st.caption(f"Platform: **{meta.get('platform')}** • Uploader: **{meta.get('uploader')}** • Duration: **{meta.get('duration')}**")
        for n in st.session_state.get("link_notes", []):
            st.caption(f"• {n}")
        render_results_panel(
            st.session_state["link_results"],
            st.session_state["link_counts"],
            "Universal Link Scan Breakdown",
            "video_link_hate_speech_report.csv",
            "link_filter",
        )


# TAB 2: Upload Video / Audio File
with tab2:
    st.write("Save any clip/reel to your phone and upload it here to transcribe its speech with **Whisper `tiny`** and scan for hate speech.")
    media_file = st.file_uploader("Upload Video or Audio (short clips recommended)", type=["mp4", "mov", "mkv", "webm", "mp3", "wav", "m4a"])

    if st.button("Scan Uploaded File", type="primary"):
        if media_file is None:
            st.warning("Please upload a video or audio file first.")
        else:
            ext = os.path.splitext(media_file.name)[1] or ".mp4"
            tmp_media = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            try:
                tmp_media.write(media_file.getvalue())
                tmp_media.close()
                with st.spinner("Transcribing audio with Whisper tiny & scanning text..."):
                    segments = transcribe_audio_file(tmp_media.name)
            except Exception as e:
                segments = []
                st.error(f"Could not process file: {e}")
            finally:
                if os.path.exists(tmp_media.name):
                    os.remove(tmp_media.name)

            if segments:
                rows = []
                counts = {"Hate Speech": 0, "Offensive Language": 0, "Clean / Neutral": 0}
                for ts, txt in segments:
                    label, conf, _, triggers = classify_text(txt, custom_words)
                    counts[label] += 1
                    rows.append({
                        "Time": ts,
                        "Status": to_badge(label),
                        "Confidence": f"{conf:.1f}%",
                        "Key Terms": triggers,
                        "Spoken Text": txt,
                    })
                df_res = pd.DataFrame(rows)
                st.session_state["media_results"] = df_res
                st.session_state["media_counts"] = counts
                add_history("File Upload", media_file.name, len(df_res), counts)
            else:
                st.info("No spoken speech detected in this file.")

    if "media_results" in st.session_state:
        render_results_panel(
            st.session_state["media_results"],
            st.session_state["media_counts"],
            "Uploaded Media Speech Breakdown",
            "uploaded_media_report.csv",
            "media_filter",
        )


# TAB 3: Batch Paste / Upload Comments
with tab3:
    st.write("Works for **any platform** (Instagram, TikTok, X, WhatsApp, etc.) — paste comments one per line or upload a `.txt`/`.csv` file.")
    pasted_bulk = st.text_area("Paste Comments (one per line)", height=150, placeholder="Comment 1\nComment 2\nComment 3...")
    bulk_file = st.file_uploader("Or upload a TXT / CSV file", type=["txt", "csv"])

    if st.button("Scan Batch", type="primary"):
        items = []
        if pasted_bulk.strip():
            items.extend([line.strip() for line in pasted_bulk.splitlines() if line.strip()])
        if bulk_file is not None:
            if bulk_file.name.lower().endswith(".csv"):
                try:
                    up_df = pd.read_csv(bulk_file)
                    text_col = next((c for c in up_df.columns if c.lower() in ("comment", "text", "tweet", "message", "content")), up_df.columns[0])
                    items.extend([str(v).strip() for v in up_df[text_col].dropna().tolist() if str(v).strip()])
                except Exception as e:
                    st.error(f"Could not read CSV: {e}")
            else:
                raw_txt = bulk_file.getvalue().decode("utf-8", errors="ignore")
                items.extend([line.strip() for line in raw_txt.splitlines() if line.strip()])

        if not items:
            st.warning("Paste at least one line or upload a file first.")
        else:
            rows = []
            counts = {"Hate Speech": 0, "Offensive Language": 0, "Clean / Neutral": 0}
            for idx, txt in enumerate(items[:500], start=1):
                label, conf, _, triggers = classify_text(txt, custom_words)
                counts[label] += 1
                rows.append({
                    "#": idx,
                    "Status": to_badge(label),
                    "Confidence": f"{conf:.1f}%",
                    "Key Terms": triggers,
                    "Comment": txt,
                })
            df_res = pd.DataFrame(rows)
            priority = {"Hate Speech": 0, "Offensive": 1, "Clean": 2}
            df_res["sort_key"] = df_res["Status"].map(priority)
            df_res = df_res.sort_values("sort_key").drop(columns=["sort_key"])
            st.session_state["batch_results"] = df_res
            st.session_state["batch_counts"] = counts
            add_history("Batch Scan", f"{len(df_res)} entries", len(df_res), counts)

    if "batch_results" in st.session_state:
        render_results_panel(
            st.session_state["batch_results"],
            st.session_state["batch_counts"],
            "Batch Scan Breakdown",
            "batch_hate_speech_report.csv",
            "batch_filter",
        )


# TAB 4: Quick Text Check
with tab4:
    user_text = st.text_area("Paste a comment or sentence", height=120, placeholder="Type or paste text here...")
    if st.button("Analyze Text", type="primary"):
        if not user_text or len(user_text.strip()) < 2:
            st.warning("Please enter some text first.")
        else:
            top_label, top_score, conf_dict, triggers = classify_text(user_text, custom_words)
            if top_label == "Hate Speech":
                st.error(f"**Prediction:** {top_label} ({top_score:.1f}% confidence)")
            elif top_label == "Offensive Language":
                st.warning(f"**Prediction:** {top_label} ({top_score:.1f}% confidence)")
            else:
                st.success(f"**Prediction:** {top_label} ({top_score:.1f}% confidence)")
            if triggers != "-":
                st.write(f"**Top Trigger Terms:** `{triggers}`")
            st.bar_chart(pd.Series(conf_dict), width="stretch")
            
