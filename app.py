"""
app.py
------
NexTalk – Customer Support Intelligence
Streamlit dashboard

Sections
--------
A. Dashboard       – project overview and live session metrics
B. Query Analyzer  – single-message classification and routing
C. Ticket History  – in-session ticket log with filtering and CSV export
D. Model Performance – evaluation metrics, confusion matrix, class report
E. About Project   – academic documentation
"""

import datetime
import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    CATEGORIES,
    CATEGORY_DISPLAY,
    DEPARTMENT_MAP,
    CLASSIFIER_PATH,
    VECTORIZER_PATH,
    DATASET_PATH,
    REPORT_METRICS_JSON,
    REPORT_CLASSIFICATION,
    REPORT_CONFUSION_IMG,
    CONFIDENCE_THRESHOLD,
)
from src.routing import route, STATUS_AUTO, STATUS_MANUAL, STATUS_INVALID

# ============================================================
# Page configuration
# ============================================================
st.set_page_config(
    page_title="NexTalk – Customer Support Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Global CSS – professional SaaS style
# ============================================================
st.markdown("""
<style>
/* ---- Base typography ---- */
html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }

/* ---- Sidebar background ---- */
[data-testid="stSidebar"] { background: #0f2744 !important; }
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

/* Kill ALL default top padding/margin Streamlit injects into the sidebar */
[data-testid="stSidebar"] .block-container { padding: 0 !important; }
section[data-testid="stSidebar"] > div { padding-top: 0 !important; gap: 0 !important; }

/* Hide the default radio widget entirely – we render our own nav */
[data-testid="stSidebar"] .stRadio { display: none !important; }

/* Collapse gap between every sidebar element */
[data-testid="stSidebar"] .element-container { margin: 0 !important; padding: 0 !important; }
[data-testid="stSidebar"] .stMarkdown { margin: 0 !important; padding: 0 !important; }

/* ---- Custom nav button ---- */
.nav-btn {
    display: block;
    width: 100%;
    padding: 10px 18px;
    margin: 0;
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    color: #a8c4e0 !important;
    font-size: 0.88rem;
    font-weight: 500;
    text-align: left;
    cursor: pointer;
    letter-spacing: 0.2px;
    transition: background 0.15s, border-color 0.15s, color 0.15s;
    text-decoration: none;
    white-space: nowrap;
}
.nav-btn:hover {
    background: rgba(255,255,255,0.07);
    color: #ffffff !important;
    border-left-color: #4a9eff;
}
.nav-btn.active {
    background: rgba(26,115,232,0.22);
    border-left-color: #1a73e8;
    color: #ffffff !important;
    font-weight: 700;
}

/* Streamlit button override inside sidebar for nav */
[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    padding: 9px 18px !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    border-left: 3px solid transparent !important;
    border-radius: 0 !important;
    color: #a8c4e0 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    text-align: left !important;
    justify-content: flex-start !important;
    box-shadow: none !important;
    letter-spacing: 0.2px;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.07) !important;
    color: #ffffff !important;
    border-left-color: #4a9eff !important;
}
[data-testid="stSidebar"] .stButton > button:focus {
    box-shadow: none !important;
    outline: none !important;
}
/* Active page button */
[data-testid="stSidebar"] .stButton > button[data-active="true"] {
    background: rgba(26,115,232,0.22) !important;
    border-left-color: #1a73e8 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* ---- Main header strip ---- */
.header-strip {
    background: linear-gradient(135deg, #0a4472 0%, #1a73e8 100%);
    border-radius: 10px;
    padding: 20px 28px;
    margin-bottom: 20px;
    color: white;
}
.header-strip h1 { font-size: 1.75rem; margin: 0; letter-spacing: -0.5px; }
.header-strip p  { font-size: 0.9rem; margin: 4px 0 0; opacity: 0.88; }

/* ---- Metric cards ---- */
.metric-card {
    background: white;
    border: 1px solid #e3eaf2;
    border-left: 4px solid #1a73e8;
    border-radius: 8px;
    padding: 16px 20px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,.07);
}
.metric-card .value { font-size: 1.9rem; font-weight: 700; color: #0a4472; }
.metric-card .label { font-size: 0.78rem; color: #5f6b7c; text-transform: uppercase; letter-spacing: .4px; margin-top:2px; }

/* ---- Result cards ---- */
.result-auto   { background:#edf7ed; border:1px solid #60b760; border-left:5px solid #2e7d32; border-radius:8px; padding:18px 22px; }
.result-manual { background:#fff8e1; border:1px solid #ffc107; border-left:5px solid #e65100; border-radius:8px; padding:18px 22px; }
.result-invalid{ background:#fce8e6; border:1px solid #f28b82; border-left:5px solid #c62828; border-radius:8px; padding:18px 22px; }
.result-auto h3, .result-manual h3, .result-invalid h3 { margin: 0 0 10px 0; font-size:1.1rem; }

/* ---- Confidence bar ---- */
.conf-bar-wrap { background:#e8eaf0; border-radius:50px; height:14px; width:100%; margin:8px 0; }
.conf-bar-fill { height:14px; border-radius:50px; }

/* ---- Section headers ---- */
.section-header {
    font-size: 1.2rem; font-weight: 600; color: #0a4472;
    border-bottom: 2px solid #1a73e8; padding-bottom: 6px;
    margin: 20px 0 14px 0;
}

/* ---- Ticket history table ---- */
.ticket-table th { background:#0a4472; color:white; font-size:0.82rem; }
.ticket-table td { font-size:0.82rem; }

/* ---- Prob bar ---- */
.prob-row { display:flex; align-items:center; margin:4px 0; }
.prob-label { width:200px; font-size:.82rem; color:#333; white-space:nowrap; }
.prob-bar   { flex:1; background:#e0e7ef; border-radius:4px; height:12px; }
.prob-fill  { height:12px; border-radius:4px; background:#1a73e8; }
.prob-value { width:52px; text-align:right; font-size:.82rem; color:#555; }

/* Remove top dead space from main content area */
.main .block-container { padding-top: 1rem !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Session state initialisation
# ============================================================
if "tickets" not in st.session_state:
    st.session_state.tickets = []
if "ticket_counter" not in st.session_state:
    st.session_state.ticket_counter = 0
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"


# ============================================================
# Helper: check if model files exist
# ============================================================
def models_ready() -> bool:
    return CLASSIFIER_PATH.exists() and VECTORIZER_PATH.exists()


# ============================================================
# Helper: load metrics JSON
# ============================================================
@st.cache_data(ttl=300)
def load_metrics() -> dict:
    if REPORT_METRICS_JSON.exists():
        with open(REPORT_METRICS_JSON, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


@st.cache_data(ttl=300)
def load_dataset_size() -> int:
    if DATASET_PATH.exists():
        try:
            return len(pd.read_csv(DATASET_PATH))
        except Exception:
            pass
    return 0


@st.cache_data(ttl=300)
def load_classification_report() -> str:
    if REPORT_CLASSIFICATION.exists():
        return REPORT_CLASSIFICATION.read_text(encoding="utf-8")
    return "Classification report not found. Run `python -m src.evaluate` first."


# ============================================================
# Sidebar navigation – compact button-based
# ============================================================
st.sidebar.markdown("""
<div style='background:#0f2744; padding:18px 16px 10px 16px; margin:0;'>
  <div style='display:flex; align-items:center; gap:10px; margin-bottom:4px;'>
    <span style='font-size:1.6rem; line-height:1;'>🎧</span>
    <div>
      <div style='color:#ffffff; font-size:1rem; font-weight:700; line-height:1.2;'>NexTalk</div>
      <div style='color:#7ba7cc; font-size:0.7rem; line-height:1.3;'>Customer Support Intelligence</div>
    </div>
  </div>
</div>
<div style='background:#0c1f38; height:1px; margin:0;'></div>
<div style='background:#0f2744; padding:6px 0 2px 0;'>
  <div style='color:#4a7fa5; font-size:0.65rem; font-weight:600; letter-spacing:1px;
              text-transform:uppercase; padding:0 18px 4px 18px;'>NAVIGATION</div>
</div>
""", unsafe_allow_html=True)

NAV_ITEMS = [
    ("Dashboard",        "📊"),
    ("Query Analyzer",   "🔍"),
    ("Ticket History",   "🗂️"),
    ("Model Performance","📈"),
    ("About Project",    "ℹ️"),
]

for label, icon in NAV_ITEMS:
    is_active = st.session_state.active_page == label
    btn_style = (
        "background:rgba(26,115,232,0.25); border-left:3px solid #1a73e8; "
        "color:#ffffff; font-weight:700;"
        if is_active else
        "background:transparent; border-left:3px solid transparent; "
        "color:#a8c4e0; font-weight:500;"
    )
    # Use a markdown button styled inline
    clicked = st.sidebar.button(
        f"{icon}  {label}",
        key=f"nav_{label}",
        use_container_width=True,
    )
    if clicked:
        st.session_state.active_page = label
        st.rerun()

st.sidebar.markdown("""
<div style='background:#0c1f38; height:1px; margin:4px 0 0 0;'></div>
<div style='background:#0f2744; padding:10px 16px 14px 16px;'>
  <div style='color:#4a7fa5; font-size:0.65rem; font-weight:600; letter-spacing:1px;
              text-transform:uppercase; margin-bottom:6px;'>PROJECT INFO</div>
  <div style='color:#7ba7cc; font-size:0.72rem; line-height:1.6;'>
    📋 23SE02ML235<br>
    📋 23SE02ML252<br>
    🎓 B.Tech AI &amp; ML<br>
    🔬 NLP Project
  </div>
</div>
""", unsafe_allow_html=True)

# Keep a local variable for page routing logic below
page = st.session_state.active_page


# ============================================================
# Common header
# ============================================================
st.markdown("""
<div class='header-strip'>
  <h1>🎧 NexTalk – Customer Support Intelligence</h1>
  <p>NLP-based customer query classification and intelligent ticket routing system</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# PAGE A: Dashboard
# ============================================================
if page == "Dashboard":

    metrics = load_metrics()
    ds_size = load_dataset_size()
    n_sessions = len(st.session_state.tickets)

    # -- Top KPI row --
    cols = st.columns(4)

    def _card(col, value, label):
        col.markdown(f"""
        <div class='metric-card'>
          <div class='value'>{value}</div>
          <div class='label'>{label}</div>
        </div>""", unsafe_allow_html=True)

    _card(cols[0], ds_size, "Dataset Records")
    _card(cols[1], len(CATEGORIES), "Support Categories")
    _card(cols[2],
          f"{metrics.get('accuracy', 0) * 100:.1f}%" if metrics else "N/A",
          "Model Accuracy")
    _card(cols[3], n_sessions, "Session Tickets")

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.markdown("<div class='section-header'>Model Configuration</div>", unsafe_allow_html=True)
        cfg = {
            "Algorithm"       : "Logistic Regression",
            "Vectorizer"      : "TF-IDF (unigrams + bigrams)",
            "Max Features"    : str(metrics.get("max_features", "15,000")),
            "Training Split"  : f"{int((1 - 0.20)*100)}% train / 20% test",
            "Class Weighting" : "Balanced",
            "Confidence Threshold": f"{CONFIDENCE_THRESHOLD*100:.0f}%",
        }
        for k, v in cfg.items():
            c1, c2 = st.columns([2, 3])
            c1.markdown(f"**{k}**")
            c2.write(v)

    with right:
        st.markdown("<div class='section-header'>Evaluation Metrics</div>", unsafe_allow_html=True)
        if metrics:
            ev = {
                "Accuracy"           : f"{metrics.get('accuracy', 0)*100:.2f}%",
                "Weighted Precision" : f"{metrics.get('precision_weighted', 0)*100:.2f}%",
                "Weighted Recall"    : f"{metrics.get('recall_weighted', 0)*100:.2f}%",
                "Weighted F1-Score"  : f"{metrics.get('f1_weighted', 0)*100:.2f}%",
                "Training Samples"   : str(metrics.get("train_samples", "—")),
                "Test Samples"       : str(metrics.get("test_samples", "—")),
            }
            for k, v in ev.items():
                c1, c2 = st.columns([2, 3])
                c1.markdown(f"**{k}**")
                c2.write(v)
        else:
            st.info("Run `python -m src.evaluate` to populate metrics.")

    # -- Model status --
    st.markdown("<div class='section-header'>System Status</div>", unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    s1.success("✅ Dataset loaded") if DATASET_PATH.exists() else s1.error("❌ Dataset missing")
    s2.success("✅ Model ready") if models_ready() else s2.error("❌ Model not trained")
    s3.success("✅ Reports available") if REPORT_METRICS_JSON.exists() else s3.warning("⚠️ Reports not generated")


# ============================================================
# PAGE B: Query Analyzer
# ============================================================
elif page == "Query Analyzer":

    st.markdown("<div class='section-header'>Customer Query Analyzer</div>", unsafe_allow_html=True)

    if not models_ready():
        st.error(
            "⚠️ Trained model files not found. "
            "Please run `python -m src.train` before using the analyzer."
        )
        st.stop()

    user_message = st.text_area(
        "Enter a customer support message:",
        height=120,
        placeholder="e.g. I want a full refund for the broken item I received.",
        key="query_input",
    )

    col_btn, col_clear = st.columns([1, 5])
    analyze_clicked = col_btn.button("🔍 Analyze Query", type="primary")
    col_clear.button("Clear", on_click=lambda: st.session_state.update({"query_input": ""}))

    if analyze_clicked:
        if not user_message.strip():
            st.warning("Please enter a customer message before clicking Analyze.")
        else:
            with st.spinner("Classifying …"):
                result = route(user_message)

            st.markdown("---")

            # ---- Determine card style ----
            rs = result["routing_status"]
            if rs == STATUS_AUTO:
                card_cls = "result-auto"
                icon      = "✅"
            elif rs == STATUS_MANUAL:
                card_cls = "result-manual"
                icon      = "⚠️"
            else:
                card_cls = "result-invalid"
                icon      = "❌"

            # ---- Main result card ----
            st.markdown(f"""
            <div class='{card_cls}'>
              <h3>{icon} {rs}</h3>
              <p><b>Routing Reason:</b> {result["routing_reason"]}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("")

            if result["is_valid_input"]:
                r1, r2 = st.columns(2)

                with r1:
                    st.markdown("**📂 Classification Result**")
                    st.markdown(f"- **Category**: `{result['predicted_category']}`")
                    st.markdown(f"- **Category Name**: {result['display_category']}")
                    st.markdown(f"- **Department**: {result['department']}")
                    st.markdown(f"- **Confidence Level**: {result['confidence_level']}")

                    # Confidence bar
                    conf_pct = result["confidence_pct"]
                    bar_color = "#2e7d32" if conf_pct >= CONFIDENCE_THRESHOLD*100 else "#e65100"
                    st.markdown(f"""
                    <div style='margin-top:12px;'>
                      <span style='font-size:.85rem; font-weight:600;'>
                        Prediction Confidence: {conf_pct:.1f}%
                      </span>
                      <div class='conf-bar-wrap'>
                        <div class='conf-bar-fill'
                          style='width:{conf_pct:.1f}%; background:{bar_color};'>
                        </div>
                      </div>
                      <span style='font-size:.75rem; color:#888;'>
                        Auto-route threshold: {CONFIDENCE_THRESHOLD*100:.0f}%
                      </span>
                    </div>
                    """, unsafe_allow_html=True)

                with r2:
                    st.markdown("**📊 Probability Distribution**")
                    probs = result.get("all_probabilities", {})
                    if probs:
                        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                        bars_html = ""
                        for cat, prob in sorted_probs:
                            pct  = prob * 100
                            fill = int(pct)
                            highlight = "font-weight:700; color:#0a4472;" if cat == result["predicted_category"] else ""
                            bars_html += f"""
                            <div class='prob-row'>
                              <span class='prob-label' style='{highlight}'>{cat}</span>
                              <div class='prob-bar'>
                                <div class='prob-fill' style='width:{fill}%;'></div>
                              </div>
                              <span class='prob-value'>{pct:.1f}%</span>
                            </div>"""
                        st.markdown(bars_html, unsafe_allow_html=True)

            # ---- Add to ticket history ----
            if result["is_valid_input"]:
                st.session_state.ticket_counter += 1
                ticket = {
                    "Ticket ID"  : f"TKT-{st.session_state.ticket_counter:04d}",
                    "Timestamp"  : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Message"    : user_message[:120] + ("…" if len(user_message) > 120 else ""),
                    "Category"   : result.get("predicted_category", ""),
                    "Confidence" : f"{result.get('confidence_pct', 0):.1f}%",
                    "Department" : result.get("department", ""),
                    "Status"     : result.get("routing_status", ""),
                }
                st.session_state.tickets.append(ticket)
                st.caption(f"Ticket {ticket['Ticket ID']} added to history.")


# ============================================================
# PAGE C: Ticket History
# ============================================================
elif page == "Ticket History":

    st.markdown("<div class='section-header'>Session Ticket History</div>", unsafe_allow_html=True)

    if not st.session_state.tickets:
        st.info("No tickets yet. Use the Query Analyzer to classify messages.")
    else:
        df_tickets = pd.DataFrame(st.session_state.tickets)

        # -- Filters --
        fcol1, fcol2 = st.columns(2)
        cats = ["All"] + sorted(df_tickets["Category"].unique().tolist())
        statuses = ["All"] + sorted(df_tickets["Status"].unique().tolist())
        f_cat    = fcol1.selectbox("Filter by Category", cats)
        f_status = fcol2.selectbox("Filter by Status",   statuses)

        filtered = df_tickets.copy()
        if f_cat    != "All": filtered = filtered[filtered["Category"] == f_cat]
        if f_status != "All": filtered = filtered[filtered["Status"]   == f_status]

        st.write(f"Showing **{len(filtered)}** of **{len(df_tickets)}** tickets.")
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        # -- CSV export --
        csv_buffer = io.StringIO()
        filtered.to_csv(csv_buffer, index=False)
        st.download_button(
            label="📥 Export filtered tickets as CSV",
            data=csv_buffer.getvalue(),
            file_name=f"nextalk_tickets_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

        if st.button("🗑️ Clear all session tickets"):
            st.session_state.tickets = []
            st.session_state.ticket_counter = 0
            st.rerun()


# ============================================================
# PAGE D: Model Performance
# ============================================================
elif page == "Model Performance":

    st.markdown("<div class='section-header'>Model Evaluation Results</div>", unsafe_allow_html=True)

    metrics = load_metrics()

    if not metrics:
        st.warning("No evaluation metrics found. Run `python -m src.evaluate` first.")
    else:
        # -- Top metrics --
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy",           f"{metrics.get('accuracy',0)*100:.2f}%")
        m2.metric("Weighted Precision",  f"{metrics.get('precision_weighted',0)*100:.2f}%")
        m3.metric("Weighted Recall",     f"{metrics.get('recall_weighted',0)*100:.2f}%")
        m4.metric("Weighted F1-Score",   f"{metrics.get('f1_weighted',0)*100:.2f}%")

        st.markdown("---")
        left_col, right_col = st.columns([1, 1])

        with left_col:
            st.markdown("**Per-Category Metrics**")
            per_cat = metrics.get("per_category", {})
            if per_cat:
                cat_rows = []
                for cat, vals in per_cat.items():
                    cat_rows.append({
                        "Category"   : cat,
                        "Precision"  : f"{vals.get('precision',0)*100:.1f}%",
                        "Recall"     : f"{vals.get('recall',0)*100:.1f}%",
                        "F1-Score"   : f"{vals.get('f1',0)*100:.1f}%",
                    })
                st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

        with right_col:
            st.markdown("**Training Details**")
            td = {
                "Train samples"   : metrics.get("train_samples", "—"),
                "Test samples"    : metrics.get("test_samples", "—"),
                "Vocabulary size" : metrics.get("vocabulary_size", "—"),
                "Ngram range"     : str(metrics.get("ngram_range", "—")),
                "Max features"    : metrics.get("max_features", "—"),
                "LR C"            : metrics.get("lr_C", "—"),
                "Training time"   : f"{metrics.get('training_time_s', 0):.2f}s",
            }
            for k, v in td.items():
                c1, c2 = st.columns(2)
                c1.markdown(f"**{k}**")
                c2.write(str(v))

        # -- Confusion matrix --
        st.markdown("---")
        st.markdown("**Confusion Matrix**")
        if REPORT_CONFUSION_IMG.exists():
            st.image(str(REPORT_CONFUSION_IMG), use_container_width=True)
        else:
            st.info("Confusion matrix not found. Run `python -m src.evaluate`.")

        # -- Full classification report --
        st.markdown("---")
        st.markdown("**Full Classification Report**")
        report_text = load_classification_report()
        st.code(report_text, language="text")

        # -- Dataset distribution --
        st.markdown("---")
        st.markdown("**Dataset Category Distribution**")
        if DATASET_PATH.exists():
            df_ds = pd.read_csv(DATASET_PATH)
            dist = df_ds["category"].value_counts().reset_index()
            dist.columns = ["Category", "Count"]
            st.bar_chart(dist.set_index("Category"))


# ============================================================
# PAGE E: About Project
# ============================================================
elif page == "About Project":

    st.markdown("<div class='section-header'>About NexTalk – Customer Support Intelligence</div>", unsafe_allow_html=True)

    with st.expander("📋 Project Information", expanded=True):
        st.markdown("""
**Project Title:** NexTalk – Customer Support Intelligence

**Enrollment Numbers:** 23SE02ML235 · 23SE02ML252

**Domain:** Natural Language Processing (NLP) and Machine Learning

**Degree:** B.Tech – Artificial Intelligence & Machine Learning

---

**Objective**

Develop an intelligent customer support system that:
- Analyses customer messages using statistical text classification.
- Identifies the support category from eight predefined classes.
- Calculates a prediction confidence score.
- Routes high-confidence queries to the appropriate support department automatically.
- Flags low-confidence queries for manual human review.
        """)

    with st.expander("🏗️ System Architecture"):
        st.markdown("""
```
Raw customer message
        │
        ▼
  [Preprocessing]       Lowercase, remove URLs, normalise whitespace,
                        preserve negation words (not, never, no)
        │
        ▼
  [TF-IDF Vectorizer]   Unigrams + bigrams, up to 15,000 features,
                        sublinear TF scaling, fitted on training data only
        │
        ▼
  [Logistic Regression] Trained on 1,589 labelled examples,
                        balanced class weighting, lbfgs solver
        │
        ▼
  [Probability Scores]  One probability per class (8 total)
        │
        ▼
  [Confidence Check]    Max probability ≥ 0.65 → Auto-route
                        Max probability < 0.65 → Manual review
        │
        ▼
  [Routing Result]      Category + department + reason + status
```
        """)

    with st.expander("📚 Methodology – Four Stages"):
        st.markdown("""
**Stage 1 – Data Loading & Preparation**
- Load CSV dataset with Pandas.
- Remove missing values and exact duplicates.
- Lowercase all text.
- Remove URLs and non-alphabetic characters (preserving apostrophes).
- Stratified 80/20 train/test split with a fixed random seed.

**Stage 2 – TF-IDF Vectorisation**
- TF-IDF measures how important a word is to a document relative to the whole corpus.
- Term Frequency (TF): proportion of times a word appears in the message.
- Inverse Document Frequency (IDF): log(N / df), which penalises very common words.
- TF-IDF = TF × IDF.
- Sublinear TF scaling replaces TF with 1 + log(TF) to dampen the effect of repeated terms.
- Unigrams and bigrams capture single words and two-word phrases.
- **Crucially**, the vectorizer is fitted only on training data to prevent data leakage.

**Stage 3 – Model Training & Evaluation**
- Logistic Regression applies the softmax function over linear combinations of TF-IDF features.
- The model learns one weight vector per class (8 classes).
- Class balancing ensures the model is not biased toward more frequent categories.
- Evaluation uses a held-out test set (never seen during training).
- Metrics: Accuracy, Precision, Recall, F1-score, Confusion Matrix.

**Stage 4 – Serialisation & Confidence Routing**
- Classifier and vectorizer are saved with Joblib (.pkl files).
- At prediction time, both artefacts are loaded from disk (no re-training).
- Confidence = maximum predicted class probability (0 to 1).
- This is a *model confidence* score, not a statistical probability in the strict sense.
- Threshold: 0.65. Scores below this trigger manual review.
        """)

    with st.expander("🛠️ Technology Stack"):
        tech = {
            "Python 3.12.10"       : "Primary programming language",
            "Pandas 2.2.3"         : "Dataset loading and manipulation",
            "NumPy 1.26.4"         : "Numerical operations",
            "Scikit-learn 1.5.2"   : "TF-IDF, Logistic Regression, evaluation",
            "Joblib 1.4.2"         : "Model serialisation",
            "Matplotlib 3.9.4"     : "Confusion matrix visualisation",
            "Seaborn 0.13.2"       : "Heat-map styling",
            "Streamlit 1.41.1"     : "Interactive web application",
        }
        for t, desc in tech.items():
            st.markdown(f"- **{t}** – {desc}")

    with st.expander("🏷️ Supported Categories"):
        for cat in CATEGORIES:
            dept = DEPARTMENT_MAP[cat]
            disp = CATEGORY_DISPLAY[cat]
            st.markdown(f"- **{cat}** → *{disp}* → `{dept}`")

    with st.expander("⚠️ Limitations"):
        st.markdown("""
1. The model performs **statistical text classification**, not semantic understanding.
   It cannot reason about implicit context or sarcasm.
2. TF-IDF treats each message as a bag of words. Word order within sentences is
   partially captured by bigrams but not fully.
3. Performance may degrade on messages with heavy spelling errors or domain-specific
   jargon not seen in training.
4. The confidence score is the maximum predicted class probability. This is a useful
   proxy but it is **not** a calibrated probability in the strict statistical sense.
5. The dataset was synthetically generated. Real-world data may have different
   vocabulary and class distributions.
6. The system does not learn from new incoming tickets at runtime (no online learning).
        """)

    with st.expander("🔮 Future Scope"):
        st.markdown("""
- Fine-tuning on real customer-support data.
- Multi-label classification for queries that span categories.
- Active learning pipeline to improve the model from production traffic.
- Named entity recognition to extract order IDs, product names, and dates.
- Sentiment analysis to flag urgent or emotionally charged tickets.
- Integration with a live CRM system for end-to-end automation.
- Multilingual support using lightweight cross-lingual word vectors.
        """)

    with st.expander("📖 How to Demonstrate to a Mentor"):
        st.markdown("""
**Step 1 – Setup (before the demo)**
```bash
pip install -r requirements.txt
python -m src.generate_dataset
python -m src.train
python -m src.evaluate
streamlit run app.py
```

**Step 2 – Walk through the Dashboard**
- Show the dataset record count, number of categories, and actual model accuracy.
- Explain the 80/20 train/test split.

**Step 3 – Live Demo in Query Analyzer**
- Type a message such as: *"I want a refund for my damaged item."*
- Show the category, confidence percentage, and auto-routing to the Refund Department.
- Type a low-confidence message or an ambiguous one to show manual review.
- Type an empty message to demonstrate input validation.

**Step 4 – Model Performance tab**
- Explain each metric: accuracy, precision, recall, F1.
- Walk through the confusion matrix.
- Highlight well-performing categories (ORDER_CANCELLATION, PRODUCT_ISSUE) and
  explain why some categories have lower precision (e.g., ORDER_STATUS vs DELIVERY_ISSUE
  can overlap in vocabulary).

**Step 5 – About Project tab**
- Explain the four methodology stages.
- Describe TF-IDF and Logistic Regression in plain language.
- State the limitations honestly.

**Key talking points**
- "We trained on our own dataset of 1,987 unique messages."
- "No external AI API was used. The model runs entirely offline."
- "TF-IDF converts each message into a vector of numerical feature weights."
- "Logistic Regression learns the best separating boundary between all eight classes."
- "92.46% accuracy on data the model has never seen before."
        """)
