"""
Production Sentiment Analysis Dashboard — Streamlit UI

Tabs:
  1. Live Predict      — single text analysis with confidence gauge
  2. Batch Predict     — multi-text CSV/paste analysis with export
  3. Analytics         — prediction volume, sentiment distribution charts
  4. Drift Monitor     — live PSI / KL divergence drift report
  5. Performance       — F1 / accuracy / calibration (if labels available)
  6. Error Analysis    — confusion matrix + hardest examples explorer
"""

import os
import sys
import time
import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Path bootstrap ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis — Production Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .metric-card {
    background: linear-gradient(135deg, #1e1e2e 0%, #252540 100%);
    border: 1px solid #3a3a5c;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
  }
  .metric-card h3 { color: #a0a0c0; font-size: 0.78rem; font-weight: 500;
    text-transform: uppercase; letter-spacing: 0.08em; margin: 0 0 6px; }
  .metric-card .value { color: #e0e0ff; font-size: 2rem; font-weight: 700; }

  .sentiment-positive { color: #4ade80; font-weight: 700; font-size: 1.4rem; }
  .sentiment-neutral  { color: #facc15; font-weight: 700; font-size: 1.4rem; }
  .sentiment-negative { color: #f87171; font-weight: 700; font-size: 1.4rem; }

  .stTabs [data-baseweb="tab-list"] { gap: 8px; }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 20px;
    font-weight: 500;
  }

  .drift-ok       { color: #4ade80; }
  .drift-warning  { color: #facc15; }
  .drift-moderate { color: #fb923c; }
  .drift-severe   { color: #f87171; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
SENTIMENT_COLOR = {"Positive": "#4ade80", "Neutral": "#facc15", "Negative": "#f87171"}
DRIFT_COLOR = {"OK": "#4ade80", "WARNING": "#facc15", "MODERATE": "#fb923c", "SEVERE": "#f87171"}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    from sentiment_analysis_model import SentimentModule
    module = SentimentModule(use_smote=False, use_transformer=False)
    module._init_emoji_fallback()
    module.df = pd.DataFrame({
        "text": [
            "I love this amazing product!", "This is absolutely terrible.",
            "It is okay, nothing special.", "Great quality and fast delivery.",
            "Worst experience ever, very disappointed.", "Pretty average, not bad.",
            "Superb customer service!", "Dreadful quality, do not buy.",
            "Fine for the price.", "Outstanding value for money!",
            "Complete waste of money.", "Decent enough.",
        ] * 2,
        "sentiment": [2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1] * 2,
    })
    module.preprocess()
    module.vectorize()
    module.build_model()
    module.train()
    return module


@st.cache_resource(show_spinner="Initialising analytics…")
def load_analytics():
    from src.monitoring.analytics import PredictionAnalyticsStore
    return PredictionAnalyticsStore()


def _gauge(value: float, label: str, color: str = "#4ade80") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        number={"suffix": "%", "font": {"size": 36, "color": "#e0e0ff"}},
        title={"text": label, "font": {"size": 14, "color": "#a0a0c0"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555"},
            "bar":  {"color": color, "thickness": 0.25},
            "bgcolor": "#1e1e2e",
            "steps": [
                {"range": [0, 33],  "color": "#2a2a3e"},
                {"range": [33, 66], "color": "#252536"},
                {"range": [66, 100],"color": "#20203a"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.75,
                "value": round(value * 100, 1),
            },
        },
    ))
    fig.update_layout(
        height=220, margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", font_color="#e0e0ff",
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/64/brain.png", width=56)
    st.title("Sentiment AI")
    st.caption("Production Dashboard · v2.0")
    st.divider()

    analytics = load_analytics()
    total = analytics.total_predictions()
    st.metric("Total Predictions", f"{total:,}")

    dist = analytics.sentiment_distribution()
    if dist:
        st.caption("Distribution (all time)")
        for label, count in dist.items():
            pct = count / max(total, 1) * 100
            color = SENTIMENT_COLOR.get(label, "#888")
            st.markdown(
                f"<span style='color:{color}'>●</span> **{label}**: {pct:.1f}%",
                unsafe_allow_html=True,
            )
    st.divider()
    st.caption("Latency (24h)")
    pcts = analytics.latency_percentiles()
    col1, col2 = st.columns(2)
    col1.metric("p50", f"{pcts['p50'] or '—'} ms")
    col2.metric("p95", f"{pcts['p95'] or '—'} ms")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔮 Live Predict",
    "📦 Batch Predict",
    "📊 Analytics",
    "🌊 Drift Monitor",
    "📈 Performance",
    "🔍 Error Analysis",
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Live Predict
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Live Sentiment Prediction")
    text_input = st.text_area(
        "Enter text to analyse",
        placeholder="Type or paste text here…",
        height=140,
        key="live_text",
    )

    if st.button("Analyse ✨", type="primary", key="live_btn"):
        if not text_input.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analysing…"):
                module = load_model()
                t0 = time.perf_counter()
                result = module.predict(text_input)
                latency_ms = (time.perf_counter() - t0) * 1000

                if result:
                    try:
                        analytics.log(result, latency_ms=round(latency_ms, 2))
                    except Exception:
                        pass

            if result:
                sentiment = result["sentiment"]
                score     = result["score"]
                probs     = result["probabilities"]
                css_class = f"sentiment-{sentiment.lower()}"

                col_r, col_g = st.columns([1, 2])
                with col_r:
                    st.markdown(f"### Result")
                    st.markdown(
                        f"<div class='{css_class}'>{sentiment}</div>",
                        unsafe_allow_html=True,
                    )
                    st.metric("Confidence Score", f"{score:.1%}")
                    st.metric("Latency", f"{latency_ms:.1f} ms")
                    st.metric("Mode", result.get("mode", "—"))
                    sarcasm = result.get("sarcasm_detected", False)
                    st.metric("Sarcasm Detected", "Yes ⚠️" if sarcasm else "No ✅")

                with col_g:
                    fig = _gauge(score, "Confidence", SENTIMENT_COLOR.get(sentiment, "#888"))
                    st.plotly_chart(fig, use_container_width=True)

                # Probability bar chart
                st.subheader("Class Probabilities")
                prob_df = pd.DataFrame(
                    [{"Class": k, "Probability": v} for k, v in probs.items()]
                )
                fig2 = px.bar(
                    prob_df, x="Probability", y="Class", orientation="h",
                    color="Class",
                    color_discrete_map=SENTIMENT_COLOR,
                    range_x=[0, 1],
                )
                fig2.update_layout(
                    showlegend=False, height=200,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e0e0ff",
                    xaxis=dict(gridcolor="#2a2a3e"),
                    yaxis=dict(gridcolor="#2a2a3e"),
                    margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig2, use_container_width=True)

                with st.expander("Cleaned text"):
                    st.code(result.get("cleaned_text", ""))


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Batch Predict
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Batch Prediction")
    mode = st.radio("Input mode", ["Paste text (one per line)", "Upload CSV"], horizontal=True)

    texts = []
    if mode == "Paste text (one per line)":
        raw = st.text_area("Texts (one per line)", height=160, key="batch_paste")
        texts = [t.strip() for t in raw.splitlines() if t.strip()]
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df_up = pd.read_csv(uploaded)
            col = st.selectbox("Text column", df_up.columns.tolist())
            texts = df_up[col].dropna().astype(str).tolist()

    if texts:
        st.info(f"{len(texts)} texts ready.")
        if st.button("Run Batch Analysis 🚀", type="primary"):
            module = load_model()
            rows = []
            progress = st.progress(0)
            for i, text in enumerate(texts):
                result = module.predict(text)
                if result:
                    rows.append({
                        "Text":       text[:80],
                        "Sentiment":  result["sentiment"],
                        "Score":      round(result["score"], 4),
                        "Confidence": result["confidence"],
                        "Positive":   round(result["probabilities"].get("Positive", 0), 4),
                        "Neutral":    round(result["probabilities"].get("Neutral", 0), 4),
                        "Negative":   round(result["probabilities"].get("Negative", 0), 4),
                        "Sarcasm":    result.get("sarcasm_detected", False),
                    })
                progress.progress((i + 1) / len(texts))

            if rows:
                results_df = pd.DataFrame(rows)
                st.dataframe(results_df, use_container_width=True)

                # Distribution summary
                dist_df = results_df["Sentiment"].value_counts().reset_index()
                dist_df.columns = ["Sentiment", "Count"]
                fig = px.pie(
                    dist_df, names="Sentiment", values="Count",
                    color="Sentiment",
                    color_discrete_map=SENTIMENT_COLOR,
                    hole=0.5,
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e0e0ff")
                st.plotly_chart(fig, use_container_width=True)

                # Export
                csv = results_df.to_csv(index=False)
                st.download_button(
                    "Download Results CSV", csv,
                    file_name="sentiment_results.csv", mime="text/csv"
                )


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Analytics
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Prediction Analytics")
    window_h = st.slider("Look-back window (hours)", 1, 168, 24, key="analytics_window")
    import time as _time
    since = _time.time() - window_h * 3600

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Predictions", f"{analytics.total_predictions(since):,}")
    col2.metric("Sarcasm Rate", f"{analytics.sarcasm_rate(since):.1%}")
    p = analytics.latency_percentiles(since)
    col3.metric("p50 Latency", f"{p['p50'] or '—'} ms")
    col4.metric("p95 Latency", f"{p['p95'] or '—'} ms")

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Sentiment Distribution")
        dist = analytics.sentiment_distribution(since)
        if dist:
            fig = px.bar(
                x=list(dist.keys()), y=list(dist.values()),
                color=list(dist.keys()),
                color_discrete_map=SENTIMENT_COLOR,
                labels={"x": "Sentiment", "y": "Count"},
            )
            fig.update_layout(
                showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", font_color="#e0e0ff",
                xaxis=dict(gridcolor="#2a2a3e"), yaxis=dict(gridcolor="#2a2a3e"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No predictions logged yet.")

    with col_b:
        st.subheader("Confidence Distribution")
        conf_dist = analytics.confidence_distribution(since)
        if conf_dist:
            fig = px.pie(
                names=list(conf_dist.keys()), values=list(conf_dist.values()),
                hole=0.4,
                color_discrete_sequence=["#4ade80", "#facc15", "#f87171"],
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e0e0ff")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No predictions logged yet.")

    st.subheader("Prediction Volume Over Time")
    vol = analytics.volume_over_time(bucket_seconds=3600, since_epoch=since)
    if vol:
        vol_df = pd.DataFrame(vol)
        vol_df["time"] = pd.to_datetime(vol_df["bucket_epoch"], unit="s")
        fig = px.area(
            vol_df, x="time", y="count",
            color_discrete_sequence=["#818cf8"],
            labels={"count": "Predictions", "time": "Time"},
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e0e0ff",
            xaxis=dict(gridcolor="#2a2a3e"), yaxis=dict(gridcolor="#2a2a3e"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No volume data yet.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — Drift Monitor
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Data Drift Monitor")
    st.info(
        "Drift detection compares the live prediction distribution against a "
        "training-time reference. Requires an initialised DriftDetector with "
        "reference distributions stored in `logs/drift_reference.json`."
    )

    ref_path = ROOT / "logs" / "drift_reference.json"
    if ref_path.exists():
        import json
        with open(ref_path) as f:
            ref = json.load(f)

        from src.monitoring.drift import DriftDetector
        detector = DriftDetector(ref)
        drift_hours = st.slider("Drift window (hours)", 1, 168, 24, key="drift_window")
        report = detector.detect(analytics, window_hours=drift_hours)

        level = report.level
        color = DRIFT_COLOR.get(level, "#888")
        st.markdown(
            f"<h2 style='color:{color}'>Drift Level: {level}</h2>",
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Max PSI", f"{report.max_psi:.4f}")
        c2.metric("KL Divergence", f"{report.kl_divergence:.4f}")
        c3.metric("Chi² p-value", f"{report.chi2_pval:.4f}")
        c4.metric("Live Samples", f"{report.live_n:,}")

        psi_df = pd.DataFrame({
            "Class":     ["Positive", "Neutral", "Negative"],
            "PSI":       [report.psi_pos, report.psi_neg, report.psi_neu],
        })
        fig = px.bar(
            psi_df, x="Class", y="PSI",
            color="Class", color_discrete_map=SENTIMENT_COLOR,
        )
        fig.add_hline(y=0.1,  line_dash="dot", line_color="#facc15", annotation_text="Warning (0.10)")
        fig.add_hline(y=0.20, line_dash="dot", line_color="#fb923c", annotation_text="Moderate (0.20)")
        fig.add_hline(y=0.25, line_dash="dot", line_color="#f87171", annotation_text="Severe (0.25)")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e0e0ff", showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(
            f"Reference file not found at `{ref_path}`. "
            "Run `DriftDetector.from_module(module)` and save `detector.ref` "
            "as JSON to enable live drift monitoring."
        )


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — Performance
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Model Performance")
    from src.monitoring.performance import PerformanceMonitor, get_label_store
    monitor = PerformanceMonitor(analytics, get_label_store())
    perf_h  = st.slider("Window (hours)", 1, 168, 24, key="perf_window")
    summary = monitor.summary(window_hours=perf_h)

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Total Predictions", f"{summary['total_predictions']:,}")
    col_m2.metric("Has Ground Truth", "✅ Yes" if summary["has_ground_truth"] else "❌ No")
    col_m3.metric("Sarcasm Rate", f"{summary['sarcasm_rate']:.1%}")

    if summary["has_ground_truth"]:
        st.metric("Accuracy", f"{summary['accuracy']:.1%}")
        st.subheader("Per-Class Metrics")
        metrics = summary["classification_metrics"]
        rows = []
        for label in ["Positive", "Neutral", "Negative"]:
            if label in metrics:
                m = metrics[label]
                rows.append({
                    "Class": label, "Precision": m["precision"],
                    "Recall": m["recall"], "F1": m["f1"], "Support": m["support"]
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info(
            "No ground-truth labels submitted yet. Use `POST /monitoring/label` "
            "to submit labels and unlock classification metrics."
        )

    # Label submission form
    with st.expander("Submit a ground-truth label"):
        with st.form("label_form"):
            lbl_text  = st.text_input("Original text")
            lbl_pred  = st.selectbox("Predicted", ["Positive", "Neutral", "Negative"])
            lbl_truth = st.selectbox("Ground truth", ["Positive", "Neutral", "Negative"])
            submitted = st.form_submit_button("Submit Label")
            if submitted and lbl_text.strip():
                store = get_label_store()
                inserted = store.submit(_sha256(lbl_text), lbl_pred, lbl_truth)
                if inserted:
                    st.success("Label submitted ✅")
                else:
                    st.warning("This text was already labelled.")


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — Error Analysis
# ════════════════════════════════════════════════════════════════════════════
with tab6:
    st.header("Error Analysis")
    st.info(
        "Upload a CSV with columns `text`, `true_label`, `pred_label`, and "
        "optionally `confidence` to run a full error analysis."
    )

    ea_file = st.file_uploader("Upload labelled predictions CSV", type=["csv"], key="ea_upload")
    if ea_file:
        ea_df = pd.read_csv(ea_file)
        required = {"text", "true_label", "pred_label"}
        if not required.issubset(set(ea_df.columns)):
            st.error(f"CSV must contain columns: {required}")
        else:
            from src.evaluation.error_analysis import (
                ErrorAnalysisEngine, PredictionRecord
            )
            records = [
                PredictionRecord(
                    text=row["text"],
                    true_label=row["true_label"],
                    pred_label=row["pred_label"],
                    confidence=float(row.get("confidence", 0.8)),
                )
                for _, row in ea_df.iterrows()
            ]
            engine = ErrorAnalysisEngine(records)
            report = engine.analyse()

            col_e1, col_e2, col_e3 = st.columns(3)
            col_e1.metric("Total Samples", report.total_samples)
            col_e2.metric("Error Count", report.error_count)
            col_e3.metric("Error Rate", f"{report.error_rate:.1%}")

            st.subheader("Confusion Matrix")
            cm_data = report.confusion_matrix.normalised()
            fig = px.imshow(
                cm_data,
                x=report.confusion_matrix.classes,
                y=report.confusion_matrix.classes,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted", y="True", color="Rate"),
                text_auto=".2f",
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e0e0ff")
            st.plotly_chart(fig, use_container_width=True)

            if report.hardest_examples:
                st.subheader("Hardest Examples (highest-confidence errors)")
                hard_df = pd.DataFrame([
                    {"Text": h.text[:80], "True": h.true_label,
                     "Predicted": h.pred_label, "Confidence": h.confidence}
                    for h in report.hardest_examples
                ])
                st.dataframe(hard_df, use_container_width=True)

            if report.error_patterns:
                st.subheader("Top Error Patterns")
                pat_df = pd.DataFrame([
                    {"N-gram": p.ngram, "Error Freq": p.error_frequency,
                     "Correct Freq": p.correct_frequency, "Lift": p.lift}
                    for p in report.error_patterns[:10]
                ])
                st.dataframe(pat_df, use_container_width=True)
