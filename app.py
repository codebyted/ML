"""
app.py — CyberShield NIDS  ·  Streamlit Dashboard
====================================================
All ML/data logic lives in main.py. This file is pure UI.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
import time
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import main as nids

pd.set_option("styler.render.max_elements", 1000000)
# ─────────────────────────────────────────────────────────────────────────────
# Page setup
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CyberShield NIDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "DATA"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
section[data-testid="stSidebar"] { background-color: #0f1c2e; }
section[data-testid="stSidebar"] * { color: #dce9f5 !important; }

.banner {
    background: linear-gradient(120deg, #0f1c2e 0%, #1c3f6e 100%);
    padding: 1.4rem 2rem; border-radius: 10px; margin-bottom: 1rem;
}
.banner h1 { color: #fff; font-size: 1.9rem; margin: 0; }
.banner p  { color: #9bbfd8; margin: 0.25rem 0 0; font-size: 0.9rem; }

.alert-box { border-radius: 8px; padding: 14px 18px; margin: 8px 0; font-size: 0.93rem; }
.alert-critical { background:#f5e6ff; border-left: 5px solid #8e44ad; }
.alert-high     { background:#fde8e8; border-left: 5px solid #e74c3c; }
.alert-medium   { background:#fef9e7; border-left: 5px solid #f39c12; }
.alert-low      { background:#eafaf1; border-left: 5px solid #2ecc71; }
.alert-none     { background:#eafaf1; border-left: 5px solid #2ecc71; }

.info-card {
    background: #f0f6ff; border-left: 4px solid #1c3f6e;
    padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;
}
.info-card .label { font-size: 0.78rem; color: #5a7fa8; font-weight: 600; }
.info-card .value { font-size: 1.4rem; font-weight: 700; color: #0f1c2e; }

.badge-ok  { background:#d4edda; color:#155724; padding:2px 8px;
             border-radius:4px; font-size:.8rem; }
.badge-err { background:#f8d7da; color:#721c24; padding:2px 8px;
             border-radius:4px; font-size:.8rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────
for _k, _v in {"pipeline_result": None, "artifacts": None, "log_lines": [],
               "demo_scan": False}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


def _card(label, value):
    st.markdown(f'<div class="info-card"><div class="label">{label}</div>'
                f'<div class="value">{value}</div></div>', unsafe_allow_html=True)


def _sev_box(severity: str, text: str):
    cls = f"alert-{severity.lower()}" if severity.lower() in ("critical","high","medium","low","none") else "alert-medium"
    icons = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢", "none": "✅"}
    icon  = icons.get(severity.lower(), "⚠️")
    st.markdown(f'<div class="alert-box {cls}">{icon} {text}</div>', unsafe_allow_html=True)


def _load_artifacts_safe():
    if st.session_state.artifacts:
        return st.session_state.artifacts
    try:
        art = nids.load_artifacts(ARTIFACT_DIR)
        st.session_state.artifacts = art
        return art
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ CyberShield NIDS")
    st.markdown("---")

    page = st.radio("Navigate", [
        "🏠 Home",
        "🔧 Train Model",
        "📊 Data Explorer",
        "📈 Feature Importance",
        "🎯 Model Results",
        "🔍 Scan Network Traffic",
        "📋 Training History",
        "ℹ️ About",
    ], label_visibility="collapsed")

    st.markdown("---")
    art = _load_artifacts_safe()
    if art:
        st.success(f"✅ Model ready\n\n**Dataset:** {art.dataset_type}\n\n"
                   f"**Accuracy:** {art.metrics.get('Accuracy', 0):.1%}")
    else:
        st.warning("⚠️ No trained model\nGo to 🔧 Train Model")

    st.markdown("---")
    st.caption("Dataset folders:\n`DATA/NSL-KDD/`\n`DATA/CICIDS2017/`\n`DATA/CUSTOM/`")


# ═════════════════════════════════════════════════════════════════════════════
# 🏠  HOME
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class="banner">
      <h1>🛡️ CyberShield — Network Intrusion Detection System</h1>
      <p>Automatically identifies malicious network traffic using Machine Learning
         · Supports NSL-KDD (.txt / .arff) and CICIDS2017 (.csv)</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("What does this system do?")
        st.markdown("""
Every second, thousands of network connections pass through an organization's
infrastructure. Most are legitimate — employees browsing, sending emails, using
cloud services. But some are **attacks**: port scans, denial-of-service floods,
data theft attempts, or malware phoning home to its operator.

**CyberShield** uses Machine Learning to read network connection records and
decide: *"Is this normal traffic, or an attack?"*

It was trained on real-world attack datasets and can recognize:

| Threat Type | Example attacks it can spot |
|---|---|
| 🔴 Denial of Service (DoS) | SYN floods, ICMP storms, slow HTTP attacks |
| 🟠 Reconnaissance / Probing | Port sweeps, IP scans, vulnerability scanners |
| 🟡 Remote Access Attempts | Password guessing, FTP exploits, web brute-force |
| 🔴 Privilege Escalation | Buffer overflows, rootkit installation |
| 🔴 Distributed DoS (DDoS) | Botnet-driven traffic floods |
| 🟡 Web Attacks | SQL injection, cross-site scripting |
        """)

        st.subheader("How to use this system")
        st.markdown("""
1. **Train** — go to *🔧 Train Model*, choose your dataset, click Train.
   The system learns what normal vs attack traffic looks like.
2. **Scan** — go to *🔍 Scan Network Traffic*, upload a file of network
   connections (CSV, TXT, or ARFF), and the system instantly classifies
   each one.
3. **Understand** — every result comes with a plain-English explanation
   of what the attack does and how dangerous it is.
        """)

    with col2:
        st.subheader("System status")
        nsl_dir = DATA_DIR / "NSL-KDD"
        cic_dir = DATA_DIR / "CICIDS2017"
        cus_dir = DATA_DIR / "CUSTOM"

        for label, path, ext in [
            ("NSL-KDD dataset", nsl_dir, (".txt", ".arff")),
            ("CICIDS2017 dataset", cic_dir, (".csv",)),
            ("Custom dataset",  cus_dir, (".csv", ".txt", ".arff")),
        ]:
            has_files = path.exists() and any(
                f for f in path.iterdir() if f.suffix.lower() in ext
            ) if path.exists() else False
            badge = '<span class="badge-ok">✔ files found</span>' if has_files \
                    else '<span class="badge-err">no files yet</span>'
            st.markdown(f"**{label}** {badge}", unsafe_allow_html=True)

        st.markdown("---")
        art = _load_artifacts_safe()
        if art:
            st.success("✅ A trained model is loaded and ready to scan traffic.")
            m = art.metrics
            c1, c2 = st.columns(2)
            c1.metric("Accuracy",  f"{m.get('Accuracy',0):.1%}")
            c2.metric("Recall",    f"{m.get('Recall',0):.1%}")
            c1.metric("Precision", f"{m.get('Precision',0):.1%}")
            c2.metric("F1-score",  f"{m.get('F1-score',0):.1%}")
        else:
            st.info("No model trained yet. Go to **🔧 Train Model** to get started.")

        if st.button("🔄 Load saved model", width="stretch"):
            try:
                st.session_state.artifacts = nids.load_artifacts(ARTIFACT_DIR)
                st.success("Model loaded.")
                st.rerun()
            except Exception as e:
                st.error(f"Could not load model: {e}")


# ═════════════════════════════════════════════════════════════════════════════
# 🔧  TRAIN MODEL
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔧 Train Model":
    st.markdown('<div class="banner"><h1>🔧 Train Detection Model</h1>'
                '<p>The model learns from labeled network traffic data to '
                'distinguish normal connections from attacks.</p></div>', unsafe_allow_html=True)

    with st.expander("📁 Which dataset should I use?", expanded=False):
        st.markdown("""
| Dataset | Format | Put files in | Best for |
|---|---|---|---|
| **NSL-KDD** (standard) | `.txt` | `DATA/NSL-KDD/` | Quick testing, coursework |
| **NSL-KDD 20%** (smaller) | `.txt` | `DATA/NSL-KDD/` | Faster training, same results |
| **NSL-KDD ARFF** | `.arff` | `DATA/NSL-KDD/` | Same as above, different format |
| **CICIDS2017** | `.csv` | `DATA/CICIDS2017/` | Realistic modern attack traffic |
| **Custom dataset** | `.csv` / `.txt` / `.arff` | `DATA/CUSTOM/` or upload below | Your own data |
        """)

    # ── Dataset selection ──────────────────────────────────────────────────
    st.subheader("1. Choose your dataset")

    dataset_type = st.selectbox("Dataset", nids.DATASET_TYPES, index=0,
        format_func=lambda x: {
            "NSL_TXT":       "NSL-KDD — standard (.txt files)",
            "NSL_TXT_20PCT": "NSL-KDD — 20% smaller version (.txt files)",
            "NSL_ARFF":      "NSL-KDD — ARFF format (.arff files)",
            "CICIDS2017":    "CICIDS2017 — modern realistic traffic (.csv files)",
            "CUSTOM_CSV":    "Custom dataset — any CSV, TXT, or ARFF file",
        }[x])

    uploaded_custom = None
    custom_label_col = "label"
    custom_normal_values_str = "normal,benign"

    if dataset_type == "CUSTOM_CSV":
        with st.container(border=True):
            st.markdown("**Upload your custom dataset file** (or place it in `DATA/CUSTOM/`)")
            uploaded_custom = st.file_uploader(
                "Upload dataset file", type=["csv", "txt", "arff"],
                help="CSV, TXT (NSL-KDD style), or ARFF files are all supported."
            )
            col_l, col_r = st.columns(2)
            custom_label_col = col_l.text_input(
                "Which column contains the traffic label?", value="label",
                help="The column that says whether each row is an attack or normal traffic."
            )
            custom_normal_values_str = col_r.text_input(
                "What value means 'normal' traffic?", value="normal,benign",
                help="Comma-separated. Everything else is treated as an attack."
            )

    st.markdown("---")

    # ── Training settings ──────────────────────────────────────────────────
    st.subheader("2. Configure training")

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("**Detection sensitivity**")
            top_k = st.select_slider(
                "How many network features to use?",
                options=[10, 15, 20, 30, 40, 60], value=20,
                help="More features = potentially better detection but slower training. "
                     "20–30 is a good balance."
            )
            threshold = st.slider(
                "Detection sensitivity (lower = catches more, may flag more false alarms)",
                min_value=0.1, max_value=0.9, value=0.5, step=0.05,
                help="0.5 is balanced. Lower values (e.g. 0.3) catch more attacks but may "
                     "also flag some normal traffic. Higher values (e.g. 0.7) are more "
                     "conservative."
            )
            test_size = st.select_slider(
                "How much data to hold back for testing?",
                options=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40], value=0.25,
                format_func=lambda x: f"{int(x*100)}% test / {int((1-x)*100)}% train",
                help="The held-back portion is used to measure accuracy — the model never "
                     "sees it during training."
            )

    with col2:
        with st.container(border=True):
            st.markdown("**Advanced settings** *(safe to leave as defaults)*")
            feature_selection = st.selectbox(
                "Feature selection method",
                ["random_forest", "variance_threshold"],
                format_func=lambda x: {
                    "random_forest":       "Smart selection (Random Forest ranking) — recommended",
                    "variance_threshold":  "Simple selection (remove near-constant features)",
                }[x],
                help="Controls how CyberShield picks which network measurements matter most."
            )
            run_tuning = st.checkbox(
                "Auto-tune model settings (takes ~5–10 min extra)",
                value=False,
                help="Searches for the best model configuration. Improves accuracy "
                     "but adds significant training time."
            )
            n_estimators = st.select_slider(
                "Number of decision trees",
                options=[50, 100, 150, 200, 300, 500], value=200,
                help="More trees = more stable predictions but slower training."
            )

    st.markdown("---")

    # ── Run training ───────────────────────────────────────────────────────
    st.subheader("3. Train")

    if st.button("🚀 Start Training", type="primary", width="stretch"):
        st.session_state.log_lines = []
        log_area = st.empty()
        prog_bar  = st.progress(0)
        stage_idx = [0]
        stages = ["Loading", "EDA", "Target engineering", "Splitting",
                  "Preprocessing", "Feature selection", "Training", "Evaluating", "Done"]

        def _cb(msg):
            st.session_state.log_lines.append(f"✔ {msg}")
            log_area.code("\n".join(st.session_state.log_lines), language="")
            stage_idx[0] = min(stage_idx[0] + 1, len(stages) - 1)
            prog_bar.progress(stage_idx[0] / (len(stages) - 1))

        t0 = time.time()
        custom_path = None
        try:
            if uploaded_custom is not None:
                # Streamlit reruns this script on every widget change, so the
                # upload is written to disk only here and removed afterwards.
                with tempfile.NamedTemporaryFile(
                    suffix=Path(uploaded_custom.name).suffix, delete=False
                ) as tmp:
                    tmp.write(uploaded_custom.getvalue())
                custom_path = tmp.name
            result = nids.run_full_pipeline(
                dataset_type=dataset_type, data_dir=DATA_DIR,
                feature_selection_method=feature_selection,
                top_k_features=top_k, test_size=test_size,
                tune=run_tuning,
                custom_path=custom_path, custom_label_col=custom_label_col,
                custom_normal_values=custom_normal_values_str.split(","),
                model_params={"n_estimators": n_estimators},
                decision_threshold=threshold,
                progress_cb=_cb,
            )
            st.session_state.pipeline_result = result
            st.session_state.artifacts       = result["artifacts"]
            nids.save_artifacts(result["artifacts"], ARTIFACT_DIR)
            prog_bar.progress(1.0)
            elapsed = time.time() - t0

            st.success(f"✅ Training complete in {elapsed:.0f} seconds — model saved.")

            m = result["eval_results"]["metrics"]
            st.subheader("Results at a glance")
            cols = st.columns(4)
            cols[0].metric("Accuracy",  f"{m['Accuracy']:.1%}",
                           help="% of traffic correctly classified as normal or attack")
            cols[1].metric("Attack Detection Rate",  f"{m['Recall']:.1%}",
                           help="% of real attacks the model caught (higher = better at catching attacks)")
            cols[2].metric("Precision", f"{m['Precision']:.1%}",
                           help="Of all flagged alerts, % that were real attacks (lower = more false alarms)")
            cols[3].metric("F1-score",  f"{m['F1-score']:.1%}",
                           help="Balance of detection rate and precision (higher = better overall)")

            tn, fp, fn, tp = result["eval_results"]["confusion_matrix"].ravel()
            st.markdown("---")
            st.subheader("What the model got right and wrong")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("✅ Attacks caught",    f"{tp:,}")
            c2.metric("✅ Normal identified", f"{tn:,}")
            c3.metric("⚠️ False alarms",     f"{fp:,}",
                      help="Normal traffic incorrectly flagged as attacks")
            c4.metric("❌ Missed attacks",    f"{fn:,}",
                      help="Real attacks the model did not detect — the most dangerous outcome")

        except FileNotFoundError as e:
            st.error(f"Dataset file not found: {e}\n\nPlace your dataset files in the correct DATA/ subfolder.")
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.exception(e)
        finally:
            if custom_path:
                Path(custom_path).unlink(missing_ok=True)

    elif st.session_state.pipeline_result:
        m = st.session_state.pipeline_result["eval_results"]["metrics"]
        st.info("A model has already been trained this session.")
        cols = st.columns(4)
        cols[0].metric("Accuracy",  f"{m['Accuracy']:.1%}")
        cols[1].metric("Detection Rate", f"{m['Recall']:.1%}")
        cols[2].metric("Precision", f"{m['Precision']:.1%}")
        cols[3].metric("F1-score",  f"{m['F1-score']:.1%}")


# ═════════════════════════════════════════════════════════════════════════════
# 📊  DATA EXPLORER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.subheader("📊 Dataset Explorer")

    result = st.session_state.pipeline_result
    if result is None:
        st.warning("Train a model first (🔧 Train Model) to explore the dataset it used.")
        st.stop()

    raw_df = result["raw_df"].drop(columns=["__predefined_split__", "raw_label"], errors="ignore")
    eda    = result["eda"]
    td     = result["target_distribution"]
    total  = sum(td.values())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records",  f"{eda['n_rows']:,}")
    c2.metric("Features",       eda['n_columns'])
    c3.metric("Duplicate rows", f"{eda['n_duplicate_rows']:,}")
    c4.metric("Dataset size",   f"{eda['memory_mb']:.1f} MB")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Traffic breakdown")
        normal_cnt  = td.get(0, td.get("0", 0))
        attack_cnt  = td.get(1, td.get("1", 0))
        st.progress(normal_cnt / total if total else 0,
                    text=f"✅ Normal traffic: {normal_cnt:,} records ({normal_cnt/total:.1%})")
        st.progress(attack_cnt / total if total else 0,
                    text=f"🔴 Attack traffic: {attack_cnt:,} records ({attack_cnt/total:.1%})")
        fig = nids.plot_target_distribution(raw_df, label_col="label")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        if "raw_label" in result["raw_df"].columns:
            st.subheader("Attack type breakdown")
            raw_df_full = result["raw_df"]
            attack_rows = raw_df_full[raw_df_full["label"] == 1]
            if not attack_rows.empty and "raw_label" in attack_rows.columns:
                attack_counts = attack_rows["raw_label"].value_counts().head(15)
                st.bar_chart(attack_counts)

    with col_b:
        st.subheader("Data quality")
        if eda["missing_values"]:
            st.warning(f"Missing values found in {len(eda['missing_values'])} columns:")
            st.dataframe(pd.DataFrame.from_dict(eda["missing_values"], orient="index",
                         columns=["Missing count"]), width="stretch")
        else:
            st.success("No missing values — dataset is clean.")

        st.subheader("Feature types")
        st.markdown(f"- **Numeric features:** {eda['numeric_feature_count']}")
        st.markdown(f"- **Categorical features:** {len(eda['categorical_features'])}")
        if eda["categorical_features"]:
            st.caption(", ".join(eda["categorical_features"]))

    st.markdown("---")
    with st.expander("🔬 View raw data sample (first 200 rows)"):
        st.dataframe(raw_df.head(200), width="stretch")

    with st.expander("📐 Feature statistics"):
        st.dataframe(raw_df.select_dtypes(include=[np.number]).describe().T.round(4),
                     width="stretch")

    with st.expander("🌡️ Correlation map (how features relate to each other)"):
        with st.spinner("Building correlation map…"):
            fig_corr = nids.plot_correlation_heatmap(raw_df)
        st.pyplot(fig_corr, width="stretch")
        plt.close(fig_corr)
        st.caption("High correlation (dark red/blue) means two features carry similar information. "
                   "The model uses feature selection to avoid redundancy.")


# ═════════════════════════════════════════════════════════════════════════════
# 📈  FEATURE IMPORTANCE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📈 Feature Importance":
    st.subheader("📈 What the model pays attention to")
    st.markdown(
        "These are the network measurements the model considers most useful for "
        "detecting attacks. A security analyst can use this list to understand "
        "*why* an alert was raised."
    )

    result = st.session_state.pipeline_result
    if result is None:
        st.warning("Train a model first (🔧 Train Model).")
        st.stop()

    imp_df   = result.get("importances_df")
    selected = result["selected_features"]

    col_l, col_r = st.columns([3, 2])

    with col_l:
        if imp_df is not None:
            n_top = st.slider("Show top N features", 5, min(40, len(imp_df)), 20)
            fig = nids.plot_feature_importance(imp_df, top_n=n_top,
                                               title="Most Important Network Measurements")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        else:
            st.info("Feature importance plot requires 'random_forest' feature selection method.")

    with col_r:
        st.subheader("What these features mean")
        feature_glossary = {
            "duration":               "How long the connection lasted (seconds)",
            "protocol_type":          "Network protocol used (TCP, UDP, ICMP)",
            "service":                "Service being accessed (HTTP, FTP, SSH…)",
            "flag":                   "Status of the connection (normal, error, reset…)",
            "src_bytes":              "Data sent FROM the source (bytes)",
            "dst_bytes":              "Data sent TO the destination (bytes)",
            "serror_rate":            "% of connections with SYN errors (DoS indicator)",
            "rerror_rate":            "% of connections with REJ errors",
            "same_srv_rate":          "% of connections to the same service",
            "diff_srv_rate":          "% of connections to different services (scan indicator)",
            "dst_host_count":         "Connections to the destination host",
            "dst_host_srv_count":     "Connections to destination per service",
            "count":                  "Connections to same host in last 2 seconds",
            "srv_count":              "Connections to same service in last 2 seconds",
            "logged_in":              "Whether the connection was logged in (1=yes)",
            "num_compromised":        "Number of compromised conditions (intrusion sign)",
            "root_shell":             "Whether a root shell was obtained (1=yes, very suspicious)",
            "hot":                    "Number of 'hot' indicators (sensitive access)",
            "num_root":               "Number of root accesses during connection",
            "dst_host_serror_rate":   "SYN error rate for destination host (DoS indicator)",
        }
        for feat in selected[:12]:
            clean = feat.replace("num__", "").replace("cat__", "")
            meaning = feature_glossary.get(clean, "Network flow measurement")
            st.markdown(f"**`{clean}`** — {meaning}")

    st.markdown("---")
    if imp_df is not None:
        with st.expander("Full feature importance table"):
            st.dataframe(imp_df, width="stretch")


# ═════════════════════════════════════════════════════════════════════════════
# 🎯  MODEL RESULTS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Model Results":
    st.subheader("🎯 Detection Performance")

    result = st.session_state.pipeline_result
    if result is None:
        st.warning("Train a model first (🔧 Train Model).")
        st.stop()

    ev   = result["eval_results"]
    m    = ev["metrics"]
    cm   = ev["confusion_matrix"]
    yt   = result["y_test"]
    yp   = ev["y_proba"]

    # Plain-English metric explanations
    st.markdown("### Overall performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",        f"{m['Accuracy']:.1%}",
              help="Overall % of traffic correctly classified")
    c2.metric("Attack Detection", f"{m['Recall']:.1%}",
              help="% of real attacks the model caught. Higher = fewer missed attacks.")
    c3.metric("Alert Precision", f"{m['Precision']:.1%}",
              help="Of all alerts raised, what % were real attacks. Lower = more false alarms.")
    c4.metric("F1-score",        f"{m['F1-score']:.1%}",
              help="Balance between detection rate and alert precision.")

    st.caption(result.get("split_note", ""))
    if result.get("best_params"):
        st.info(f"Auto-tuned settings: {result['best_params']} — CV F1={result['best_cv_score']:.4f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("What the model got right and wrong")
        fig_cm = nids.plot_confusion_matrix(cm)
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)

        tn, fp, fn, tp = cm.ravel()
        st.markdown(f"""
| Outcome | Count | What it means |
|---|---|---|
| ✅ **Attacks caught** | {tp:,} | Real attacks correctly flagged |
| ✅ **Normal cleared** | {tn:,} | Legitimate traffic correctly allowed |
| ⚠️ **False alarms** | {fp:,} | Normal traffic wrongly flagged — wastes analyst time |
| ❌ **Missed attacks** | {fn:,} | Real attacks not detected — the most dangerous miss |
        """)

        if fn > 0:
            _sev_box("high", f"**{fn:,} attacks were missed.** These would reach your network undetected. "
                     f"Consider lowering the detection sensitivity threshold.")
        else:
            _sev_box("none", "No attacks were missed in the test set — excellent recall.")

    with col2:
        st.subheader("Precision vs. Detection Rate trade-off")
        fig_pr = nids.plot_precision_recall_curve(yt, yp)
        st.pyplot(fig_pr, width="stretch")
        plt.close(fig_pr)

        st.caption(
            "**Reading this chart:** Moving right increases attack detection but may increase "
            "false alarms. The 'detection sensitivity' slider in training controls this trade-off. "
            "In security, missing an attack is usually worse than an extra alert."
        )

        if len(np.unique(yt)) > 1:
            fig_roc = nids.plot_roc_curve(yt, yp)
            st.pyplot(fig_roc, width="stretch")
            plt.close(fig_roc)

    st.markdown("---")
    with st.expander("Advanced metrics"):
        adv = {
            "Balanced Accuracy":          m.get("Balanced Accuracy", 0),
            "Matthews Correlation Coeff.": m.get("Matthews Correlation Coeff.", 0),
        }
        if "ROC AUC" in m:
            adv["ROC AUC"] = m["ROC AUC"]
        for k, v in adv.items():
            st.metric(k, f"{v:.4f}")
        cr  = ev["classification_report"]
        cdf = pd.DataFrame(cr).T.drop(index=["accuracy"], errors="ignore").round(4)
        st.dataframe(cdf, width="stretch")


# ═════════════════════════════════════════════════════════════════════════════
# 🔍  SCAN NETWORK TRAFFIC
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Scan Network Traffic":
    st.markdown('<div class="banner"><h1>🔍 Scan Network Traffic</h1>'
                '<p>Upload a file of network connection records — the model will classify '
                'each one and explain what it found.</p></div>', unsafe_allow_html=True)

    art = _load_artifacts_safe()
    if art is None:
        st.warning("No model loaded. Go to **🔧 Train Model** first.")
        st.stop()

    st.success(f"Model ready — trained on **{art.dataset_type}**, "
               f"using **{len(art.selected_features)}** network features.")

    # ── Upload ─────────────────────────────────────────────────────────────
    with st.container(border=True):
        st.markdown("### Upload your network traffic file")
        st.markdown("""
Upload a file containing network connection records. Accepted formats:

- **CSV** (`.csv`) — e.g. CICIDS2017 export, any spreadsheet of connection records
- **Text** (`.txt`) — NSL-KDD style (42-column format, no header needed)
- **ARFF** (`.arff`) — NSL-KDD ARFF format

The file can **include or omit** the label column — CyberShield will drop it
automatically and only use the feature columns.
        """)
        uploaded = st.file_uploader(
            "Upload file", type=["csv", "txt", "arff"],
            help="NSL-KDD .txt and .arff files are fully supported alongside CSV."
        )

    # Demo button. The choice is kept in session state: a plain button is only
    # True for one rerun, so moving the sensitivity slider used to clear the demo.
    if uploaded is not None:
        st.session_state.demo_scan = False
    elif st.session_state.pipeline_result is not None:
        if st.button("🎮 Demo: scan 200 records from the training test set"):
            st.session_state.demo_scan = True
        if st.session_state.demo_scan:
            result = st.session_state.pipeline_result
            demo = result["X_test"].head(200).copy()
            # Include the original labels so attack types can be explained
            if "raw_label_test" in result:
                demo["label"] = result["raw_label_test"].head(200).to_numpy()
            buf = io.BytesIO()
            demo.to_csv(buf, index=False)
            buf.seek(0)
            uploaded = buf
            uploaded.name = "demo_sample.csv"

    if uploaded is None:
        st.info("Upload a file above to begin scanning.")
        st.stop()

    # ── Load + predict ─────────────────────────────────────────────────────
    try:
        file_bytes = uploaded.read() if hasattr(uploaded, "read") else uploaded.getvalue()
        fname      = getattr(uploaded, "name", "upload.csv")

        with st.spinner("Loading file…"):
            input_df = nids.load_dataframe_from_bytes(file_bytes, fname)

        st.markdown(f"**Loaded:** {input_df.shape[0]:,} records × {input_df.shape[1]} columns")

        # Threshold slider here (post-upload for context)
        threshold = st.slider(
            "Detection sensitivity",
            min_value=0.1, max_value=0.9, value=float(art.decision_threshold), step=0.05,
            help="Lower = flags more connections as attacks (fewer missed, more false alarms). "
                 "Higher = only flags high-confidence attacks (fewer alerts, may miss some)."
        )

        with st.spinner("Scanning connections…"):
            result_df = nids.predict_network_flow(input_df, art, decision_threshold=threshold)

        # ── Summary ─────────────────────────────────────────────────────────
        total    = len(result_df)
        n_attack = int((result_df["prediction"] == 1).sum())
        n_normal = total - n_attack
        n_high   = int(result_df["severity"].isin(["high","critical"]).sum())
        n_crit   = int((result_df["severity"] == "critical").sum())

        st.markdown("---")
        st.subheader("Scan summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total connections scanned", f"{total:,}")
        c2.metric("⚠️ Suspicious / Attack",    f"{n_attack:,}", f"{n_attack/total:.1%}")
        c3.metric("✅ Normal traffic",          f"{n_normal:,}", f"{n_normal/total:.1%}")
        c4.metric("🔴 High-risk detections",   f"{n_high:,}")

        # Overall verdict
        if n_crit > 0:
            _sev_box("critical",
                f"**CRITICAL THREAT DETECTED** — {n_crit:,} critical-severity connections found. "
                "Immediate investigation recommended.")
        elif n_high > 0:
            _sev_box("high",
                f"**HIGH RISK** — {n_high:,} high-severity connections detected. "
                "Review flagged records and investigate source addresses.")
        elif n_attack > 0:
            _sev_box("medium",
                f"**SUSPICIOUS ACTIVITY** — {n_attack:,} potentially malicious connections found. "
                "Investigate the flagged records below.")
        else:
            _sev_box("none", "**ALL CLEAR** — No attacks detected in this traffic sample.")

        # Attack family breakdown
        if n_attack > 0 and "attack_family" in result_df.columns:
            st.markdown("---")
            st.subheader("Attack types detected")
            attack_rows = result_df[result_df["prediction"] == 1]
            family_counts = attack_rows["attack_family"].value_counts()

            col_chart, col_info = st.columns([2, 3])
            with col_chart:
                st.bar_chart(family_counts)
            with col_info:
                seen_families = set()
                for family, count in family_counts.items():
                    if family not in seen_families and family != "Normal":
                        seen_families.add(family)
                        desc = nids.FAMILY_DESCRIPTIONS.get(family, "")
                        sev  = attack_rows[attack_rows["attack_family"] == family]["severity"].mode()
                        sev  = sev.iloc[0] if len(sev) else "medium"
                        _sev_box(sev, f"**{family}** ({count:,} connections) — {desc}")

        # ── Detailed results table ──────────────────────────────────────────
        st.markdown("---")
        st.subheader("Detailed results")

        # Filter controls
        show_filter = st.selectbox("Show", ["All connections", "Attacks only", "Normal only"])
        display_df = result_df.copy()
        if show_filter == "Attacks only":
            display_df = display_df[display_df["prediction"] == 1]
        elif show_filter == "Normal only":
            display_df = display_df[display_df["prediction"] == 0]

        # Select readable columns for display
        base_cols = ["predicted_label", "risk_level", "attack_probability",
                     "attack_family", "severity", "attack_description"]
        other_cols = [c for c in display_df.columns
                      if c not in base_cols + ["prediction"]][:8]
        show_cols  = [c for c in base_cols if c in display_df.columns] + other_cols

        def _row_color(row):
            colors = {"CRITICAL":"#f5e6ff","HIGH":"#fde8e8","MEDIUM":"#fef9e7",
                      "LOW":"#eafaf1","none":"#eafaf1"}
            c = colors.get(str(row.get("risk_level","")).upper(), "#ffffff")
            return [f"background-color:{c}"] * len(row)

        styled = (display_df[show_cols]
                  .style.apply(_row_color, axis=1)
                  .format({"attack_probability": "{:.1%}"}))
        st.dataframe(styled, width="stretch", height=420)

        # ── Attack explanation panel ────────────────────────────────────────
        if n_attack > 0:
            st.markdown("---")
            st.subheader("What do these attacks mean?")
            shown = set()
            for _, row in result_df[result_df["prediction"] == 1].iterrows():
                fam = row.get("attack_family", "Unknown")
                if fam not in shown and fam != "Normal":
                    shown.add(fam)
                    sev  = str(row.get("severity", "medium"))
                    desc = str(row.get("attack_description",
                                       nids.FAMILY_DESCRIPTIONS.get(fam, "")))
                    _sev_box(sev, f"**{fam} attack** — {desc}")
                if len(shown) >= 6:
                    break

        # ── Download ────────────────────────────────────────────────────────
        st.markdown("---")
        csv_out = result_df.to_csv(index=False)
        st.download_button(
            "⬇️ Download full results as CSV",
            data=csv_out,
            file_name="cybershield_scan_results.csv",
            mime="text/csv",
            width="stretch",
        )

    except ValueError as e:
        st.error(f"Could not process file: {e}")
    except Exception as e:
        st.error(f"Scan failed: {e}")
        st.exception(e)


# ═════════════════════════════════════════════════════════════════════════════
# 📋  TRAINING HISTORY
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📋 Training History":
    st.subheader("📋 Training History")
    st.markdown(
        "Every training run is automatically saved here. This lets you track "
        "how the model improves as you train on different datasets or settings."
    )

    runs = nids.list_training_runs()
    if not runs:
        st.info("No training runs recorded yet. Train a model to see history here.")
    else:
        # Summary table
        rows = []
        for r in runs:
            rows.append({
                "Run ID":    r.get("run_id", "—"),
                "Timestamp": r.get("timestamp", "—"),
                "Dataset":   r.get("dataset_type", "—"),
                "Features":  r.get("n_features", "—"),
                "Accuracy":  f"{r['metrics'].get('Accuracy', 0):.1%}",
                "Detection": f"{r['metrics'].get('Recall', 0):.1%}",
                "Precision": f"{r['metrics'].get('Precision', 0):.1%}",
                "F1-score":  f"{r['metrics'].get('F1-score', 0):.1%}",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch")

        st.markdown("---")
        st.subheader("Detailed run view")
        run_ids = [r.get("run_id", f"run_{i}") for i, r in enumerate(runs)]
        sel = st.selectbox("Select a run", run_ids)
        sel_run = next((r for r in runs if r.get("run_id") == sel), None)
        if sel_run:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Dataset:** {sel_run.get('dataset_type')}")
                st.markdown(f"**Feature selection:** {sel_run.get('feature_selection')}")
                st.markdown(f"**Features used:** {sel_run.get('n_features')}")
                st.markdown(f"**Detection threshold:** {sel_run.get('decision_threshold', 0.5)}")
            with col2:
                for k, v in sel_run.get("metrics", {}).items():
                    st.metric(k, f"{v:.4f}")


# ═════════════════════════════════════════════════════════════════════════════
# ℹ️  ABOUT
# ═════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.subheader("ℹ️ About CyberShield NIDS")
    art = _load_artifacts_safe()

    tab1, tab2, tab3 = st.tabs(["System Info", "Loaded Model", "Attack Reference"])

    with tab1:
        st.markdown("""
### CyberShield NIDS — Technical Overview

**CyberShield** is a Machine Learning-based Network Intrusion Detection System (NIDS)
that classifies network connections as normal or malicious using a Random Forest classifier.

#### Supported datasets
| Dataset | Description |
|---|---|
| NSL-KDD (.txt) | 125,973 training connections, 22,544 test connections, 41 features |
| NSL-KDD (.arff) | Same data in ARFF format |
| CICIDS2017 (.csv) | 2.8M real network connections captured over 5 days, 78 features |
| Custom CSV/TXT/ARFF | Any labeled dataset with a configurable label column |

#### How the model works
1. **Feature selection** — identifies the network measurements most useful for attack detection
2. **Preprocessing** — normalizes numbers, encodes categories
3. **Random Forest** — an ensemble of decision trees, each voting on whether a connection is an attack
4. **Threshold** — adjustable sensitivity for the attack/normal decision boundary

#### Key design decisions
- `class_weight="balanced"` ensures attacks (a minority class) are not ignored
- Features selected BEFORE encoding the test set — prevents data leakage
- NSL-KDD uses its official train/test split (KDDTest+ contains attack types not in training — a deliberate benchmark)
- All artifacts (model + preprocessor + feature list) saved together so predictions are always consistent
        """)

    with tab2:
        if art is None:
            st.info("No model loaded yet.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Model configuration**")
                st.json(art.model.get_params())
            with c2:
                st.markdown("**Pipeline settings**")
                st.markdown(f"- Dataset: `{art.dataset_type}`")
                st.markdown(f"- Feature selection: `{art.feature_selection_method}`")
                st.markdown(f"- Features used: {len(art.selected_features)}")
                st.markdown(f"- Encoded feature space: {len(art.encoded_feature_names)}")
                st.markdown(f"- Decision threshold: {art.decision_threshold}")
                st.markdown("**Training metrics**")
                for k, v in art.metrics.items():
                    st.metric(k, f"{v:.4f}")
            st.markdown("**Selected features**")
            st.write(", ".join(f"`{f}`" for f in art.selected_features))

    with tab3:
        st.markdown("### Known attack type reference")
        rows = []
        for key, info in nids.ATTACK_KNOWLEDGE.items():
            if key not in ("normal", "benign"):
                rows.append({
                    "Attack name":  key,
                    "Family":       info["family"],
                    "Severity":     info["severity"],
                    "Description":  info["desc"],
                })
        ref_df = pd.DataFrame(rows)
        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        ref_df["_sev_order"] = ref_df["Severity"].map(sev_order).fillna(9)
        ref_df = ref_df.sort_values("_sev_order").drop(columns=["_sev_order"])
        st.dataframe(ref_df, width="stretch", height=500)
