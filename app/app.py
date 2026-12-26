import sys
from pathlib import Path

import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from risk_score import load_models, component_scores  # noqa: E402
from explain import explain_transaction  # noqa: E402

st.set_page_config(page_title="Fraud Detection System", layout="wide")
COLORS = {"Low": "green", "Medium": "orange", "High": "red"}
LEVELS = ["Low", "Medium", "High"]


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    models = load_models()
    return models, shap.TreeExplainer(models["xgb"])


@st.cache_data
def load_sample():
    return pd.read_csv(ROOT / "data" / "sample_transactions.csv")


@st.cache_data(show_spinner="Scoring transactions...")
def score_all(df):
    models, _ = get_models()
    s = component_scores(df, models, df["text"])
    s["risk_level"] = s["risk_level"].astype(str)
    return s


@st.cache_data(show_spinner="Analyzing transaction...")
def explain_cached(key, _raw, text):
    # key (the row's values) decides when to reuse a result; _raw is not hashed
    models, explainer = get_models()
    return explain_transaction(_raw, text, models, explainer)


models, explainer = get_models()

st.title("Credit Card Fraud Detection System")
st.caption("Combines XGBoost, a neural network, an autoencoder, Isolation Forest "
           "and a text model into one risk score, then explains it in plain language.")

# ---------- choose data ----------
mode = st.sidebar.radio("Data", ["Sample transactions", "Upload a CSV"])
if mode == "Sample transactions":
    data = load_sample()
    st.sidebar.info("2,000 transactions from the test period (never seen in training). "
                    "All 75 frauds are included, so fraud is much more common here "
                    "(3.75%) than in real life (0.17%).")
else:
    up = st.sidebar.file_uploader("CSV file", type="csv")
    if up is None:
        st.info("Upload a CSV with the same columns as data/sample_transactions.csv.")
        st.stop()
    data = pd.read_csv(up)
    if len(data) > 5000:
        st.warning("Only the first 5,000 rows are used.")
        data = data.head(5000)
    if "text" not in data.columns:
        data["text"] = "no note"
    if "txn_id" not in data.columns:
        data.insert(0, "txn_id", range(len(data)))
    missing = [c for c in models["feature_cols"] if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

data = data.reset_index(drop=True)
scores = score_all(data)
result = scores.copy()
result.insert(0, "txn_id", data["txn_id"])
if "Class" in data.columns:
    result["actual"] = data["Class"].map({0: "normal", 1: "fraud"})

tab1, tab2, tab3 = st.tabs(["Analyze transactions", "Fraud trends", "About"])

# ---------- tab 1 ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    for col, lvl in zip((c1, c2, c3), ["High", "Medium", "Low"]):
        col.metric(f"{lvl} risk", int((result["risk_level"] == lvl).sum()))

    levels = st.multiselect("Show risk levels", LEVELS, default=["High", "Medium"])
    ordered = result[result["risk_level"].isin(levels)].sort_values("risk_score", ascending=False)

    if ordered.empty:
        st.warning("No transactions in the selected levels.")
    else:
        with st.expander(f"Table of {len(ordered)} transactions (top 50 shown)"):
            st.dataframe(ordered.head(50).round(3), use_container_width=True)

        i = st.selectbox(
            "Pick a transaction to explain",
            ordered.index,
            format_func=lambda k: f"#{result.at[k, 'txn_id']} | "
                                  f"{result.at[k, 'risk_level']} | "
                                  f"score {result.at[k, 'risk_score']:.2f}",
        )

        res = explain_cached(data.iloc[i].to_json(), data.iloc[[i]], data.at[i, "text"])
        level = str(res["scores"]["risk_level"])

        left, right = st.columns([2, 1])
        with left:
            st.markdown(f"### Risk level: :{COLORS[level]}[{level}]  "
                        f"(score {float(res['scores']['risk_score']):.2f})")
            st.write(res["explanation"])
            st.caption(f"Explanation written by: {res['source']}")
            st.write(f"**Customer note:** {data.at[i, 'text']}")
            if "actual" in result.columns:
                st.caption(f"Actual label (for demo only): {result.at[i, 'actual']}")
        with right:
            st.write("**Score from each model (0 to 1)**")
            parts = res["scores"][["xgb", "nn", "ae", "iso", "nlp"]].astype(float)
            parts.index = ["XGBoost", "Neural net", "Autoencoder",
                           "Isolation Forest", "Text model"]
            st.bar_chart(parts)

# ---------- tab 2 ----------
with tab2:
    st.subheader("Fraud rate by hour (full dataset)")
    hourly = pd.read_csv(ROOT / "data" / "hourly_fraud.csv")
    st.bar_chart(hourly.set_index("hour_of_day")["fraud_pct"])
    st.caption("Hour is counted from the start of the data, not a real clock time. "
               "Hour 2 has the highest rate (about 1.7%).")

    st.subheader("Risk levels in the current data")
    st.bar_chart(result["risk_level"].value_counts().reindex(LEVELS).fillna(0))
    if "actual" in result.columns:
        table = pd.crosstab(result["risk_level"], result["actual"]).reindex(LEVELS)
        st.dataframe(table, use_container_width=True)

# ---------- tab 3 ----------
with tab3:
    st.markdown("""
**How it works**
1. Each transaction is scored by five models. XGBoost counts most (60%), then the
   neural network (15%), autoencoder (15%), Isolation Forest (5%) and text model (5%).
2. The scores are combined: below 0.30 is Low, 0.30 to 0.70 is Medium, 0.70 and above is High.
3. SHAP finds which factors pushed the score up or down. An LLM (or a built-in template
   if no key is set) turns them into a short explanation.

**Test results (75 frauds in the test set)**

| Score | PR-AUC | ROC-AUC |
|---|---|---|
| XGBoost | 0.801 | 0.989 |
| Neural net | 0.793 | 0.985 |
| Autoencoder | 0.307 | 0.899 |
| Isolation Forest | 0.030 | 0.884 |
| Text model | 0.025 | 0.883 |
| Combined risk score | 0.812 | 0.991 |

**Limits**
- 28 of the features are anonymized, so explanations about them stay vague.
- The customer notes are synthetic (generated by rules), not real data.
- The test set has only 75 frauds, so small differences between models are not reliable.
- About 17% of frauds were scored Low and missed.
""")