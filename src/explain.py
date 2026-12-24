import os
import json
import numpy as np
import pandas as pd
import requests
import shap
from dotenv import load_dotenv

from risk_score import BASE, load_models, prepare, component_scores

load_dotenv(BASE / ".env")

NAMES = {
    "Amount": "transaction amount",
    "avg_amount_last_100": "recent average amount",
    "amount_ratio": "amount compared with the recent average",
    "txns_last_60s": "number of transactions in the last minute",
    "hour_of_day": "time of day",
    "anonymized_pattern": "anonymized behavior pattern",
}


def shap_factors(X_row, explainer, top_n=3):
    """Top factors. The 28 anonymous V columns are grouped into one factor."""
    sv = explainer.shap_values(X_row)[0]
    s = pd.Series(sv, index=X_row.columns)
    v_cols = [c for c in X_row.columns if c.startswith("V")]
    grouped = s.drop(v_cols)
    grouped["anonymized_pattern"] = s[v_cols].sum()
    order = grouped.abs().sort_values(ascending=False).index
    return grouped[order].head(top_n)


def describe(name, row):
    if name == "Amount":
        return f"the amount is {row['Amount']:.2f}"
    if name == "avg_amount_last_100":
        return f"the recent average amount is {row['avg_amount_last_100']:.2f}"
    if name == "amount_ratio":
        r = row["amount_ratio"]
        if r < 0.5:
            return f"the amount is very small ({r:.2f}x the recent average)"
        if r > 2:
            return f"the amount is {r:.1f}x the recent average"
        return f"the amount is about the same as the recent average ({r:.1f}x)"
    if name == "txns_last_60s":
        return f"there were {int(row['txns_last_60s'])} other transactions in the previous 60 seconds"
    if name == "hour_of_day":
        return f"it happened around hour {int(row['hour_of_day'])} of the data's 24-hour cycle"
    return "the anonymized behavior pattern"


def build_facts(row, scores, factors, text):
    return {
        "risk_level": str(scores["risk_level"]),
        "risk_score": round(float(scores["risk_score"]), 2),
        "factors": [
            {"what": describe(n, row),
             "effect": "raises risk" if v > 0 else "lowers risk"}
            for n, v in factors.items()
        ],
        "looks_very_unusual_compared_with_normal_transactions":
            bool(scores["ae"] > 0.5 or scores["iso"] > 0.5),
        "customer_note": text,
        "customer_note_looks_suspicious": bool(scores["nlp"] > 0.5),
    }


def template_explanation(f):
    parts = [f"{f['risk_level']} risk (score {f['risk_score']:.2f})."]
    reasons = [f"{x['what']} ({x['effect']})" for x in f["factors"]]
    parts.append("Main factors: " + "; ".join(reasons) + ".")
    if f["looks_very_unusual_compared_with_normal_transactions"]:
        parts.append("It also looks very unusual compared with normal transactions.")
    if f["customer_note_looks_suspicious"]:
        parts.append(f"The customer note looks suspicious: \"{f['customer_note']}\".")
    return " ".join(parts)


def llm_explanation(facts, fallback):
    key = os.getenv("LLM_API_KEY")
    url = os.getenv("LLM_API_URL")
    model = os.getenv("LLM_MODEL")
    if not (key and url and model):
        return fallback, "template"

    prompt = (
        "You help a bank fraud analyst. Using ONLY the facts below, write 2 or 3 "
        "plain sentences explaining why this transaction got its risk level. "
        "Do not invent any detail. Do not use technical terms like SHAP, model "
        "names or feature names.\n\nFacts:\n" + json.dumps(facts, indent=2)
    )
    try:
        r = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "temperature": 0.2,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip(), "llm"
    except Exception as e:
        return fallback, f"template (LLM failed: {e.__class__.__name__})"


def explain_transaction(raw, text, models, explainer):
    """raw = ONE row (DataFrame) from features.csv, text = its note."""
    scores = component_scores(raw, models, [text]).iloc[0]
    X = prepare(raw, models)
    factors = shap_factors(X, explainer)
    facts = build_facts(raw.iloc[0], scores, factors, text)
    fallback = template_explanation(facts)
    explanation, source = llm_explanation(facts, fallback)
    return {"scores": scores, "facts": facts,
            "explanation": explanation, "source": source}


if __name__ == "__main__":
    models = load_models()
    explainer = shap.TreeExplainer(models["xgb"])

    feats = pd.read_csv(BASE / "data" / "processed" / "features.csv").set_index("txn_id", drop=False)
    text = pd.read_csv(BASE / "data" / "processed" / "text.csv").set_index("txn_id")["text"]
    ts = pd.read_csv(BASE / "data" / "processed" / "test_scores.csv")

    fraud, normal = ts[ts["Class"] == 1], ts[ts["Class"] == 0]
    picks = {
        "FRAUD, caught (highest risk)": fraud.nlargest(1, "risk_score")["txn_id"].iloc[0],
        "FRAUD, missed (lowest risk)": fraud.nsmallest(1, "risk_score")["txn_id"].iloc[0],
        "NORMAL, false alarm (highest risk)": normal.nlargest(1, "risk_score")["txn_id"].iloc[0],
        "NORMAL, typical": normal.sample(1, random_state=1)["txn_id"].iloc[0],
    }

    for label, tid in picks.items():
        res = explain_transaction(feats.loc[[tid]], text[tid], models, explainer)
        print(f"\n=== {label} | txn_id {tid} ===")
        print(res["explanation"])
        print(f"[explanation source: {res['source']}]")