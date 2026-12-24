from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"

LOG_COLS = ["Amount", "avg_amount_last_100", "amount_ratio"]
SCALE_COLS = ["Amount", "avg_amount_last_100", "amount_ratio",
              "txns_last_60s", "hour_of_day"]

# Weights are fixed in advance (not tuned on the test set). They add up to 1.
WEIGHTS = {"xgb": 0.60, "nn": 0.15, "ae": 0.15, "iso": 0.05, "nlp": 0.05}
# below 0.30 = Low, 0.30 to 0.70 = Medium, 0.70 and above = High
LEVELS = (0.30, 0.70)


def load_models():
    import keras
    m = {
        "scaler": joblib.load(MODELS / "scaler.joblib"),
        "feature_cols": joblib.load(MODELS / "feature_cols.joblib"),
        "xgb": joblib.load(MODELS / "xgb.joblib"),
        "iso": joblib.load(MODELS / "iso.joblib"),
        "ae": keras.models.load_model(str(MODELS / "autoencoder.keras")),
        "nn": keras.models.load_model(str(MODELS / "nn.keras")),
        "tfidf": joblib.load(MODELS / "tfidf.joblib"),
        "nlp": joblib.load(MODELS / "nlp_model.joblib"),
    }
    refs = MODELS / "score_refs.joblib"
    m["refs"] = joblib.load(refs) if refs.exists() else None
    return m


def prepare(raw, models):
    """raw = rows from features.csv. Returns the scaled model input."""
    X = raw[models["feature_cols"]].copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    X[SCALE_COLS] = models["scaler"].transform(X[SCALE_COLS])
    return X


def raw_anomaly_scores(X, models):
    iso = -models["iso"].score_samples(X)
    recon = models["ae"].predict(X.values.astype("float32"),
                                 batch_size=2048, verbose=0)
    ae = ((X.values - recon) ** 2).mean(axis=1)
    return iso, ae


def anomaly_signal(scores, ref_sorted):
    """0 = looks normal, 1 = more unusual than 100% of normal training data.
    Only the top 5% most unusual start to count."""
    pct = np.searchsorted(ref_sorted, scores, side="right") / len(ref_sorted)
    return np.clip((pct - 0.95) / 0.05, 0, 1)


def component_scores(raw, models, text):
    X = prepare(raw, models)
    iso_raw, ae_raw = raw_anomaly_scores(X, models)
    refs = models["refs"]

    out = pd.DataFrame(index=raw.index)
    out["xgb"] = models["xgb"].predict_proba(X)[:, 1]
    out["nn"] = models["nn"].predict(X.values.astype("float32"),
                                     batch_size=2048, verbose=0).ravel()
    out["ae"] = anomaly_signal(ae_raw, refs["ae"])
    out["iso"] = anomaly_signal(iso_raw, refs["iso"])
    out["nlp"] = models["nlp"].predict_proba(models["tfidf"].transform(list(text)))[:, 1]

    out["risk_score"] = sum(WEIGHTS[k] * out[k] for k in WEIGHTS)
    out["risk_level"] = pd.cut(out["risk_score"],
                               [-0.01, LEVELS[0], LEVELS[1], 1.01],
                               labels=["Low", "Medium", "High"])
    return out


def load_features():
    df = pd.read_csv(BASE / "data" / "processed" / "features.csv")
    return df.sort_values("Time").reset_index(drop=True)


def build_references(models):
    """Learn what 'normal' scores look like, from normal TRAINING rows only."""
    df = load_features()
    train = df.iloc[: int(len(df) * 0.8)]
    normal = train[train["Class"] == 0]
    X = prepare(normal, models)
    iso_raw, ae_raw = raw_anomaly_scores(X, models)
    refs = {"iso": np.sort(iso_raw), "ae": np.sort(ae_raw)}
    joblib.dump(refs, MODELS / "score_refs.joblib")
    models["refs"] = refs
    print("Saved score_refs.joblib")


def evaluate(models):
    df = load_features()
    test = df.iloc[int(len(df) * 0.8):].copy()
    text = pd.read_csv(BASE / "data" / "processed" / "text.csv").set_index("txn_id")["text"]

    scores = component_scores(test, models, test["txn_id"].map(text))
    y = test["Class"].values

    print("\n            PR-AUC  ROC-AUC")
    for col in ["xgb", "nn", "ae", "iso", "nlp", "risk_score"]:
        print(f"{col:11s} {average_precision_score(y, scores[col]):.3f}   "
              f"{roc_auc_score(y, scores[col]):.3f}")

    table = pd.crosstab(scores["risk_level"], y)
    table.columns = ["normal", "fraud"]
    total = (table["normal"] + table["fraud"]).clip(lower=1)
    table["fraud_%"] = (100 * table["fraud"] / total).round(2)
    print("\nTransactions per risk level (test set):")
    print(table)

    out = scores.copy()
    out.insert(0, "txn_id", test["txn_id"].values)
    out.insert(1, "Class", y)
    out.to_csv(BASE / "data" / "processed" / "test_scores.csv", index=False)
    print("\nSaved data/processed/test_scores.csv")


if __name__ == "__main__":
    models = load_models()
    build_references(models)
    evaluate(models)