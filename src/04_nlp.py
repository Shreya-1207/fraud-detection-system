from pathlib import Path
import pandas as pd, numpy as np, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parent.parent
(BASE / "models").mkdir(exist_ok=True)

df = pd.read_csv(BASE / "data" / "processed" / "features.csv")
df = df.sort_values("Time").reset_index(drop=True)

rng = np.random.default_rng(42)

normal_texts = [
    "grocery store purchase", "monthly subscription payment", "fuel station payment",
    "restaurant dinner bill", "online shopping order delivered", "pharmacy purchase",
    "electricity bill payment", "movie ticket booking", "taxi ride payment",
    "coffee shop purchase", "mobile recharge", "bookstore purchase"]
fraud_texts = [
    "i did not make this transaction", "unknown merchant charge overseas",
    "card used without my permission", "multiple rapid payments unrecognized",
    "suspicious high value electronics purchase", "gift card purchase unauthorized",
    "charge from unfamiliar website", "card stolen and used abroad"]

def make_text(label):
    use_fraud_style = (rng.random() < 0.8) if label == 1 else (rng.random() < 0.03)
    pool = fraud_texts if use_fraud_style else normal_texts
    return rng.choice(pool)

df["text"] = df["Class"].apply(make_text)

split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
Xt_train = tfidf.fit_transform(train["text"])
Xt_test = tfidf.transform(test["text"])

nlp = LogisticRegression(class_weight="balanced", max_iter=1000)
nlp.fit(Xt_train, train["Class"])

p_nlp = nlp.predict_proba(Xt_test)[:, 1]
print("NLP  PR-AUC:", round(average_precision_score(test["Class"], p_nlp), 3),
      "| ROC-AUC:", round(roc_auc_score(test["Class"], p_nlp), 3))

joblib.dump(tfidf, BASE / "models" / "tfidf.joblib")
joblib.dump(nlp, BASE / "models" / "nlp_model.joblib")
df[["txn_id", "text"]].to_csv(BASE / "data" / "processed" / "text.csv", index=False)
print("Saved models and text.csv")