from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
df = df.sort_values("Time").reset_index(drop=True)
text = pd.read_csv(ROOT / "data" / "processed" / "text.csv")
df = df.merge(text, on="txn_id")

# the sample comes from the test period, so the models have never seen these rows
test = df.iloc[int(len(df) * 0.8):]
fraud = test[test["Class"] == 1]
normal = test[test["Class"] == 0].sample(2000 - len(fraud), random_state=42)
sample = pd.concat([fraud, normal]).sort_values("Time")
sample.to_csv(ROOT / "data" / "sample_transactions.csv", index=False)

# hourly fraud rate from the FULL data
hourly = df.groupby("hour_of_day")["Class"].agg(txns="count", frauds="sum").reset_index()
hourly["fraud_pct"] = (100 * hourly["frauds"] / hourly["txns"]).round(3)
hourly.to_csv(ROOT / "data" / "hourly_fraud.csv", index=False)

print("Sample:", sample.shape, "| frauds:", sample["Class"].sum())