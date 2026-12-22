from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
(BASE / "reports").mkdir(exist_ok=True)

df = pd.read_csv(BASE / "data" / "processed" / "features.csv")
print("Shape:", df.shape)

# data quality
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.drop(columns="txn_id").duplicated().sum())

# class imbalance
counts = df["Class"].value_counts()
print("\n", counts)
print("Fraud %:", round(100 * counts[1] / len(df), 3))
counts.plot(kind="bar", color=["steelblue", "crimson"])
plt.title("Class distribution (0 = normal, 1 = fraud)")
plt.ylabel("Transactions")
plt.xticks(rotation=0)
plt.savefig(BASE / "reports" / "class_distribution.png", bbox_inches="tight")
plt.close()

# amount distribution
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["Amount"], bins=50, ax=ax[0])
ax[0].set_title("Amount (raw): heavily skewed")
sns.histplot(np.log1p(df["Amount"]), bins=50, ax=ax[1])
ax[1].set_title("Amount (log scale)")
plt.savefig(BASE / "reports" / "amount_distribution.png", bbox_inches="tight")
plt.close()
print("\n", df.groupby("Class")["Amount"].describe().round(2))

# outliers (IQR)
q1, q3 = df["Amount"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
outliers = df[df["Amount"] > upper]
print("\nUpper limit:", round(upper, 2))
print("Outliers:", len(outliers), f"({100*len(outliers)/len(df):.1f}%)")
print("Fraud among outliers:", outliers["Class"].sum())

# hypothesis test: fraud vs normal amount
fraud = df.loc[df["Class"] == 1, "Amount"]
normal = df.loc[df["Class"] == 0, "Amount"]
u, p = stats.mannwhitneyu(fraud, normal, alternative="two-sided")
print("\nMann-Whitney U p-value:", p)
print("Median fraud:", fraud.median(), "| Median normal:", normal.median())

# correlation with fraud
corr = df.drop(columns="txn_id").corr()["Class"].drop("Class").sort_values()
print("\nMost negative:\n", corr.head(8))
print("\nMost positive:\n", corr.tail(8))
corr.plot(kind="barh", figsize=(7, 9))
plt.title("Correlation of each feature with Class")
plt.savefig(BASE / "reports" / "correlation.png", bbox_inches="tight")
plt.close()

# hour-of-day test
table = pd.crosstab(df["hour_of_day"], df["Class"])
chi2, p, dof, _ = stats.chi2_contingency(table)
print("\nChi-square p-value (hour vs fraud):", p)