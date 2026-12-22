from pathlib import Path
import pandas as pd, numpy as np, joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
import keras
from keras import layers

BASE = Path(__file__).resolve().parent.parent
(BASE / "models").mkdir(exist_ok=True)
(BASE / "reports").mkdir(exist_ok=True)

df = pd.read_csv(BASE / "data" / "processed" / "features.csv")
df = df.sort_values("Time").reset_index(drop=True)

split = int(len(df) * 0.8)
train = df.iloc[:split].copy()
test = df.iloc[split:].copy()

feature_cols = [c for c in df.columns if c not in ["txn_id", "Time", "Class"]]
for d in (train, test):
    d["Amount"] = np.log1p(d["Amount"])
    d["avg_amount_last_100"] = np.log1p(d["avg_amount_last_100"])
    d["amount_ratio"] = np.log1p(d["amount_ratio"])

scale_cols = ["Amount", "avg_amount_last_100", "amount_ratio",
              "txns_last_60s", "hour_of_day"]
scaler = StandardScaler()
train[scale_cols] = scaler.fit_transform(train[scale_cols])
test[scale_cols] = scaler.transform(test[scale_cols])

X_train, y_train = train[feature_cols], train["Class"]
X_test, y_test = test[feature_cols], test["Class"]
X_train_normal = X_train[y_train == 0]
print("Normal training rows:", X_train_normal.shape)

# Isolation Forest
iso = IsolationForest(n_estimators=200, contamination=0.002,
                      n_jobs=-1, random_state=42)
iso.fit(X_train_normal)
s_iso = -iso.score_samples(X_test)
print("\nIsolation Forest  PR-AUC:", round(average_precision_score(y_test, s_iso), 3),
      "| ROC-AUC:", round(roc_auc_score(y_test, s_iso), 3))
joblib.dump(iso, BASE / "models" / "iso.joblib")

# Autoencoder
tf.random.set_seed(42)
n_features = X_train_normal.shape[1]

inp = keras.Input(shape=(n_features,))
x = layers.Dense(24, activation="relu")(inp)
x = layers.Dense(12, activation="relu")(x)
code = layers.Dense(6, activation="relu")(x)
x = layers.Dense(12, activation="relu")(code)
x = layers.Dense(24, activation="relu")(x)
out = layers.Dense(n_features, activation="linear")(x)

autoencoder = keras.Model(inp, out)
autoencoder.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")

early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                      restore_best_weights=True)
history = autoencoder.fit(
    X_train_normal.values.astype("float32"),
    X_train_normal.values.astype("float32"),
    epochs=40, batch_size=512, validation_split=0.1,
    callbacks=[early], verbose=2)

plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Autoencoder training")
plt.savefig(BASE / "reports" / "autoencoder_training.png", bbox_inches="tight")
plt.close()

recon = autoencoder.predict(X_test.values.astype("float32"), batch_size=2048)
s_ae = ((X_test.values - recon) ** 2).mean(axis=1)
print("\nAutoencoder  PR-AUC:", round(average_precision_score(y_test, s_ae), 3),
      "| ROC-AUC:", round(roc_auc_score(y_test, s_ae), 3))
print("Mean error normal:", round(s_ae[y_test.values == 0].mean(), 3))
print("Mean error fraud: ", round(s_ae[y_test.values == 1].mean(), 3))

autoencoder.save(BASE / "models" / "autoencoder.keras")
joblib.dump((float(s_ae.min()), float(s_ae.max())), BASE / "models" / "ae_range.joblib")

# Neural network classifier
cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
cw = {0: cw[0], 1: cw[1]}

nn = keras.Sequential([
    layers.Input(shape=(n_features,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),
])
nn.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
nn.fit(X_train.values.astype("float32"), y_train.values,
       epochs=15, batch_size=512, validation_split=0.1,
       class_weight=cw, verbose=2)

p_nn = nn.predict(X_test.values.astype("float32"), batch_size=2048).ravel()
print("\nNeural net  PR-AUC:", round(average_precision_score(y_test, p_nn), 3),
      "| ROC-AUC:", round(roc_auc_score(y_test, p_nn), 3))
nn.save(BASE / "models" / "nn.keras")