import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

# ================= CONFIG =================

BASE_PATH = Path("data_splits_25_28")
OUT_DIR = Path("processed_data_25_28")
OUT_DIR.mkdir(exist_ok=True)

CLIENTS = ["client_1", "client_2", "client_3"]

WINDOW = 30

FEATURES = [
    "capacity",
    "ambient_temperature",
    "voltage_measured",
    "current_measured",
    "temperature_measured",
    "current_load",
    "voltage_load"
]

TARGET = "RUL"

# ================= HELPERS =================

def load_csv(p):
    return pd.read_csv(list(p.glob("*.csv"))[0]).reset_index(drop=True)

def windowize(df):
    X, y = [], []
    for i in range(WINDOW - 1, len(df)):
        X.append(df[FEATURES].iloc[i-WINDOW+1:i+1].values)
        y.append(df[TARGET].iloc[max(0, i-2):i+1].mean())
    return np.array(X), np.array(y)

# ================= GLOBAL SCALER =================

frames = []
for c in CLIENTS:
    frames.append(load_csv(BASE_PATH / c / "train")[FEATURES])

scaler = MinMaxScaler()
scaler.fit(pd.concat(frames, ignore_index=True))

client_max_rul = {}

# ================= CLIENT DATA =================

for c in CLIENTS:
    tr = load_csv(BASE_PATH / c / "train")
    va = load_csv(BASE_PATH / c / "val")
    te = load_csv(BASE_PATH / c / "local_test")

    max_rul = tr[TARGET].max()
    client_max_rul[c] = max_rul

    for df in [tr, va, te]:
        df[FEATURES] = scaler.transform(df[FEATURES])
        df[TARGET] /= max_rul

    Xtr, ytr = windowize(tr)
    Xva, yva = windowize(va)
    Xte, yte = windowize(te)

    np.savez(
        OUT_DIR / f"{c}_data.npz",
        X_train=Xtr, y_train=ytr,
        X_val=Xva, y_val=yva,
        X_test=Xte, y_test=yte,
        max_rul=max_rul
    )

# ================= GLOBAL VAL / TEST =================

gv = pd.concat(
    [pd.read_csv(f) for f in (BASE_PATH / "global_val").glob("*.csv")],
    ignore_index=True
)

gt = load_csv(BASE_PATH / "global_test" / "B0028")

for c in CLIENTS:
    for df in [gv, gt]:
        df[FEATURES] = scaler.transform(df[FEATURES])
        df[TARGET] /= client_max_rul[c]

    np.savez(OUT_DIR / f"{c}_global_val.npz", X=windowize(gv)[0], y=windowize(gv)[1])
    np.savez(OUT_DIR / f"{c}_global_test.npz", X=windowize(gt)[0], y=windowize(gt)[1])

print("✅ Algorithm preprocessing complete")
