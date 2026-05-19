import pandas as pd
import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ==================================================
# CONFIG (MATCHES YOUR STRUCTURE)
# ==================================================
CSV_DIR = "data"
OUTPUT_DIR = "data_splits_25_28"

CLIENT_BATTERIES = ["B0025", "B0026", "B0027"]
GLOBAL_TEST_BATTERY = "B0028"

GV_RATIO = 0.20
LOCAL_TRAIN_RATIO = 0.64
LOCAL_VAL_RATIO   = 0.20
LOCAL_TEST_RATIO  = 0.16

EXPECTED_COLS = [
    'cycle', 'ambient_temperature', 'capacity',
    'voltage_measured', 'current_measured',
    'temperature_measured', 'current_load',
    'voltage_load', 'time', 'RUL'
]

# ==================================================
def verify_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")

    df = pd.read_csv(path)

    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"{path} missing columns {missing}")

    return df.sort_values("cycle").reset_index(drop=True)

# ==================================================
def split_global_and_local(df):
    cycles = df.cycle.unique()
    gv_n = max(1, int(GV_RATIO * len(cycles)))

    gv_cycles = cycles[-gv_n:]
    local_cycles = cycles[:-gv_n]

    return (
        df[df.cycle.isin(local_cycles)],
        df[df.cycle.isin(gv_cycles)]
    )

def split_local(df):
    cycles = df.cycle.unique()
    n = len(cycles)

    t = int(LOCAL_TRAIN_RATIO * n)
    v = t + int(LOCAL_VAL_RATIO * n)

    return (
        df[df.cycle.isin(cycles[:t])],
        df[df.cycle.isin(cycles[t:v])],
        df[df.cycle.isin(cycles[v:])]
    )

# ==================================================
def create_dirs():
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    for i in range(1, 4):
        for s in ["train", "val", "local_test"]:
            Path(f"{OUTPUT_DIR}/client_{i}/{s}").mkdir(parents=True, exist_ok=True)

    Path(f"{OUTPUT_DIR}/global_val").mkdir(exist_ok=True)
    Path(f"{OUTPUT_DIR}/global_test/{GLOBAL_TEST_BATTERY}").mkdir(parents=True, exist_ok=True)

# ==================================================
def main():
    create_dirs()

    for idx, bid in enumerate(CLIENT_BATTERIES, 1):
        df = verify_csv(f"{CSV_DIR}/{bid}_discharge.csv")

        local_df, gv_df = split_global_and_local(df)
        tr, va, te = split_local(local_df)

        tr.to_csv(f"{OUTPUT_DIR}/client_{idx}/train/{bid}_train.csv", index=False)
        va.to_csv(f"{OUTPUT_DIR}/client_{idx}/val/{bid}_val.csv", index=False)
        te.to_csv(f"{OUTPUT_DIR}/client_{idx}/local_test/{bid}_local_test.csv", index=False)
        gv_df.to_csv(f"{OUTPUT_DIR}/global_val/{bid}_global_val.csv", index=False)

    gdf = verify_csv(f"{CSV_DIR}/{GLOBAL_TEST_BATTERY}_discharge.csv")
    gdf.to_csv(
        f"{OUTPUT_DIR}/global_test/{GLOBAL_TEST_BATTERY}/{GLOBAL_TEST_BATTERY}_test.csv",
        index=False
    )

    print("✅ Splitting complete")

if __name__ == "__main__":
    main()
