import warnings; warnings.simplefilter("ignore")
"""Feature engineering for Empty Room Energy Detection (AVISHKAR 2026).

RULES ENFORCED HERE
- Rows are sorted by (room_id, timestamp) before any lag/rolling feature.
- A new 'block' starts whenever the gap between consecutive rows of a room is not 5 minutes,
  so lag/rolling windows never jump across holidays/weekends/missing days.
- All lag/rolling windows look BACKWARD only (no future observations).
- occupant_count / occupant_presence are never used as inputs.
"""
import numpy as np
import pandas as pd

TARGET = "occupant_presence"
LEAK_COLS = ["occupant_count", "occupant_presence"]

ROOM_TYPE_MAP = {"Lecture room": 0, "Office space": 1, "Library space": 2}

# groups of raw columns (used for ablation experiments)
LIGHT_COLS = ["lighting_energy", "illuminance"]
HVAC_COLS = ["chilled_water_energy", "fcu_fan_energy", "ahu_fan_energy", "temp_setpoint",
             "fcu_fan_speed", "ahu_fan_speed", "supply_air_flow", "damper_position",
             "cooling_coil_valve_position", "cooling_coil_valve_command", "offcoil_air_temp",
             "offcoil_temp_setpoint", "pressure_across_filter", "supply_air_humidity",
             "supply_air_pressure", "supply_air_temperature"]
# weather columns that behave like a "date fingerprint" (same value for every room at a time)
RISKY_WEATHER = ["rainfall_raw", "barometric_pressure", "wind_direction", "wind_speed",
                 "outdoor_co2", "outdoor_relative_humidity", "dry_bulb_temp",
                 "global_horizontal_solar_radiation"]


def load_data(train_path, test_path):
    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)
    for d in (tr, te):
        d["ts"] = pd.to_datetime(d["timestamp"].str[:19])  # local Singapore time (+08:00)
    return tr, te


def add_blocks(df):
    """Sort by room/time and create `block` ids that break at every calendar gap."""
    df = df.sort_values(["room_id", "ts"]).reset_index(drop=True)
    gap = df.groupby("room_id")["ts"].diff()
    new_block = (gap != pd.Timedelta(minutes=5)) | gap.isna()
    df["block"] = new_block.cumsum()
    return df


def build_features(df_in):
    """Return (features_df, meta_df). Row order of output == sorted order; use meta['id'] to realign."""
    df = add_blocks(df_in)
    f = pd.DataFrame(index=df.index)

    # ---- time features -------------------------------------------------
    f["hour"] = df.ts.dt.hour
    f["minute"] = df.ts.dt.minute
    f["dow"] = df.ts.dt.dayofweek
    mins = df.ts.dt.hour * 60 + df.ts.dt.minute
    f["tod_sin"] = np.sin(2 * np.pi * mins / 1440)
    f["tod_cos"] = np.cos(2 * np.pi * mins / 1440)
    f["is_night"] = ((df.ts.dt.hour < 7) | (df.ts.dt.hour >= 22)).astype(int)

    # ---- room features -------------------------------------------------
    f["room_id"] = df["room_id"]
    f["room_type"] = df["room_type"].map(ROOM_TYPE_MAP)
    f["floor_area_m2"] = df["floor_area_m2"]
    f["room_volume_m3"] = df["room_volume_m3"]
    f["seating_capacity"] = df["seating_capacity"]

    # ---- raw sensor / energy / HVAC columns -----------------------------
    raw_cols = ["voc", "sound_pressure_level", "indoor_relative_humidity", "air_temperature",
                "illuminance", "pm2_5", "indoor_co2", "wifi_connected_devices",
                "ceiling_fan_energy", "lighting_energy", "plug_load_energy"] + HVAC_COLS + RISKY_WEATHER
    for c in raw_cols:
        f[c] = df[c]

    # ---- derived ---------------------------------------------------------
    f["co2_above_outdoor"] = df["indoor_co2"] - df["outdoor_co2"]
    f["temp_minus_setpoint"] = df["air_temperature"] - df["temp_setpoint"]
    f["temp_minus_outdoor"] = df["air_temperature"] - df["dry_bulb_temp"]

    # ---- lag / rolling (backward-looking, within room-block only) --------
    g_keys = [df["room_id"], df["block"]]
    lag_sources = {
        "indoor_co2": [1, 3, 6, 12],
        "sound_pressure_level": [1, 3, 6, 12],
        "wifi_connected_devices": [1, 3, 6, 12],
        "plug_load_energy": [3, 12],
        "ceiling_fan_energy": [3, 12],
        "air_temperature": [6, 12],
        "pm2_5": [6, 12],
        "voc": [6, 12],
        "lighting_energy": [3, 12],
        "illuminance": [3, 12],
        "cooling_coil_valve_position": [3, 12],
        "ahu_fan_energy": [3, 12],
        "fcu_fan_energy": [3, 12],
        "chilled_water_energy": [3, 12],
    }
    for col, wins in lag_sources.items():
        grp = df[col].groupby(g_keys)
        f[f"{col}_diff1"] = grp.diff(1)
        for w in wins:
            f[f"{col}_roll{w}_mean"] = grp.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        f[f"{col}_diff6"] = grp.diff(6)
    for col in ["sound_pressure_level", "wifi_connected_devices", "indoor_co2"]:
        grp = df[col].groupby(g_keys)
        f[f"{col}_roll12_std"] = grp.transform(lambda s: s.rolling(12, min_periods=3).std())
        f[f"{col}_roll36_max"] = grp.transform(lambda s: s.rolling(36, min_periods=1).max())
    # position inside the block (minutes since this block of continuous data started)
    f["steps_in_block"] = df.groupby(g_keys).cumcount()

    meta = df[["id", "room_id", "ts", "block"]].copy()
    for c in LEAK_COLS:
        if c in df.columns:
            meta[c] = df[c]
    # raw energy columns kept in meta for the waste layer (not features by themselves)
    for c in ["lighting_energy", "ceiling_fan_energy", "plug_load_energy"]:
        meta[c] = df[c]
    return f, meta


def macro_f1_report(y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {
        "acc": accuracy_score(y_true, y_pred),
        "prec_occ": precision_score(y_true, y_pred, zero_division=0),
        "rec_occ": recall_score(y_true, y_pred, zero_division=0),
        "f1_occ": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
