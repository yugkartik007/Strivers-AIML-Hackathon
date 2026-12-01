import warnings; warnings.filterwarnings("ignore")
import sys, time
sys.path.insert(0, "/home/claude/empty_room")
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from features import *


SEED = 42
tr_raw, te_raw = load_data("/mnt/user-data/uploads/train.csv", "/mnt/user-data/uploads/test.csv")
X, meta = build_features(tr_raw)
y = meta[TARGET].values
d = meta.ts.dt.normalize()
print("features:", X.shape)

FOLDS = {  # name: (val_start, val_end) ; train = everything strictly BEFORE val_start
    "F1 wk 20-26 Sep": ("2021-09-20", "2021-09-26"),
    "F2 wk 27 Sep-1 Oct": ("2021-09-27", "2021-10-01"),
    "F3 25 Oct-5 Nov": ("2021-10-25", "2021-11-05"),
    "F4 8-17 Nov": ("2021-11-08", "2021-11-17"),
    "F5 9-10 Dec (test-like)": ("2021-12-09", "2021-12-10"),
}
BASE5 = ["indoor_co2", "sound_pressure_level", "wifi_connected_devices", "hour", "room_id"]
ALL = list(X.columns)
no_light = [c for c in ALL if not (c.startswith("lighting_energy") or c.startswith("illuminance"))]
no_weather = [c for c in ALL if c not in RISKY_WEATHER and c not in ("co2_above_outdoor", "temp_minus_outdoor")]
no_light_weather = [c for c in no_light if c in no_weather]
no_hvac = [c for c in ALL if not any(c.startswith(h) for h in HVAC_COLS)]
no_lag = [c for c in ALL if not any(k in c for k in ("_diff", "_roll", "steps_in_block"))]

def hgb(seed=SEED):
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_depth=6,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          class_weight="balanced", random_state=seed)

def rf(seed=SEED):
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=3, n_jobs=-1,
                                  class_weight="balanced", random_state=seed)

def run(name, make, cols, impute=False):
    rows = []; allp = []; ally = []
    for fn, (a, b) in FOLDS.items():
        trm = d < pd.Timestamp(a); vam = (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))
        Xt, Xv = X.loc[trm, cols], X.loc[vam, cols]
        if impute:
            med = Xt.median(); Xt = Xt.fillna(med); Xv = Xv.fillna(med)
        m = make().fit(Xt, y[trm]); p = m.predict(Xv)
        rows.append(f1_score(y[vam], p, average="macro")); allp.append(p); ally.append(y[vam])
    pooled = f1_score(np.concatenate(ally), np.concatenate(allp), average="macro")
    return name, rows, float(np.mean(rows)), pooled

res = []
def RES_APPEND(r):
    res.append(r); print("DONE",r[0],[round(v,4) for v in r[1]],round(r[2],4),round(r[3],4),flush=True)
t0 = time.time()
RES_APPEND(run("A Dummy (majority)", lambda: DummyClassifier(strategy="most_frequent"), BASE5))
RES_APPEND(run("B RF benchmark (5 PS features)", rf, BASE5, impute=True))
RES_APPEND(run("C0 HGB 5 features", hgb, BASE5))
RES_APPEND(run("C1 HGB raw features only (no lag)", hgb, no_lag))
RES_APPEND(run("D  HGB all features (+lag/rolling)", hgb, ALL))
RES_APPEND(run("D2 RF all features (+lag/rolling)", rf, ALL, impute=True))
RES_APPEND(run("E1 HGB all - lighting/illuminance", hgb, no_light))
RES_APPEND(run("E2 HGB all - risky weather", hgb, no_weather))
RES_APPEND(run("E3 HGB all - lighting - weather", hgb, no_light_weather))
RES_APPEND(run("E4 HGB all - HVAC", hgb, no_hvac))
print("elapsed", round(time.time() - t0))
tab = pd.DataFrame([[n] + [round(v, 4) for v in r] + [round(m, 4), round(p, 4)] for n, r, m, p in res],
                   columns=["model"] + list(FOLDS) + ["mean", "pooled"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tab.to_string(index=False))
tab.to_csv("/home/claude/empty_room/cv_results.csv", index=False)
