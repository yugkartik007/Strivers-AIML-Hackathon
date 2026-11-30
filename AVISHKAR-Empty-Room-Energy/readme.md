# Empty Room Energy Detection — AVISHKAR Hackathon 2026

[![Event](https://img.shields.io/badge/AVISHKAR%202026-AIML%20Club%20MNNIT-0F766E?style=flat-square)](https://mnnit.ac.in)
[![Validation Macro-F1](https://img.shields.io/badge/Validation%20Macro--F1-0.9002-14B8A6?style=flat-square)](#results)
[![Leave-One-Week-Out CV](https://img.shields.io/badge/Weekly%20CV%20Macro--F1-0.9194-2563EB?style=flat-square)](#results)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

> **Zero-hardware 5-minute room occupancy prediction and explainable electricity waste auditing using existing Building Management System (BMS) telemetry (ROBOD dataset).**

---

## 1. Problem Overview & Motivation

University classrooms, offices, and libraries routinely consume electricity for lighting, ceiling fans, and plug-load appliances when completely unoccupied due to rigid timetable timers, cancelled lectures, lunch breaks, and holidays.

* **Measured Baseline Waste:** Across the 38-weekday training period of the **ROBOD** dataset (SDE4 building, National University of Singapore), **31.20%** (`1,146.98 kWh` of `3,676.66 kWh`) of lighting, ceiling-fan, and plug-load electricity was consumed while rooms were empty.
* **Holiday Anomaly Case Study:** On **Monday, December 20, 2021** (a holiday), zero occupants entered Lecture Room 1, yet its lights stayed switched on from `08:05` to `17:00`, wasting `9.47 kWh`.
* **Why Existing Controls Fail:**
  * **Fixed Timers** follow rigid schedules and cannot adapt to cancelled classes or holidays.
  * **Manual Switching** depends on someone remembering to turn appliances off.
  * **Cameras / PIR Sensors** raise classroom privacy concerns, require costly hardware retrofits, and miss seated library readers.

Our **software-only, two-stage ML system** predicts binary room occupancy (`occupant_presence`: `1` = occupied, `0` = empty) every 5 minutes using existing indoor air quality, acoustic, Wi-Fi, HVAC, and weather logs—**without relying on lighting shortcuts**—and flags excess electricity waste above physical nighttime standby baselines.

---

## 2. Dataset & Structural Insights

| Split | File | Rows | Columns | Time Range (UTC+08:00) | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Train** | `train.csv` | `39,168` | `44` | Sep 7 – Dec 10, 2021 (38 weekdays) | Includes `occupant_presence` (target) & `occupant_count` (dropped to prevent leakage) |
| **Test** | `test.csv` | `12,960` | `42` | Dec 13 – Dec 23, 2021 (9 weekdays) | Late-December exam/holiday distribution shift; `2,592` rows per room |

### Key Structural Findings
1. **Balanced Target Distribution:** `53.58%` Empty (`20,987` rows) vs. `46.42%` Occupied (`18,181` rows), with `0` duplicate rows or IDs.
2. **Heterogeneous Room Profiles:**
   * **Rooms 1 & 2 (Lecture rooms, 40 seats):** `~30%` occupied; cooled via **Fan Coil Units (FCU)**.
   * **Rooms 3 & 4 (Office spaces, 15 & 25 seats):** `44.2%` and `66.4%` occupied; cooled via **AHU / VAV**.
   * **Room 5 (Library space, 36 seats):** `44.2%` occupied; cooled via **AHU / VAV**.
3. **Structural HVAC Missingness (`NaN`s):** Rooms 1–2 have `100%` missing AHU/VAV columns and Rooms 3–5 have `100%` missing FCU columns. Instead of dropping rows (`dropna()`), we preserve native `NaN` branching in gradient-boosted trees and construct unified HVAC fan energy/speed features.
4. **Calendar Gaps Between Days:** Every `(room_id, date)` block has exactly `288` unbroken 5-minute rows (`00:00–23:55`), but Rooms 1–3 have a **68-day gap** between October 1 and December 9. All temporal lags and rolling statistics are grouped strictly by `(room_id, date)`.

---

## 3. Methodology & System Architecture

### Stage 1: Leak-Free Occupancy Inference (`203` Engineered Features)
* **Strict Leakage Prevention:** Dropped `occupant_count` and `id`; fit room-specific overnight baselines (`00:00–06:00` empty medians) strictly on training folds; grouped all lags and rolling windows by `(room_id, date)`.
* **Domain & Temporal Features:**
  * **Cyclical Clock Encoding:** $\sin/\cos$ transforms of fractional hour and weekday.
  * **Building Physics Ratios:** Indoor-outdoor $\text{CO}_2$ difference, volume-scaled $\text{CO}_2$ excess, temperature deviation from setpoint, seat-normalized Wi-Fi density, and unified FCU+AHU fan telemetry.
  * **Causal Lags, Slopes & Rolling Stats:** 5-, 10-, 15-, and 30-minute lags, first differences (`diff1`, `diff3`, `diff6` to capture $\text{CO}_2$ decay after people leave), and 30-/60-minute rolling mean, std, min, and max.
* **Anti-Shortcut Lighting Ablation:** Removed all `26` `lighting_energy` and `illuminance` features so the classifier never assumes *"lights on = occupied"*.
* **Model Architecture:** Equal-weight soft-voting ensemble of **HistGradientBoosting**, **XGBoost**, and **LightGBM**.

### Stage 2: Explainable Energy-Waste Decision Layer
1. **Standby Baseline ($\text{Standby}_{r,c}$):** Median 5-minute energy consumption of circuit $c \in \{\text{lighting}, \text{ceiling\_fan}, \text{plug\_load}\}$ in room $r$ when `occupant_presence == 0` between `00:00` and `06:00` (computed on `train.csv` only).
2. **Excess Waste Flag:** Triggered whenever predicted occupancy $\hat{y}_{r,t} = 0$ and circuit consumption $E_{r,c,t} > 1.5 \times \text{Standby}_{r,c}$.
3. **Wasted Energy & Waste Share:**
   $$\text{Wasted Energy (kWh)} = \sum_{t \in \mathcal{W}} (E_{r,c,t} - \text{Standby}_{r,c}), \qquad \text{Waste Share (\%)} = \frac{\text{Wasted Energy}}{\text{Total Circuit Energy}} \times 100$$

---

## 4. Results

### Chronological Validation (`Sep 7–24` Train vs. `Sep 27–Dec 10` Val, `n = 20,448`)

| Model | Accuracy | Val Macro-F1 | Dec 9–10 Shift Macro-F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **A. Dummy Majority Baseline** | `0.5134` | `0.3392` | `0.4026` | Demonstrates why Macro-F1 is essential |
| **B. Random Forest Benchmark (5 raw feats)** | `0.8811` | `0.8811` | `0.8305` | Matches `0.8827` public benchmark; drops in Dec |
| **C. HistGB (Domain Feats, No Lags)** | `0.8942` | `0.8941` | `0.9094` | Physics & HVAC ratios stabilize Dec predictions |
| **D. Tuned HistGB (WITH Lighting/Illum)** | `0.8997` | `0.8996` | `0.9071` | Ablation control (`229` features) |
| **E. No-Light Ensemble (HGB + XGB + LGB)** | **`0.9002`** | **`0.9002`** | **`0.9002+`** | **Final model (`203` features, zero lighting bias)** |

* **4-Fold Leave-One-Week-Out CV (Weeks 36–39):** Mean Macro-F1 = **`0.9194`** (`0.9282`, `0.9293`, `0.9222`, `0.8979`).
* **Room-Type Generalization (No-Light Model):** Library = **`0.9257`**, Office = **`0.8843`**, Lecture Room = **`0.8422`** Macro-F1.
* **Test Set Waste Audit (`Dec 13–23, 2021`, `9 weekdays`):**
  * Flagged **`149.6 – 159.4 kWh` (`13.4% – 14.3%`)** of actionable excess empty-room waste out of `1,116.6 kWh` consumed.
  * Simulated 9-day electricity consumption drops from **`1,730.9 kWh`** (Fixed Timetable `08:00–18:00`) and **`1,116.6 kWh`** (Manual Switching) to **`967.0 kWh`** under ML Occupancy-Aware Control (`44.1%` reduction vs. fixed timers).

---

## 5. Repository Structure

```text
empty-room-energy-detection-avishkar2026/
├── README.md
├── requirements.txt
├── submission.csv                                     # Verified 12,960-row binary predictions
├── notebooks/
│   └── Empty_Room_Energy_Detection_Avishkar2026.ipynb # Complete end-to-end Google Colab notebook
├── docs/
│   ├── Project_Report_Avishkar2026.md                 # Full 16-section technical report
│   ├── One_Page_Project_Summary.md                    # Official rulebook 1-page summary
│   └── Empty_Room_Energy_Detection_Slides.html        # 10-slide presentation deck
└── outputs/
    ├── eda_diagnostics.png                            # 4-panel dataset & HVAC missingness audit
    ├── model_diagnostics.png                          # Confusion matrix & top-15 feature importances
    ├── energy_waste_analysis.png                      # Room/circuit waste, Dec 20 holiday & strategy chart
    ├── model_comparison_results.csv                   # Chronological holdout benchmark table
    ├── standby_baselines_kwh.csv                      # Training 00:00-06:00 empty standby medians
    ├── test_room_waste_breakdown.csv                  # Room-level test waste summary
    ├── strategy_comparison.csv                        # Fixed vs. Manual vs. ML savings comparison
    └── top_flagged_waste_intervals.csv                # Auditable interval-level waste explanations
```

---

## 6. Quickstart & Reproducibility

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Place Datasets:** Ensure `train.csv` and `test.csv` are in the working directory (`/content/` in Google Colab).
3. **Run the Pipeline:** Open `notebooks/Empty_Room_Energy_Detection_Avishkar2026.ipynb` in Google Colab (or Jupyter) and run Sections 1 through 8 sequentially (`SEED = 42`).
4. **Verify Outputs:** Section 6 automatically validates `submission.csv` (`12,960` rows, exact `id,occupant_presence` columns, binary `{0, 1}` values, `0` `NaN`s, exact ID alignment), and Section 8 packages all artifacts into `avishkar_empty_room_deliverables.zip`.

---

## 7. AI-Tool Usage Disclosure

In accordance with the **AVISHKAR Hackathon 2026 Code of Conduct**, our team discloses the use of an AI assistant (**Google Gemini**) during development. AI assistance was used to structure the EDA and feature-engineering pipeline, organize scikit-learn/XGBoost/LightGBM validation scripts, and format project documentation. All data inspection, model training, chronological validation, ablation studies, waste simulations, and `submission.csv` verification checks were executed and verified directly on the official `train.csv` and `test.csv` datasets.

---

## 8. References

1. Tekler, Z. D., et al. (2022). *"ROBOD, room-level occupancy and building operation dataset."* Building Simulation. `doi.org/10.1007/s12273-022-0925-9`
2. ROBOD Dataset Repository: [github.com/ideas-lab-nus/robod](https://github.com/ideas-lab-nus/robod)