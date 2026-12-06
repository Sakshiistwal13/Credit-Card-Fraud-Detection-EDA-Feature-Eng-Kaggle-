# Credit Card Fraud Detection — End-to-End ML Pipeline (Kaggle S6E11)

Credit card fraud is a classic high-stakes classification problem: miss a fraudulent transaction and the bank loses money; block too many legitimate transactions and genuine customers get frustrated.

In this project, I built an end-to-end fraud detection pipeline on **699,960 training transactions** and **299,984 test transactions** from [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11), progressing systematically from Exploratory Data Analysis (EDA) and a linear baseline to domain-driven feature engineering and a gradient-boosted ensemble.

---

## 1. Problem Framing & Why ROC AUC Matters

- **Objective:** Predict a calibrated fraud probability (`0.0` to `1.0`) for every transaction (`is_fraud`).
- **The Class Imbalance Challenge:** Only **1.67%** of transactions in the dataset are fraudulent (**98.33%** are legitimate).
  - *Why Accuracy fails here:* A trivial model that predicts `"not fraud"` for every single transaction achieves **98.33% accuracy** while catching **0% of actual fraud**.
  - *Why ROC AUC is used:* ROC AUC measures how well the model **ranks** true fraud cases higher than legitimate ones across all decision thresholds — allowing a business to set its own alert threshold based on fraud-team capacity.
- **Validation Strategy:** Every experiment was evaluated using **5-Fold Stratified Cross-Validation** (`random_state=42`), ensuring each fold preserved the exact `1.67%` fraud ratio and preventing data leakage by fitting all preprocessing strictly inside each training fold.

---

## 2. Exploratory Data Analysis (EDA): What Drives Fraud?

Both `train.csv` and `test.csv` had **zero missing values**, allowing us to focus directly on behavioral signals. Comparing fraudulent (`1`) vs. legitimate (`0`) transactions uncovered several strong patterns:

### Red-Flag Indicators (vs. 1.67% Overall Fraud Rate)
| Signal | Fraud Rate when `True` | Lift vs. Baseline |
|---|---|---|
| `ip_country_mismatch` | **16.50%** | ~10× higher |
| `is_ai_generated_scam_attempt` | **15.22%** | ~9× higher |
| `billing_shipping_mismatch` | **12.99%** | ~8× higher |
| `is_foreign_transaction` | **12.57%** | ~7.5× higher |
| `used_vpn` | **6.55%** | ~4× higher |
| `is_new_merchant` | **4.73%** | ~3× higher |

### Authentication & Merchant Risk
- **Authentication Method (`auth_method`):** Transactions with `No Authentication` had a **6.44%** fraud rate — nearly **13× higher** than `Biometric` (**0.50%**) and far above `PIN` (**0.87%**), `OTP` (**1.41%**), and `3D Secure` (**1.47%**).
- **Merchant Category (`merchant_category`):** Digital and easily liquidated categories carried the highest risk — `Gift Cards` (**7.30%**), `Crypto Exchange` (**6.53%**), `Gaming` (**5.51%**), and `Electronics` (**3.08%**) — compared to everyday spend like `Groceries` (**1.11%**) and `Restaurants` (**1.14%**).

### Behavioral & Numeric Signals
- **Repeated CVV Failures:** `cvv_retry_count` averaged **0.56** on fraudulent transactions vs. **0.08** on safe ones (**7× higher**).
- **Transaction Velocity & Risk:** Fraudulent transactions showed higher `velocity_score` (**27.40** vs. **18.79**), `merchant_risk_score` (**47.37** vs. **35.01**), and `amount_usd` (**$110.50** vs. **$79.37**), alongside slightly older `customer_age` (**59.1** vs. **51.3**).
- **Hidden Non-Linearity:** Features like `time_of_day_hour` had an identical mean (**11.76**) for both classes, motivating cyclical time encoding and tree-based models capable of capturing non-linear hour-of-day spikes.

---

## 3. Feature Engineering (Leak-Free Domain Signals)

Raw columns tell only part of the story; fraud often appears in **ratios, simultaneous alarms, and context**. I engineered the following features without using the target variable (`is_fraud`) to avoid leakage:

- **Simultaneous Alarm Count (`total_risk_flags`):** Sum of all 6 boolean fraud indicators — capturing when multiple independent red flags fire on the same transaction.
- **Account-Drain Ratios (`amount_log`, `amount_to_balance`, `balance_after_txn`):** A \$500 purchase means something very different when `account_balance_usd` is \$50,000 vs. \$510. These features quantify how aggressively a transaction drains the available balance.
- **Category-Relative Spend (`amount_vs_cat_mean`):** Compares `amount_usd` against the typical average spend for that `merchant_category` (e.g., \$500 at a grocery store vs. electronics).
- **Velocity & Friction Interactions (`txn_burst_rate`, `cvv_x_velocity`, `no_auth_risky_cat`):** Combines transaction frequency with recency, amplifies repeated CVV retries during high-velocity bursts, and flags unauthenticated purchases in high-risk merchant categories.
- **Cyclical Time Encoding (`hour_sin`, `hour_cos`):** Maps 24-hour time onto a circle so `23:00` and `00:00` are represented as adjacent rather than opposite ends of a scale.

---

## 4. Modeling Progression & Results

Rather than jumping straight to complex models, I followed an iterative workflow — keeping changes only when **5-Fold Stratified CV AUC** improved:

| Step | Model & Setup | 5-Fold CV AUC | Improvement |
|---|---|---|---|
| 1 | **Logistic Regression** (Baseline, in-fold `StandardScaler` + `OneHotEncoder`) | `0.94187` | — |
| 2 | **LightGBM** (Raw features, early stopping) | `0.94551` | `+0.00364` |
| 3 | **LightGBM** (+ Domain Feature Engineering) | `0.94582` | `+0.00031` |
| 4 | **XGBoost** (+ Domain Feature Engineering, `hist`) | `0.94617` | `+0.00035` |
| 5 | **50/50 Probability Blend** (LightGBM + XGBoost) | **`0.94648`** | **`+0.00031`** |

### Why Ensembling Worked & Key Validation Takeaway
- **Model Diversity:** LightGBM (leaf-wise tree growth) and XGBoost (depth-wise tree growth) make slightly different errors on borderline transactions; blending their out-of-fold probabilities reduced variance and beat both individual models (`0.94648` CV AUC).
- **Trusting CV over Public Leaderboard:** On Kaggle's test evaluation, the final blended model scored **`0.94580`** Public / **`0.94325`** Private, outperforming the earlier baseline (`0.94609` Public / **`0.94237`** Private) by **`+0.00088`** on the Private set — a clear reminder that cross-validation predicts true generalization better than a smaller public split.

*(Paste your `Top 15 Features (Gain)` chart here)*

---

## 5. Repository Structure & Tech Stack

- `fraud_detection.ipynb` — Complete notebook covering EDA, baseline modeling, feature engineering, 5-fold CV for LightGBM & XGBoost, blending, and submission generation
- `requirements.txt` — Core Python dependencies

**Tech Stack:** `Python` · `pandas` · `numpy` · `scikit-learn` · `LightGBM` · `XGBoost` · `matplotlib`
