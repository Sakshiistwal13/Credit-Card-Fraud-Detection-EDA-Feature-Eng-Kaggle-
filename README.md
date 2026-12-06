# Credit Card Fraud Detection (Kaggle Playground S6E11)

End-to-end binary classification pipeline predicting fraudulent credit card transactions (`is_fraud`) on **699,960** training rows and **299,984** test rows, evaluated using **ROC AUC**.

## Problem & Metric
- **Goal:** Predict the probability (`0.0` to `1.0`) that a credit card transaction is fraudulent.
- **Why ROC AUC (not Accuracy):** Only **1.67%** of transactions are fraud. A naive model predicting "not fraud" for every row gets **98.33% accuracy** while catching **0% of fraud**. ROC AUC evaluates how well the model ranks fraud risk across all thresholds.
- **Data Source:** [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11)

## Key EDA Insights
- **Zero missing values** across both `train.csv` and `test.csv`.
- **Top Red-Flag Booleans (vs. `1.67%` baseline fraud rate):**
  - `ip_country_mismatch = True`: **16.50%** (~10× baseline)
  - `is_ai_generated_scam_attempt = True`: **15.22%** (~9× baseline)
  - `billing_shipping_mismatch = True`: **12.99%** (~8× baseline)
  - `is_foreign_transaction = True`: **12.57%** (~7.5× baseline)
  - `used_vpn = True`: **6.55%** (~4× baseline)
- **Authentication & Category Patterns:**
  - `No Authentication` (`auth_method`) has **6.44%** fraud vs. **0.50%** for `Biometric`.
  - Highest-risk `merchant_category`: `Gift Cards` (**7.30%**), `Crypto Exchange` (**6.53%**), `Gaming` (**5.51%**).
- **Numeric Signals:** `cvv_retry_count` is **7× higher** on fraud (`0.56` vs `0.08`), alongside higher `velocity_score`, `merchant_risk_score`, and `amount_usd`.

## Feature Engineering
All features were built without target leakage and validated on the same **5-Fold Stratified CV** split:
- `total_risk_flags`: Sum of the 6 boolean fraud indicators
- `amount_log`, `amount_to_balance`, `balance_after_txn`: Account-draining & log-spend features
- `amount_vs_cat_mean`: Transaction amount relative to the average spend for that `merchant_category`
- `txn_burst_rate`, `cvv_x_velocity`, `no_auth_risky_cat`: Velocity and high-risk interaction signals
- `hour_sin`, `hour_cos`: Cyclical encoding for `time_of_day_hour`

## Modeling & Results (5-Fold Stratified CV)
| Iteration | 5-Fold CV AUC | Gain |
|---|---|---|
| Logistic Regression (Baseline, in-fold `StandardScaler` + `OneHotEncoder`) | `0.94187` | — |
| LightGBM (Raw Features) | `0.94551` | `+0.00364` |
| LightGBM (+ Feature Engineering) | `0.94582` | `+0.00031` |
| XGBoost (+ Feature Engineering) | `0.94617` | `+0.00035` |
| **LightGBM + XGBoost (50/50 Probability Blend)** | **`0.94648`** | **`+0.00031`** |

- **Kaggle Test Evaluation:** Improved **Private Score** from `0.94237` (baseline) to **`0.94325`** (Public: `0.94580`), confirming that 5-fold CV improvements generalized better than the smaller public split.

## Repository Structure
- `fraud_detection.ipynb` — Complete EDA, baseline, feature engineering, LightGBM + XGBoost 5-fold CV, and blending
- `requirements.txt` — Python dependencies

## Tech Stack
`Python` · `pandas` · `numpy` · `scikit-learn` · `LightGBM` · `XGBoost` · `matplotlib`
