# PJM Hourly Load Forecasting using XGBoost  
**Electrical Engineering × Machine Learning | Time-Series Forecasting**

Accurate **1-hour ahead electricity load forecasting** on real-world PJM Interconnection data using gradient boosting and domain-aware feature engineering.

**Dataset**: PJM Hourly Energy Consumption  
**Time span**: 1998–2018 (~140,000 hourly records)

---

## 📌 Business Motivation

Electricity load forecasting errors are costly for power utilities.

100 MW forecast error × ₹6,000/MWh × 24 hours
≈ ₹14.4 million/day


Accurate short-term forecasts are critical for:
- Generator dispatch planning  
- Peak load management  
- Grid stability and operational cost reduction  

This project focuses on **minimizing error during peak demand hours**, where forecasting mistakes have the highest impact.

---

## 🧠 Project Overview

This is a **production-style time-series ML pipeline**, not a toy experiment.

What was done:
- Cleaned and validated long-horizon hourly load data
- Engineered **15+ temporal and domain-specific features**
- Trained and compared multiple tree-based models
- Identified systematic **peak-hour underprediction bias**
- Reduced peak bias using domain-aware feature engineering
- Evaluated models using **strict chronological validation**

---

## 📈 Model Fit (Test Set)

The plot below shows **actual vs predicted hourly load** on the test period,
demonstrating strong tracking of daily patterns and peak behavior.

![XGBoost Actual vs Predicted]("C:\Users\ayush\OneDrive\PRojects\pjm_hourly_load_forecasting(trees and forest)\plots\Actual_v_predicted_test_set.png")


## 🔧 Feature Engineering

### Temporal Features
- Hour, day of week, month
- Cyclical encoding (`sin` / `cos`) for periodicity
- Weekend and peak-hour indicators

### Lag & Rolling Features
- `lag_1`, `lag_24`, `lag_168`
- 24-hour rolling mean
- Peak-aware lag feature:
lag1_peak = lag_1 × is_peak_hour


This feature explicitly targets peak-demand forecasting errors.

---

## 🧪 Models Evaluated

| Model | Test MAE (MW) | Notes |
|-----|--------------|------|
| Lag-24 Baseline | Computed in notebook | Naive persistence |
| Decision Tree | Computed | Overfitting |
| Random Forest | Computed | Strong baseline |
| **XGBoost (Final Model)** | **Lowest MAE** | Best generalization |

Exact MAE values are reproducible by running the notebook.

---

## 📉 Key Results & Insights

- XGBoost outperformed all baseline models
- Peak hours (18–21) initially showed consistent underprediction
- Introducing `lag1_peak`:
  - Reduced peak-hour MAE significantly
  - Centered residuals closer to zero
- Residual distribution is symmetric and stable
- Walk-forward validation confirms robustness across years

### Residual Diagnostics

Residuals on the test set are approximately symmetric and centered near zero,
indicating minimal systematic bias after peak-aware feature engineering.

![Residual Distribution]("C:\Users\ayush\OneDrive\PRojects\pjm_hourly_load_forecasting(trees and forest)\plots\overall_residual_plot.png")

This project emphasizes **error analysis and bias correction**, not just headline metrics.

---

### Peak-Hour Error Analysis(After Bias Correction)

Forecast errors are significantly higher during peak hours (18–21),
which is operationally critical for utilities.

Introducing a peak-aware lag feature (`lag1_peak`) reduced peak-hour error
and corrected systematic underprediction.The model tracks peak demand more closely and reduces systematic
underprediction observed in earlier baselines.

![Peak Hour Forecast]("C:\Users\ayush\OneDrive\PRojects\pjm_hourly_load_forecasting(trees and forest)\plots\peak_hour_plot_true_v_predicted_after_lag1_peak.png")


## ⚙️ Tech Stack

- Python  
- Pandas, NumPy  
- XGBoost  
- Matplotlib  
- Jupyter Notebook  

XGBoost is used via its scikit-learn compatible API for training and evaluation.

---

## 📂 Repository Structure

pjm_hourly_load_forecasting/
│
├── pjm_hourly_load_forecasting.ipynb
├── README.md
├── plots/
│ ├── actual_vs_pred.png
│ ├── residuals.png
│ └── peak_hour_analysis.png
└── requirements.txt


---

## ▶️ How to Run

```bash
git clone https://github.com/yourusername/pjm_hourly_load_forecasting
cd pjm_hourly_load_forecasting
pip install -r requirements.txt
jupyter notebook pjm_hourly_load_forecasting.ipynb


 Why This Project Is in My Portfolio?
I am an Electrical Engineering undergraduate building machine learning systems for power and energy applications.

This project demonstrates:

Use of real utility-scale data (PJM)
Proper time-series validation without data leakage
Domain understanding of peak demand behavior
Model diagnostics beyond “lowest MAE wins”

Target roles:

Power Systems / Energy Analytics Intern

Applied ML / Data Science Intern (Energy & Infrastructure)

🚀 Next Steps
Planned Extension:
Multi-region PJM load forecasting with anomaly detection to identify abnormal regional demand patterns for grid monitoring.


