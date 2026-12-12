# Student Performance — End-to-End AI/ML & Deep Learning Pipeline

A complete, production-structured tabular machine learning and deep learning project built on `StudentsPerformance.csv` (`1,000` rows, `8` columns), progressing sequentially from **NumPy → Pandas → Data Visualization → Maths & Statistics → Classical ML → Deep Learning (PyTorch)**.

---

## 1. Dataset Overview (`StudentsPerformance.csv`)

- **Shape:** `1,000` rows × `8` columns (`0` missing values, `0` exact duplicates)
- **Categorical Features (5):**
  - `gender` (`female`: 518, `male`: 482)
  - `race/ethnicity` (`group A` – `group E`)
  - `parental level of education` (`some high school` → `master's degree`, 6 ordinal levels)
  - `lunch` (`standard`: 645, `free/reduced`: 355)
  - `test preparation course` (`none`: 642, `completed`: 358)
- **Numerical Score Columns (`0–100`):**
  - `math score` (mean `66.089`, min `0`, max `100`, `8` IQR outliers)
  - `reading score` (mean `69.169`, min `17`, max `100`, `6` IQR outliers)
  - `writing score` (mean `68.054`, min `10`, max `100`, `5` IQR outliers)

---

## 2. Project Structure

```text
├── StudentsPerformance.csv
├── numpy/
│   └── main.py                         # Vectorized NumPy array & numerical foundations
├── pandas/
│   ├── main2.py                        # Cleaning, schema, EDA & ML-ready export
│   ├── cleaned_students_eda.csv
│   └── students_ml_ready.csv
├── data vis/
│   └── main3.py                        # Distributions, outlier boxplots, correlations & group plots
├── maths/
│   └── main4.py                        # Descriptive stats, hypothesis tests, linear algebra & optimization
├── classical ml/
│   ├── main5.py                        # Leak-free Pipelines, Regression, Classification, Ensembles, Tuning & SHAP
│   ├── student_high_scorer_v1.pkl      # Exported Tuned XGBoost Classifier pipeline
│   └── student_math_regressor_v1.pkl   # Exported Ridge Regression pipeline
└── deep learning/
    ├── main6.py                        # PyTorch StabilizedMLP, DeepReLUNet, TabularResNet & INT8 Quantization
    ├── student_mlp_clf_v1.pt           # Exported PyTorch classifier weights
    └── student_mlp_reg_v1.pt           # Exported PyTorch regressor weights
```

---

## 3. Problem Framing & Leak-Free Architecture

- **Regression Target:** Predict `math score` (`0–100`).
- **Binary Classification Target:** Predict `High_Scorer` (`math score >= 80` → `19.3%` positive, `80.7%` negative — imbalanced).
- **Zero Data Leakage:**
  - `math score` is dropped from `X` before splitting.
  - Stratified 3-way split **first**: `Train (640)` / `Val (160)` / `Test (200)` (`random_state=42`).
  - All scalers/encoders (`StandardScaler`, `OrdinalEncoder`, `OneHotEncoder(handle_unknown="ignore")`, `SimpleImputer`) are wrapped inside `ColumnTransformer` + `Pipeline` and fitted **only** on training data.

---

## 4. Verified Model Benchmarks (Locked Test Set = 200 Rows)

### Regression (`math score`)
| Model | Test MAE | Test RMSE | Test R² | Notes |
|---|---:|---:|---:|---|
| `DummyRegressor (Mean)` | 11.500 | — | -0.0028 | Zero-skill baseline |
| `Ridge (L2)` Pipeline | 4.663 | 5.719 | **0.8513** | Best linear baseline; handles reading/writing VIF (`11.26`) |
| `HuberRegressor` | 4.664 | 5.721 | 0.8512 | Outlier-robust linear model |
| `StackingRegressor (cv=5)` | 4.668 | 5.718 | **0.8514** | `Ridge` + `RF` + `XGB` with Ridge meta-learner |
| `DeepReLUNet` (PyTorch) | 4.819 | 5.956 | 0.8387 | `HuberLoss` + `CosineAnnealingLR` + Early Stopping |
| `QuantileRegressor (Q10–Q90)` | — | — | — | Empirical 80% interval coverage: **0.775** |

### Binary Classification (`math score >= 80`)
| Model | Test Acc | Test ROC-AUC | Test PR-AUC | Notes |
|---|---:|---:|---:|---|
| `DummyClassifier (Majority)` | 0.8050 | 0.5000 | — | Zero-skill baseline |
| `Tuned XGBoost` Pipeline | 0.8950 | 0.9650 | 0.8753 | `RandomizedSearchCV` + `scale_pos_weight` |
| `LDA (Shared Cov)` | 0.9100 | **0.9726** | — | Generative linear boundary |
| `QDA (reg_param=0.1)` | 0.9250 | 0.9701 | — | Generative quadratic boundary |
| `StackingClassifier (cv=5)` | **0.9350** | 0.9712 | 0.8995 | `LogReg` + `RF` + `XGB` |
| `OOF Scratch Meta-Model` | — | 0.9718 | **0.9027** | 5-fold out-of-fold meta-features |
| `DeepReLUNet` (PyTorch) | 0.9050 | 0.9697 | 0.8852 | `BCEWithLogitsLoss(pos_weight)` + `CosineAnnealingLR` |
| `TabularResNet` (PyTorch) | 0.9100 | 0.9702 | 0.8937 | Skip connection (`y = F(x) + x`) |

---

## 5. Key Insights (Explainability, Clustering & Anomaly Detection)

- **Top Global SHAP Drivers (`TreeExplainer` on Test Set):** `reading score` (`1.3936`), `gender_female` (`0.9823`), `writing score` (`0.9681`), `lunch_free/reduced` (`0.3258`), `gender_male` (`0.2635`).
- **Probability Calibration (`Random Forest`):** Isotonic Regression improved Brier Score (`0.0628 → 0.0618`) and Log-Loss (`0.2075 → 0.2051`).
- **Student Segmentation (`K-Means K=3`):** Low/Support (`~48–51`), Average (`~65–68`), and Top Performers (`~82–85`) with `DBI: 0.7923` and `Silhouette: 0.4060`; **GMM (`BIC`)** selected `K=2` (`BIC: 5079.8`).
- **Anomaly Detection (`IsolationForest`):** Flagged `20/1,000` extreme/unusual multi-subject score profiles.
- **INT8 Weight Quantization (PyTorch):** Compressed `m3_clf.fc1` weights `4x` (`3,584 → 896` bytes) with `0.00697` relative dequantization error.

---

## 6. How to Run

```bash
# Run Classical ML end-to-end pipeline & export .pkl models
python "classical ml/main5.py"

# Run Deep Learning (PyTorch) pipeline & export .pt checkpoints
python "deep learning/main6.py"
```
