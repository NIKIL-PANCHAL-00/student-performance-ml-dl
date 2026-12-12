# Student Performance Prediction & Profiling — Production ML & Deep Learning System

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189AB4)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-5.1.0-4B8BBE)
![SHAP](https://img.shields.io/badge/SHAP-0.54.1-ff4b4b)

An end-to-end, leakage-free **Classical Machine Learning** and **PyTorch Deep Learning** system built on `StudentsPerformance.csv` (`1,000` rows, `8` columns). The project spans the full data science lifecycle: **NumPy → Pandas → Data Visualization → Maths & Statistics → Classical ML → Deep Learning (PyTorch)**, complete with hyperparameter optimization, out-of-fold stacking, probability calibration, SHAP explainability, anomaly detection, INT8 weight quantization, and serialized inference artifacts.

---

## 1. System Architecture

```mermaid
flowchart LR
    A["StudentsPerformance.csv<br/>(1,000 x 8 | 0 NaNs)"] --> B["Stratified Split FIRST<br/>Train 640 | Val 160 | Test 200"]
    B --> C["ColumnTransformer<br/>StandardScaler + Ordinal + OHE (14 dims)"]
    C --> D["Classical ML (main5.py)<br/>Ridge, Huber, Quantile, XGBoost, Stacking, OOF"]
    C --> E["Deep Learning (main6.py)<br/>StabilizedMLP, DeepReLUNet, TabularResNet"]
    D --> F["Diagnostics & Export<br/>SHAP, Calibration, K-Means/GMM, IsolationForest<br/>.pkl Artifacts"]
    E --> G["Compression & Export<br/>CosineAnnealingLR, EarlyStopping<br/>INT8 Quantization + .pt Checkpoints"]
```

---

## 2. Dataset & Problem Framing

- **Dataset:** `StudentsPerformance.csv` (`1,000` student records, `0` missing values, `0` duplicate rows).
- **Features (`7` inputs → `14` encoded features):**
  - **Numerical (`2`):** `reading score` (mean `69.169`), `writing score` (mean `68.054`)
  - **Ordinal (`1`):** `parental level of education` (`some high school` < `high school` < `some college` < `associate's degree` < `bachelor's degree` < `master's degree`)
  - **Nominal (`4`):** `gender`, `race/ethnicity`, `lunch`, `test preparation course`
- **Dual Supervised Targets (`math score` dropped from `X` to prevent target leakage):**
  - **Regression:** Predict exact `math score` (`0–100`, mean `66.089`).
  - **Imbalanced Binary Classification:** Predict `High_Scorer` (`math score >= 80` → `19.3%` positive, `80.7%` negative).

---

## 3. Repository Structure

```text
├── StudentsPerformance.csv
├── numpy/
│   └── main.py                         # Vectorized NumPy array & numerical foundations
├── pandas/
│   ├── main2.py                        # Cleaning, schema validation, EDA & ML-ready exports
│   ├── cleaned_students_eda.csv
│   └── students_ml_ready.csv
├── data vis/
│   └── main3.py                        # Distributions, IQR boxplots, correlations & group comparisons
├── maths/
│   └── main4.py                        # Descriptive stats, hypothesis tests, linear algebra & optimization
├── classical ml/
│   ├── main5.py                        # Full Classical ML pipeline (Modules 1–15 + Phases 1–4 + Prod Checks)
│   ├── student_high_scorer_v1.pkl      # Tuned XGBoost Classifier pipeline
│   └── student_math_regressor_v1.pkl   # Ridge Regression pipeline
├── deep learning/
│   ├── main6.py                        # PyTorch StabilizedMLP, DeepReLUNet, TabularResNet & INT8 Quantization
│   ├── student_mlp_clf_v1.pt           # PyTorch Classifier state_dict
│   └── student_mlp_reg_v1.pt           # PyTorch Regressor state_dict
└── README.md
```

---

## 4. Verified Model Benchmarks (Locked Test Set = 200 Rows)

### Regression (`math score`)
| Model | Family | Test MAE | Test RMSE | Test R² | Notes |
|---|---|---:|---:|---:|---|
| `DummyRegressor` | Baseline | 11.500 | — | -0.0028 | Zero-skill mean baseline |
| `OLS (LinearRegression)` | Linear | 4.664 | 5.722 | 0.8511 | Unregularized linear baseline |
| `Ridge (L2)` | Linear (Reg) | **4.663** | 5.719 | 0.8513 | Handles `reading`/`writing` multicollinearity (`VIF = 11.26`) |
| `HuberRegressor` | Robust | 4.664 | 5.721 | 0.8512 | Resistant to low-end `math score` outliers |
| `StackingRegressor (cv=5)` | Ensemble | 4.668 | **5.718** | **0.8514** | `Ridge` + `RF` + `XGB` → `Ridge` meta-learner |
| `DeepReLUNet` | PyTorch DL | 4.819 | 5.956 | 0.8387 | `HuberLoss` + `CosineAnnealingLR` + Early Stopping |
| `QuantileRegressor (Q10–Q90)` | Probabilistic | — | — | — | Empirical 80% interval coverage: **0.775** |

### Binary Classification (`math score >= 80`, `19.3%` Positive)
| Model | Family | Test Acc | Test ROC-AUC | Test PR-AUC | Notes |
|---|---|---:|---:|---:|---|
| `DummyClassifier` | Baseline | 0.8050 | 0.5000 | — | Zero-skill majority baseline |
| `Tuned XGBoost` | Boosting | 0.8950 | 0.9650 | 0.8753 | `RandomizedSearchCV` + `scale_pos_weight` |
| `LDA (Shared Cov)` | Generative | 0.9100 | **0.9726** | — | Strong linear generative boundary (`Log-Loss: 0.1965`) |
| `QDA (reg_param=0.1)` | Generative | 0.9250 | 0.9701 | — | Regularized quadratic boundary (`Log-Loss: 0.1848`) |
| `StackingClassifier (cv=5)` | Ensemble | **0.9350** | 0.9712 | 0.8995 | `LogReg` + `RF` + `XGB` → `LogReg` meta-learner |
| `OOF Scratch Meta-Model` | Meta-Learning | — | 0.9718 | **0.9027** | 5-fold out-of-fold probability stacking |
| `DeepReLUNet` | PyTorch DL | 0.9050 | 0.9697 | 0.8852 | `BCEWithLogitsLoss(pos_weight)` + `CosineAnnealingLR` |
| `TabularResNet` | PyTorch DL | 0.9100 | 0.9702 | 0.8937 | Residual skip connection (`y = F(x) + x`) |

---

## 5. Cross-Validation, Calibration & Explainability

- **5-Fold Cross-Validation (`X_temp = 800` rows, zero leakage):**
  - `StratifiedKFold` Classification (`LogisticRegression` Pipeline): `ROC-AUC = 0.9702 +/- 0.0071`
  - `KFold` Regression (`Ridge` Pipeline): `R² = 0.8755 +/- 0.0208`
  - `RandomizedSearchCV` (XGBoost): `0.9636` | `Optuna` (Bayesian TPE): `0.9610`
- **SHAP Explainability (`TreeExplainer` on Test Set):**
  - Top global drivers (`Mean |SHAP|`): `reading score` (`1.3936`), `gender_female` (`0.9823`), `writing score` (`0.9681`), `lunch_free/reduced` (`0.3258`), `gender_male` (`0.2635`).
- **Probability Calibration (`Random Forest`):**
  - Isotonic Regression improved Brier Score (`0.0628 → 0.0618`) and Log-Loss (`0.2075 → 0.2051`).
- **Unsupervised Segmentation & Anomaly Detection:**
  - `K-Means (K=3)` identified 3 clear academic tiers: Low (`~48–51`), Average (`~65–68`), and Top Performers (`~82–85`) (`DBI: 0.7923`, `CHI: 1398.5`, `Silhouette: 0.4060`).
  - `GaussianMixture (BIC)` selected `K=2` (`BIC: 5079.8`).
  - `IsolationForest (contamination=0.02)` flagged `20/1,000` anomalous multi-subject score profiles.
- **Model Compression (`PyTorch INT8`):**
  - Symmetric INT8 quantization on `m3_clf.fc1` reduced weight size `4x` (`3,584 → 896` bytes) with `0.00697` relative dequantization error.

---

## 6. Engineering Decisions (What Was Included vs. Excluded)

| Decision | Choice Made | Why |
|---|---|---|
| **Encoding** | `OrdinalEncoder` + `OneHotEncoder(handle_unknown="ignore")` | Max cardinality is only `6`; `TargetEncoder` is unnecessary and risks target leakage on small data. |
| **Polynomials** | Excluded from final regression | `Lasso (L1)` shrank `reading^2`, `reading*writing`, and `writing^2` to `0.0000` — relationship is linear. |
| **Count GLMs** | Excluded `Poisson` / `NegativeBinomial` | Exam marks (`0–100`) are bounded scores, not unbounded event counts. |
| **Ensemble Strategy** | `cv=5` `Stacking` & `OOF` over Holdout Blending | Preserves 100% of the `800`-row training pool instead of sacrificing rows to a static holdout blend. |
| **Deep Learning Scope** | Tabular MLPs, `LayerNorm`, `Dropout`, `CosineAnnealingLR`, `TabularResNet`, `INT8` | Excluded `CNN/ViT`, `RNN/LSTM/Transformers`, `DDP/FSDP`, and `Diffusion` (built for images/sequences/multi-GPU LLMs). |

---

## 7. Quickstart & Production Inference

### Run Full Pipelines
```bash
# 1. Classical ML pipeline + .pkl export + production checks
python "classical ml/main5.py"

# 2. PyTorch Deep Learning pipeline + .pt export + INT8 quantization
python "deep learning/main6.py"
```

### Inference Using Exported `.pkl` Pipelines
```python
import joblib
import pandas as pd

reg_model = joblib.load("classical ml/student_math_regressor_v1.pkl")
clf_model = joblib.load("classical ml/student_high_scorer_v1.pkl")

student = pd.DataFrame([{
    "gender": "female",
    "race/ethnicity": "group C",
    "parental level of education": "bachelor's degree",
    "lunch": "standard",
    "test preparation course": "completed",
    "reading score": 88,
    "writing score": 90,
}])

print("Predicted Math Score:", round(reg_model.predict(student)[0], 2))      # 77.65
print("High Scorer (>=80) Prob:", round(clf_model.predict_proba(student)[0, 1], 4))  # 0.8279
```

---

## 8. Limitations & Error Analysis

- **Small Sample Size (`1,000` rows):** Linear (`Ridge`) and stacking ensembles match or slightly outperform neural networks on regression (`R²: 0.8514` vs `0.8387`).
- **Multicollinearity:** `reading score` and `writing score` are strongly correlated (`r = 0.9546`, `VIF = 11.26`), making regularized (`Ridge`) or tree-based models preferable over unregularized OLS.
- **Residual Outliers:** Largest test-set regression error (`14.83` points) occurred on a student with high reading/writing (`86`/`87`) but unusually low `math score` (`61`), highlighting variance that demographic + language scores alone cannot capture.
