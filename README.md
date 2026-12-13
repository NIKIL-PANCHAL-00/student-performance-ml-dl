# Student Performance Prediction & Profiling — End-to-End Classical ML & PyTorch System

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189AB4)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-5.1.0-4B8BBE)
![SHAP](https://img.shields.io/badge/SHAP-0.54.1-ff4b4b)

> **Executive Summary:** A production-structured, leakage-free tabular machine learning and deep learning system built on `StudentsPerformance.csv` (`1,000` rows, `8` columns). On a strictly locked `200`-row test set, **StackingRegressor** achieves **`R² = 0.8514` (`RMSE = 5.718`)**, **LDA / OOF Meta-Learning** achieve **`ROC-AUC = 0.9726` / `PR-AUC = 0.9027` (`Acc = 0.9350`)**, and **TabularResNet (PyTorch)** reaches **`ROC-AUC = 0.9702` (`Acc = 0.9100`)** with **`4x` INT8 weight compression** (`0.00697` relative error).

---

## Table of Contents
1. [System Architecture](#1-system-architecture)
2. [6-Stage Engineering Pipeline](#2-6-stage-engineering-pipeline)
3. [Dataset & Problem Framing](#3-dataset--problem-framing)
4. [Verified Test-Set Benchmarks](#4-verified-test-set-benchmarks-locked-test-set--200-rows)
5. [Cross-Validation, Explainability & Diagnostics](#5-cross-validation-explainability--diagnostics)
6. [Engineering Decisions (Included vs. Excluded)](#6-engineering-decisions-included-vs-excluded)
7. [Production Artifacts & Inference](#7-production-artifacts--inference)
8. [Reproducibility, Limitations & Roadmap](#8-reproducibility-limitations--roadmap)

---

## 1. System Architecture

```mermaid
flowchart LR
    A["StudentsPerformance.csv<br/>(1,000 x 8 | 0 NaNs)"] --> B["Stratified Split FIRST<br/>Train 640 | Val 160 | Test 200"]
    B --> C["ColumnTransformer<br/>StandardScaler + Ordinal + OHE (14 dims)"]
    C --> D["Classical ML (classical ml/main5.py)<br/>Ridge, Huber, Quantile, XGBoost, Stacking, OOF"]
    C --> E["Deep Learning (deep learning/main6.py)<br/>StabilizedMLP, DeepReLUNet, TabularResNet"]
    D --> F["Diagnostics & Artifacts<br/>SHAP, Calibration, K-Means/GMM, IsolationForest<br/>.pkl Pipelines"]
    E --> G["Compression & Checkpoints<br/>CosineAnnealingLR, EarlyStopping<br/>INT8 Quantization + .pt Weights"]
```

---

## 2. 6-Stage Engineering Pipeline

| Stage | Entry Point | Core Scope & Deliverables |
|---|---|---|
| **1. NumPy** | `numpy/main.py` | Vectorized array operations, broadcasting, and numerical linear algebra foundations |
| **2. Pandas** | `pandas/main2.py` | Schema validation (`0` missing, `0` duplicates), EDA exports (`cleaned_students_eda.csv`, `students_ml_ready.csv`) |
| **3. Data Visualization** | `data vis/main3.py` | Score distributions, IQR outlier audits (`8` math, `6` reading, `5` writing), correlation heatmaps |
| **4. Maths & Statistics** | `maths/main4.py` | Descriptive statistics, hypothesis testing, covariance/linear algebra, and gradient optimization |
| **5. Classical ML** | `classical ml/main5.py` | Leak-free `Pipeline`, OLS/Ridge/Huber/Quantile, XGBoost, `RandomizedSearchCV`/Optuna, Stacking/OOF, SHAP, `.pkl` export |
| **6. Deep Learning** | `deep learning/main6.py` | PyTorch `StabilizedMLP`, `DeepReLUNet`, `TabularResNet` (`y = F(x) + x`), `CosineAnnealingLR`, INT8 quantization, `.pt` export |

---

## 3. Dataset & Problem Framing

- **Source:** `StudentsPerformance.csv` (`1,000` student records, `0` missing values, `0` duplicate rows).
- **Input Features (`7` raw → `14` encoded dimensions):**
  - **Numerical (`2`):** `reading score` (mean `69.169`), `writing score` (mean `68.054`)
  - **Ordinal (`1`):** `parental level of education` (`some high school` < `high school` < `some college` < `associate's degree` < `bachelor's degree` < `master's degree`)
  - **Nominal (`4`):** `gender`, `race/ethnicity`, `lunch`, `test preparation course`
- **Supervised Targets (`math score` dropped from `X` before splitting to guarantee zero target leakage):**
  - **Regression:** Predict continuous `math score` (`0–100`, mean `66.089`).
  - **Imbalanced Binary Classification:** Predict `High_Scorer` (`math score >= 80` → `19.3%` positive, `80.7%` negative).

---

## 4. Verified Test-Set Benchmarks (Locked Test Set = 200 Rows)

### Regression (`math score`)
| Model | Family | Test MAE | Test RMSE | Test R² | Notes |
|---|---|---:|---:|---:|---|
| `DummyRegressor` | Baseline | 11.500 | — | -0.0028 | Zero-skill mean baseline |
| `OLS (LinearRegression)` | Linear | 4.664 | 5.722 | 0.8511 | Unregularized linear baseline |
| `Ridge (L2)` | Linear (Reg) | **4.663** | 5.719 | 0.8513 | Stabilizes `reading`/`writing` multicollinearity (`VIF = 11.26`) |
| `HuberRegressor` | Robust | 4.664 | 5.721 | 0.8512 | Outlier-resistant linear model (`epsilon=1.35`) |
| `StackingRegressor (cv=5)` | Ensemble | 4.668 | **5.718** | **0.8514** | `Ridge` + `RF` + `XGB` → `Ridge(alpha=10)` meta-learner |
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
| `OOF Scratch Meta-Model` | Meta-Learning | — | 0.9718 | **0.9027** | 5-fold out-of-fold probability meta-features |
| `DeepReLUNet` | PyTorch DL | 0.9050 | 0.9697 | 0.8852 | `BCEWithLogitsLoss(pos_weight)` + `CosineAnnealingLR` |
| `TabularResNet` | PyTorch DL | 0.9100 | 0.9702 | 0.8937 | Residual skip connection (`y = F(x) + x`) |

---

## 5. Cross-Validation, Explainability & Diagnostics

- **5-Fold Cross-Validation (`X_temp = 800` rows, zero leakage):**
  - `StratifiedKFold` Classification (`LogisticRegression` Pipeline): `ROC-AUC = 0.9702 +/- 0.0071`
  - `KFold` Regression (`Ridge` Pipeline): `R² = 0.8755 +/- 0.0208`
  - `RandomizedSearchCV` (XGBoost): `0.9636` | `Optuna` (Bayesian TPE): `0.9610`
- **SHAP Global Explainability (`TreeExplainer` on Test Set):**
  - Top drivers (`Mean |SHAP|`): `reading score` (`1.3936`), `gender_female` (`0.9823`), `writing score` (`0.9681`), `lunch_free/reduced` (`0.3258`), `gender_male` (`0.2635`).
- **Probability Calibration (`Random Forest`):**
  - Isotonic Regression improved Brier Score (`0.0628 → 0.0618`) and Log-Loss (`0.2075 → 0.2051`).
- **Unsupervised Profiling & Anomaly Detection:**
  - `K-Means (K=3)` segmented students into Low (`~48–51`), Average (`~65–68`), and Top (`~82–85`) tiers (`DBI: 0.7923`, `CHI: 1398.5`, `Silhouette: 0.4060`).
  - `GaussianMixture (BIC)` selected `K=2` (`BIC: 5079.8`).
  - `IsolationForest (contamination=0.02)` flagged `20/1,000` anomalous multi-subject score profiles.
- **Model Compression (`PyTorch INT8`):**
  - Symmetric INT8 quantization on `m3_clf.fc1` reduced weight footprint `4x` (`3,584 → 896` bytes) with `0.00697` relative dequantization error.

---

## 6. Engineering Decisions (Included vs. Excluded)

| Decision | Choice Made | Engineering Rationale |
|---|---|---|
| **Encoding** | `OrdinalEncoder` + `OneHotEncoder(handle_unknown="ignore")` | Max cardinality is `6`; `TargetEncoder` is unnecessary and risks leakage on `640` train rows. |
| **Polynomials** | Excluded from final regression | `Lasso (L1)` shrank `reading^2`, `reading*writing`, and `writing^2` to `0.0000` — relationship is linear. |
| **Count GLMs** | Excluded `Poisson` / `NegativeBinomial` | Exam marks (`0–100`) are bounded scores, not unbounded event counts. |
| **Ensemble Strategy** | `cv=5` `Stacking` & `OOF` over Holdout Blending | Preserves 100% of the `800`-row training pool instead of sacrificing rows to a static holdout blend. |
| **Deep Learning Scope** | Tabular MLPs, `LayerNorm`, `Dropout`, `CosineAnnealingLR`, `TabularResNet`, `INT8` | Excluded `CNN/ViT`, `RNN/LSTM/Transformers`, `DDP/FSDP`, and `Diffusion` (built for images/sequences/multi-GPU LLMs). |

---

## 7. Production Artifacts & Inference

### Exported Model Inventory
| Artifact | Format | Task | Input Schema |
|---|---|---|---|
| `classical ml/student_high_scorer_v1.pkl` | `joblib` Pipeline | Binary (`math >= 80`) | Raw 7-column `DataFrame` |
| `classical ml/student_math_regressor_v1.pkl` | `joblib` Pipeline | Regression (`math score`) | Raw 7-column `DataFrame` |
| `deep learning/student_mlp_clf_v1.pt` | PyTorch `state_dict` | Binary (`math >= 80`) | 14-dim preprocessed `float32` tensor |
| `deep learning/student_mlp_reg_v1.pt` | PyTorch `state_dict` | Regression (`math score`) | 14-dim preprocessed `float32` tensor |

### Run Pipelines & Inference
```bash
# 1. Classical ML pipeline + .pkl export + production checks
python "classical ml/main5.py"

# 2. PyTorch Deep Learning pipeline + .pt export + INT8 quantization
python "deep learning/main6.py"
```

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

print("Predicted Math Score:", round(reg_model.predict(student)[0], 2))           # 77.65
print("High Scorer (>=80) Prob:", round(clf_model.predict_proba(student)[0, 1], 4))  # 0.8279
```

---

## 8. Reproducibility, Limitations & Roadmap

- **Reproducibility Contract:** All splits, classical estimators, and PyTorch models are seeded (`random_state=42`, `np.random.seed(42)`, `torch.manual_seed(42)`) and verified end-to-end on CPU with exit code `0`.
- **Small Sample Size (`1,000` rows):** Regularized linear (`Ridge`) and stacking ensembles match or outperform neural networks on regression (`R²: 0.8514` vs `0.8387`).
- **Multicollinearity:** `reading score` and `writing score` are strongly correlated (`r = 0.9546`, `VIF = 11.26`), making regularized (`Ridge`) or tree-based models preferable over unregularized OLS.
- **Error Analysis:** Largest test-set regression residual (`14.83` points) occurred on a student with high reading/writing (`86`/`87`) but low `math score` (`61`), reflecting variance outside the 7 observed features.
- **Planned MLOps Extensions:** Wrap `.pkl` pipelines behind a `FastAPI` `/predict` microservice, build a `Streamlit` interactive UI, and add PSI/KS data-drift monitoring.


---

## Results, Limitations & Model Selection

### Model Comparison (Same 200-Row Test Split)
- **Simple / Linear ML (Ridge Regression)**: Test MAE `4.663`, RMSE `5.719`, $R^2$ `0.8513`.
- **Advanced ML (Tuned XGBoost / Stacking Clf)**: Test ROC-AUC `~0.9650–0.9712`, PR-AUC `~0.8995`.
- **Deep Learning (`DeepReLUNet` / `TabularResNet`)**: Clf Test ROC-AUC `0.9697–0.9702`, Reg Test MAE `4.819`, $R^2$ `0.8387`.

### Model Selection
- **Regression (`math score`)**: **Ridge Regression (`student_math_regressor_v1.pkl`)** selected for production due to highest $R^2$ (`0.8513`), lowest MAE (`4.663`), and fast, interpretable inference.
- **Classification (`math >= 80`)**: **Calibrated Classical ML Pipeline (`student_high_scorer_v1.pkl`)** selected for production; `TabularResNet` / `DeepReLUNet` (`student_mlp_clf_v1.pt`) provides comparable ROC-AUC (`0.9702`) for deep learning parity.

### Limitations
- Dataset size is small (`1000` rows), so deep learning models do not outperform regularized linear/tree models on tabular features.
- `reading score` and `writing score` are strongly collinear ($r \approx 0.955$), which requires regularization (Ridge) for stable linear coefficients.
