from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    TheilSenRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
# from scipy import stats  # Real-world predictive ML me residual normality test zaroori nahi hota
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import export_text
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier, XGBRegressor
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
# from sklearn.naive_bayes import MultinomialNB  # Sirf NLP/text word counts ke liye hota hai, tabular scores ke liye nahi

# ==============================================================================
# MODULE 1: ML Workflow, Train-Val-Test Split, Data Leakage & Bias-Variance
# Dataset: StudentsPerformance.csv (1000 rows, 8 columns)
# ==============================================================================

# 1. Load Dataset
DATA_PATH = Path(__file__).resolve().parent.parent / "StudentsPerformance.csv"
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# 2. Problem Framing (Target + Feature Separation, No Target Leakage)
# Regression target: math score
# Classification target: High_Scorer (math score >= 80 -> 1, else 0)
y_reg = df["math score"].copy()
y_clf = (df["math score"] >= 80).astype(int)

# Drop 'math score' from features taaki target leakage na ho!
X = df.drop(columns=["math score"])
num_cols = ["reading score", "writing score"]
cat_cols = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]

print(f"\nClassification Target Distribution (math >= 80):")
print(y_clf.value_counts(normalize=True).round(4).to_dict())

# 3. PEHLE Train / Validation / Test Split Karo! (Zero Data Leakage)
# Test Set (20% = 200 rows) ko bilkul end tak lock rakhte hain
X_temp, X_test, y_temp_clf, y_test_clf, y_temp_reg, y_test_reg = train_test_split(
    X, y_clf, y_reg, test_size=0.20, random_state=42, stratify=y_clf
)

# Bache hue 80% (800 rows) ko Train (640) aur Validation (160) mein split karo
X_train, X_val, y_train_clf, y_val_clf, y_train_reg, y_val_reg = train_test_split(
    X_temp, y_temp_clf, y_temp_reg, test_size=0.20, random_state=42, stratify=y_temp_clf
)

print(
    f"\nSplit Shapes -> Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}"
)
print(
    f"Class 1 Ratio -> Train: {y_train_clf.mean():.4f} | "
    f"Val: {y_val_clf.mean():.4f} | Test: {y_test_clf.mean():.4f}"
)

# 4. Data Leakage Demo (Wrong Way vs Right Way)
# WRONG WAY (Data Leakage — Kabhi mat karna!):
# scaler = StandardScaler()
# X_scaled_leaky = scaler.fit_transform(X[num_cols])  # <-- Val & Test ka mean/std leak ho gaya!

# RIGHT WAY (Zero Data Leakage — Production Standard):
scaler = StandardScaler()
X_train_num_scaled = scaler.fit_transform(X_train[num_cols])  # Mean & Std SIRF Train se seekha
X_val_num_scaled = scaler.transform(X_val[num_cols])          # Wahi Train wala Mean & Std apply kiya
X_test_num_scaled = scaler.transform(X_test[num_cols])        # Wahi Train wala Mean & Std apply kiya

print("\nZero-Leakage StandardScaler Check (reading & writing scores):")
print(
    f"Train Scaled Mean: {np.round(X_train_num_scaled.mean(axis=0), 4)} | "
    f"Std: {np.round(X_train_num_scaled.std(axis=0), 4)}"
)
print(
    f"Test Scaled Mean : {np.round(X_test_num_scaled.mean(axis=0), 4)} | "
    f"Std: {np.round(X_test_num_scaled.std(axis=0), 4)}"
)

# 5. Bias-Variance Tradeoff Demo (EDUCATIONAL DEMO ONLY — Real-world pipeline me iski zaroorat nahi;
#    real projects me Module 14 ki Cross-Validation / Learning Curve use hoti hai)
# print("\nBias-Variance Tradeoff (High_Scorer classification on reading & writing scores):")
# for label, depth in [
#     ("Underfitting (High Bias, max_depth=1)   ", 1),
#     ("Sweet Spot (Balanced, max_depth=3)      ", 3),
#     ("Overfitting (High Variance, depth=None) ", None),
# ]:
#     dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
#     dt.fit(X_train_num_scaled, y_train_clf)
#     train_acc = accuracy_score(y_train_clf, dt.predict(X_train_num_scaled))
#     val_acc = accuracy_score(y_val_clf, dt.predict(X_val_num_scaled))
#     print(f"{label} -> Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

# ==============================================================================
# MODULE 2: Linear Regression (OLS, 5 Assumptions, MAE/MSE/RMSE, R^2 & Adj R^2)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 2: Linear Regression (OLS) — Predicting 'math score'")
print("=" * 70)

# 1. Train OLS Linear Regression on Zero-Leakage Scaled Numerical Features
ols_model = LinearRegression()
ols_model.fit(X_train_num_scaled, y_train_reg)

print("Weights (reading, writing):", np.round(ols_model.coef_, 4))
print("Intercept (b):", round(ols_model.intercept_, 4))

# 2. Predict & Evaluate on Validation Set (Test Set ko abhi lock rakha hai!)
y_val_pred_ols = ols_model.predict(X_val_num_scaled)

mae_ols = mean_absolute_error(y_val_reg, y_val_pred_ols)
# mse_ols = mean_squared_error(y_val_reg, y_val_pred_ols)  # RMSE original units me hai, MSE redundant hai
rmse_ols = np.sqrt(mean_squared_error(y_val_reg, y_val_pred_ols))
r2_ols = r2_score(y_val_reg, y_val_pred_ols)

# Adjusted R^2 calculation: 1 - (1 - R^2) * (n - 1) / (n - p - 1)
n_val, p_val = X_val_num_scaled.shape[0], X_val_num_scaled.shape[1]
adj_r2_ols = 1 - (1 - r2_ols) * (n_val - 1) / (n_val - p_val - 1) if n_val > p_val + 1 else r2_ols

print(
    f"Val MAE: {mae_ols:.3f} | RMSE: {rmse_ols:.3f} | "
    f"R^2: {r2_ols:.4f} | Adj R^2: {adj_r2_ols:.4f}"
)

# 3. Multicollinearity Check (VIF) — Real-world me Ridge/Lasso justify karne ke liye useful hai
corr_reading_writing = np.corrcoef(
    X_train["reading score"], X_train["writing score"]
)[0, 1]
vif_rw = 1.0 / (1.0 - corr_reading_writing ** 2)
print(
    f"Multicollinearity Check (r={corr_reading_writing:.4f}) -> VIF: {vif_rw:.2f} "
    "(>5 = High Multicollinearity)"
)

# Statistical Inference Assumptions (Predictive ML pipeline me zaroori nahi, Maths module me cover ho chuka):
# residuals_ols = y_val_reg - y_val_pred_ols
# shapiro_stat, shapiro_p = stats.shapiro(residuals_ols)
# print(f"Residual Mean: {residuals_ols.mean():.4f} | Shapiro p-value: {shapiro_p:.4f}")

# ==============================================================================
# MODULE 3: Regularization (Ridge, Lasso, ElasticNet) — Polynomial commented out
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 3: Regularization (Ridge, Lasso & ElasticNet)")
print("=" * 70)

# Raw unscaled train/val numerical features use karenge kyunki make_pipeline ke andar
# StandardScaler() har step me leak-free tarike se fit hoga!
X_train_num_raw = X_train[num_cols]
X_val_num_raw = X_val[num_cols]

# Note: PolynomialFeatures(degree=2) is dataset me zaroori nahi hai (relationship linear hai,
# Lasso ne sabhi degree-2 terms ko 0.0000 kar diya tha), isliye comment out kar diya hai.
# 1. Ridge Regression (L2) — Multicollinearity (VIF=11.26) ko stabilize karta hai
ridge_pipe = make_pipeline(
    # PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Ridge(alpha=1.0, random_state=42),
)

# 2. Lasso Regression (L1) — Weak features ko exact 0 karta hai
lasso_pipe = make_pipeline(
    # PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Lasso(alpha=0.1, max_iter=5000, random_state=42),
)

# 3. ElasticNet (50% L1 + 50% L2)
enet_pipe = make_pipeline(
    # PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=42),
)

for name, pipe in [
    ("Ridge (L2)               ", ridge_pipe),
    ("Lasso (L1)               ", lasso_pipe),
    ("ElasticNet (L1 + L2)     ", enet_pipe),
]:
    pipe.fit(X_train_num_raw, y_train_reg)
    preds = pipe.predict(X_val_num_raw)
    mae = mean_absolute_error(y_val_reg, preds)
    rmse = np.sqrt(mean_squared_error(y_val_reg, preds))
    r2 = r2_score(y_val_reg, preds)
    print(f"{name} -> Val MAE: {mae:.3f} | RMSE: {rmse:.3f} | R^2: {r2:.4f}")

# Polynomial weights inspection (PolynomialFeatures commented hai, isliye zaroori nahi):
# poly_names = lasso_pipe.named_steps["polynomialfeatures"].get_feature_names_out(num_cols)
# lasso_coefs = lasso_pipe.named_steps["lasso"].coef_
# print("\nLasso (L1) Polynomial Weights (0 = dropped):")
# for fname, coef in zip(poly_names, lasso_coefs):
#     print(f"  {fname:30s}: {coef:.4f}")

# ==============================================================================
# MODULE 4: Logistic Regression (Sigmoid, Log-Loss, Threshold Tuning & Softmax)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 4: Logistic Regression — Binary (math >= 80) & Multiclass Softmax")
print("=" * 70)

# 1. Binary Classification: Predict High_Scorer (math score >= 80)
# Scikit-Learn me 'C' = 1 / alpha (Chhota C = Strong Reg, Bada C = Weak Reg)
log_pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1.0, random_state=42),
)
log_pipe.fit(X_train_num_raw, y_train_clf)

# Exact Probabilities: P(Class 1)
val_probs = log_pipe.predict_proba(X_val_num_raw)[:, 1]
print("First 5 Predicted Probabilities (Class 1):", np.round(val_probs[:5], 3))

# Default 0.5 threshold vs Custom 0.3 threshold
preds_default = (val_probs >= 0.5).astype(int)
preds_custom = (val_probs >= 0.3).astype(int)

print(
    f"Val Log-Loss: {log_loss(y_val_clf, val_probs):.4f} | "
    f"Acc (0.5): {accuracy_score(y_val_clf, preds_default):.4f} | "
    f"Acc (0.3): {accuracy_score(y_val_clf, preds_custom):.4f}"
)
print(
    f"Predicted Positives -> Threshold 0.5: {preds_default.sum()} | "
    f"Threshold 0.3: {preds_custom.sum()} (Actual: {y_val_clf.sum()})"
)

# 2. Multiclass Softmax Regression (Optional — humara main target Binary High_Scorer hai, isliye commented):
# y_train_mc = pd.cut(y_train_reg, bins=[-1, 59, 79, 100], labels=[0, 1, 2]).astype(int)
# y_val_mc = pd.cut(y_val_reg, bins=[-1, 59, 79, 100], labels=[0, 1, 2]).astype(int)
# softmax_pipe = make_pipeline(
#     StandardScaler(),
#     LogisticRegression(C=1.0, max_iter=1000, random_state=42),
# )
# softmax_pipe.fit(X_train_num_raw, y_train_mc)
# mc_probs = softmax_pipe.predict_proba(X_val_num_raw)
# print("\nSoftmax 3-Class Probabilities (first 3 val students, row sum = 1.0):")
# print(np.round(mc_probs[:3], 3))
# print(f"Softmax 3-Class Val Accuracy: {accuracy_score(y_val_mc, softmax_pipe.predict(X_val_num_raw)):.4f}")

# ==============================================================================
# MODULE 5: Classification Metrics & Imbalanced Data (math >= 80 -> ~19.3% Pos)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 5: Classification Metrics & Imbalanced Handling (class_weight='balanced')")
print("=" * 70)

# class_weight='balanced' lagane se minority class (High_Scorer) ko zyada weight milta hai
bal_log_pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", C=1.0, random_state=42),
)
bal_log_pipe.fit(X_train_num_raw, y_train_clf)

bal_preds = bal_log_pipe.predict(X_val_num_raw)
bal_probs = bal_log_pipe.predict_proba(X_val_num_raw)[:, 1]

print("Confusion Matrix (Balanced Logistic Regression):\n", confusion_matrix(y_val_clf, bal_preds))
print("\nClassification Report:\n", classification_report(y_val_clf, bal_preds, digits=3))
print(f"ROC-AUC Score: {roc_auc_score(y_val_clf, bal_probs):.4f}")
print(f"PR-AUC Score : {average_precision_score(y_val_clf, bal_probs):.4f}")

# ==============================================================================
# MODULE 6: Feature Engineering, Encoding, Feature Selection & Master Pipeline
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 6: ColumnTransformer + Master Pipeline (All 7 Features)")
print("=" * 70)

# Column groups (X me total 7 columns hain: 2 numeric + 4 nominal + 1 ordinal)
nom_cols = ["gender", "race/ethnicity", "lunch", "test preparation course"]
ord_cols = ["parental level of education"]
edu_order = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]

# 1. Sub-pipelines (Production-safe: SimpleImputer handles future unseen NaNs)
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

nom_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

ord_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ord", OrdinalEncoder(categories=[edu_order])),
])

# 2. ColumnTransformer sabko parallel combine karega
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, num_cols),
        ("nom", nom_pipeline, nom_cols),
        ("ord", ord_pipeline, ord_cols),
    ]
)

# 3. Master Classification Pipeline (Preprocess -> Balanced LogisticRegression)
# Note: Encoding ke baad sirf 14 features hi hain, isliye SelectKBest zaroori nahi (commented)
master_clf_pipe = Pipeline([
    ("prep", preprocessor),
    # ("select", SelectKBest(score_func=f_classif, k=10)),
    ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
])

master_clf_pipe.fit(X_train, y_train_clf)
m6_clf_probs = master_clf_pipe.predict_proba(X_val)[:, 1]
print(
    f"Full-Feature Clf Pipeline -> Val ROC-AUC: {roc_auc_score(y_val_clf, m6_clf_probs):.4f} | "
    f"PR-AUC: {average_precision_score(y_val_clf, m6_clf_probs):.4f}"
)

# 4. Master Regression Pipeline (Preprocess -> Ridge) — Dekho R^2 kitna jump karta hai!
master_reg_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", Ridge(alpha=1.0, random_state=42)),
])

master_reg_pipe.fit(X_train, y_train_reg)
m6_reg_preds = master_reg_pipe.predict(X_val)
print(
    f"Full-Feature Reg Pipeline -> Val MAE: {mean_absolute_error(y_val_reg, m6_reg_preds):.3f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_val_reg, m6_reg_preds)):.3f} | "
    f"R^2: {r2_score(y_val_reg, m6_reg_preds):.4f}"
)

# Production deployment ke liye final pipeline Module 15 me joblib.dump() se save karenge
# joblib.dump(master_clf_pipe, "student_high_scorer_v1.pkl")

# ==============================================================================
# MODULE 7: KNN & Naive Bayes (KD-Tree, Scaling & GaussianNB)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 7: KNN (KD-Tree) & Gaussian Naive Bayes — High_Scorer (math >= 80)")
print("=" * 70)

# 1. KNN with Scaling (preprocessor me StandardScaler hai) & KD-Tree (14 dims < 20)
# Odd K (e.g., 5) rakhte hain taaki binary voting me tie na ho
knn_pipe = Pipeline([
    ("prep", preprocessor),
    ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean", algorithm="kd_tree")),
])

# 2. Gaussian Naive Bayes (Continuous / Tabular features ke liye)
gnb_pipe = Pipeline([
    ("prep", preprocessor),
    ("gnb", GaussianNB()),
])

for name, pipe in [
    ("KNN (K=5, kd_tree)       ", knn_pipe),
    ("Gaussian Naive Bayes     ", gnb_pipe),
]:
    pipe.fit(X_train, y_train_clf)
    preds = pipe.predict(X_val)
    probs = pipe.predict_proba(X_val)[:, 1]
    print(
        f"{name} -> Val Acc: {accuracy_score(y_val_clf, preds):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_val_clf, probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_val_clf, probs):.4f}"
    )

# Note: MultinomialNB(alpha=1.0) + Laplace Smoothing sirf Text/NLP word counts ke liye hota hai,
# negative scaled tabular scores par run bhi nahi hota — isliye is dataset me skip kiya gaya hai.

# ==============================================================================
# MODULE 8: Support Vector Machines (SVM — Linear vs RBF Kernel & Support Vectors)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 8: Support Vector Machines (Linear vs RBF Kernel)")
print("=" * 70)

# StandardScaler mandatory hai — preprocessor me already included hai!
linear_svm_pipe = Pipeline([
    ("prep", preprocessor),
    ("svc", SVC(kernel="linear", C=1.0, probability=True, class_weight="balanced", random_state=42)),
])

# RBF Kernel SVM is dataset par zaroori nahi (data mostly linear hai, Linear SVM zyada fast/clean hai):
# rbf_svm_pipe = Pipeline([
#     ("prep", preprocessor),
#     ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)),
# ])

for name, pipe in [
    ("Linear SVM (C=1.0)       ", linear_svm_pipe),
    # ("RBF SVM (C=1.0, scale)   ", rbf_svm_pipe),
]:
    pipe.fit(X_train, y_train_clf)
    preds = pipe.predict(X_val)
    probs = pipe.predict_proba(X_val)[:, 1]
    n_sv = len(pipe.named_steps["svc"].support_vectors_)
    print(
        f"{name} -> Val Acc: {accuracy_score(y_val_clf, preds):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_val_clf, probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_val_clf, probs):.4f} | "
        f"Support Vectors: {n_sv}/{len(X_train)}"
    )

# ==============================================================================
# MODULE 9: Decision Trees (Gini vs Entropy, Pre-Pruning & Post-Pruning)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 9: Decision Trees (No StandardScaler! Pre/Post Pruning + Rules)")
print("=" * 70)

# Trees scaling-invariant hote hain — isliye numericals par sirf SimpleImputer (bina StandardScaler)
tree_preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("nom", nom_pipeline, nom_cols),
        ("ord", ord_pipeline, ord_cols),
    ]
)

# 1. Unconstrained Tree (Sirf overfitting demo ke liye tha — real-world me kabhi deploy nahi karte)
# overfit_tree = Pipeline([
#     ("prep", tree_preprocessor),
#     ("dt", DecisionTreeClassifier(criterion="gini", random_state=42)),
# ])

# 2. Pre-Pruned Tree (Real-world standard: max_depth aur min_samples_leaf se control)
pre_pruned_tree = Pipeline([
    ("prep", tree_preprocessor),
    ("dt", DecisionTreeClassifier(
        criterion="entropy", max_depth=4, min_samples_leaf=5,
        class_weight="balanced", random_state=42
    )),
])

# 3. Post-Pruned Tree (Pre-pruned se weak tha, isliye commented)
# post_pruned_tree = Pipeline([
#     ("prep", tree_preprocessor),
#     ("dt", DecisionTreeClassifier(ccp_alpha=0.01, class_weight="balanced", random_state=42)),
# ])

for name, pipe in [
    # ("Overfit Tree (no limit) ", overfit_tree),
    ("Pre-Pruned (depth=4)    ", pre_pruned_tree),
    # ("Post-Pruned (ccp=0.01)  ", post_pruned_tree),
]:
    pipe.fit(X_train, y_train_clf)
    tr_acc = accuracy_score(y_train_clf, pipe.predict(X_train))
    val_acc = accuracy_score(y_val_clf, pipe.predict(X_val))
    val_auc = roc_auc_score(y_val_clf, pipe.predict_proba(X_val)[:, 1])
    print(f"{name} -> Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} | Val ROC-AUC: {val_auc:.4f}")

# Human-Readable Tree Rules (Pre-Pruned Tree)
tree_feat_names = pre_pruned_tree.named_steps["prep"].get_feature_names_out()
print("\nLearned Decision Tree Rules (Top 2 Levels):")
print(export_text(pre_pruned_tree.named_steps["dt"], feature_names=list(tree_feat_names), max_depth=2))

# ==============================================================================
# MODULE 10: Bagging & Random Forest (OOB Score & Permutation Importance)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 10: Random Forest (OOB Score & Permutation Importance)")
print("=" * 70)

# 1. Random Forest Classifier with OOB Score & Parallel CPU Cores (n_jobs=-1)
rf_clf_pipe = Pipeline([
    ("prep", tree_preprocessor),
    ("rf", RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        max_depth=8,
        oob_score=True,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )),
])
rf_clf_pipe.fit(X_train, y_train_clf)

rf_preds = rf_clf_pipe.predict(X_val)
rf_probs = rf_clf_pipe.predict_proba(X_val)[:, 1]
oob_acc = rf_clf_pipe.named_steps["rf"].oob_score_

print(
    f"RF Classifier -> OOB Acc: {oob_acc:.4f} | Val Acc: {accuracy_score(y_val_clf, rf_preds):.4f} | "
    f"ROC-AUC: {roc_auc_score(y_val_clf, rf_probs):.4f} | PR-AUC: {average_precision_score(y_val_clf, rf_probs):.4f}"
)

# 2. Random Forest Regressor (math score)
rf_reg_pipe = Pipeline([
    ("prep", tree_preprocessor),
    ("rf", RandomForestRegressor(n_estimators=200, max_depth=8, oob_score=True, n_jobs=-1, random_state=42)),
])
rf_reg_pipe.fit(X_train, y_train_reg)
rf_reg_preds = rf_reg_pipe.predict(X_val)
print(
    f"RF Regressor  -> OOB R^2: {rf_reg_pipe.named_steps['rf'].oob_score_:.4f} | "
    f"Val MAE: {mean_absolute_error(y_val_reg, rf_reg_preds):.3f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_val_reg, rf_reg_preds)):.3f} | "
    f"R^2: {r2_score(y_val_reg, rf_reg_preds):.4f}"
)

# 3. Permutation Importance (Production Standard — Validation Set par raw 7 columns ki asli importance)
perm = permutation_importance(
    rf_clf_pipe, X_val, y_val_clf, n_repeats=10, scoring="roc_auc", random_state=42, n_jobs=-1
)
print("\nPermutation Importance (ROC-AUC drop on Val Set):")
for feat, imp in sorted(zip(X_val.columns, perm.importances_mean), key=lambda t: -t[1]):
    print(f"  {feat:28s}: {imp:.4f}")

# ==============================================================================
# MODULE 11: Boosting Mastery (AdaBoost, GradientBoosting, XGBoost, LGBM, CatBoost)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 11: Boosting Mastery — Classification & Regression")
print("=" * 70)

# 1. AdaBoost & Scikit-Learn Gradient Boosting (XGBoost ke aane ke baad real-world me redundant/slow hain;
#    AdaBoost outliers par overfit karta hai — isliye commented)
# ada_pipe = Pipeline([
#     ("prep", tree_preprocessor),
#     ("ada", AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42)),
# ])
# gb_clf_pipe = Pipeline([
#     ("prep", tree_preprocessor),
#     ("gb", GradientBoostingClassifier(
#         n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
#     )),
# ])
# for name, pipe in [
#     ("AdaBoost Classifier      ", ada_pipe),
#     ("GradientBoosting Clf     ", gb_clf_pipe),
# ]:
#     pipe.fit(X_train, y_train_clf)
#     probs = pipe.predict_proba(X_val)[:, 1]
#     print(
#         f"{name} -> Val ROC-AUC: {roc_auc_score(y_val_clf, probs):.4f} | "
#         f"PR-AUC: {average_precision_score(y_val_clf, probs):.4f}"
#     )

# 2. XGBoost Classifier with Early Stopping, Regularization & Imbalance Weight
# Zero-leakage: tree_preprocessor ko SIRF X_train par fit karke X_val transform karte hain
X_train_tree = tree_preprocessor.fit_transform(X_train)
X_val_tree = tree_preprocessor.transform(X_val)
imbalance_ratio = (y_train_clf == 0).sum() / (y_train_clf == 1).sum()

xgb_clf = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=imbalance_ratio,
    early_stopping_rounds=30,
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
)
xgb_clf.fit(X_train_tree, y_train_clf, eval_set=[(X_val_tree, y_val_clf)], verbose=False)
xgb_probs = xgb_clf.predict_proba(X_val_tree)[:, 1]
print(
    f"XGBoost Classifier       -> Val ROC-AUC: {roc_auc_score(y_val_clf, xgb_probs):.4f} | "
    f"PR-AUC: {average_precision_score(y_val_clf, xgb_probs):.4f} (Best Trees: {xgb_clf.best_iteration})"
)

# 3. XGBoost Regressor (math score)
xgb_reg = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    early_stopping_rounds=30,
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1,
)
xgb_reg.fit(X_train_tree, y_train_reg, eval_set=[(X_val_tree, y_val_reg)], verbose=False)
xgb_reg_preds = xgb_reg.predict(X_val_tree)
print(
    f"XGBoost Regressor        -> Val MAE: {mean_absolute_error(y_val_reg, xgb_reg_preds):.3f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_val_reg, xgb_reg_preds)):.3f} | "
    f"R^2: {r2_score(y_val_reg, xgb_reg_preds):.4f} (Best Trees: {xgb_reg.best_iteration})"
)

# 4. LightGBM & CatBoost (1000 rows chhote dataset par LightGBM leaf-wise overfit kar sakta hai,
#    aur max cardinality 6 hone se CatBoost zaroori nahi — XGBoost kaafi hai)
# try:
#     from lightgbm import LGBMClassifier
#     lgbm_pipe = Pipeline([
#         ("prep", tree_preprocessor),
#         ("lgbm", LGBMClassifier(
#             n_estimators=500, learning_rate=0.05, num_leaves=15, max_depth=5,
#             subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
#             random_state=42, verbose=-1
#         )),
#     ])
#     lgbm_pipe.fit(X_train, y_train_clf)
#     lgbm_probs = lgbm_pipe.predict_proba(X_val)[:, 1]
#     print(
#         f"LightGBM Classifier      -> Val ROC-AUC: {roc_auc_score(y_val_clf, lgbm_probs):.4f} | "
#         f"PR-AUC: {average_precision_score(y_val_clf, lgbm_probs):.4f}"
#     )
# except ImportError:
#     print("LightGBM not installed (optional): pip install lightgbm")
#
# try:
#     from catboost import CatBoostClassifier
#     cat = CatBoostClassifier(
#         iterations=500, learning_rate=0.05, depth=5,
#         auto_class_weights="Balanced", eval_metric="AUC",
#         random_seed=42, verbose=0
#     )
#     cat.fit(X_train, y_train_clf, cat_features=cat_cols, eval_set=(X_val, y_val_clf), early_stopping_rounds=30)
#     cat_probs = cat.predict_proba(X_val)[:, 1]
#     print(
#         f"CatBoost Classifier      -> Val ROC-AUC: {roc_auc_score(y_val_clf, cat_probs):.4f} | "
#         f"PR-AUC: {average_precision_score(y_val_clf, cat_probs):.4f}"
#     )
# except ImportError:
#     print("CatBoost not installed (optional): pip install catboost")

# ==============================================================================
# MODULE 12: Clustering (K-Means, Elbow & Silhouette, DBSCAN & Hierarchical)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 12: Clustering — Student Score Profiles (math, reading, writing)")
print("=" * 70)

score_cols = ["math score", "reading score", "writing score"]
X_scores_scaled = StandardScaler().fit_transform(df[score_cols])  # Scaling mandatory!

# 1. K-Means + Elbow (WCSS/Inertia) & Silhouette Score
best_k, best_sil, best_labels = None, -1.0, None
for k in [2, 3, 4, 5]:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels = km.fit_predict(X_scores_scaled)
    sil = silhouette_score(X_scores_scaled, labels)
    print(f"K-Means K={k} | Inertia (WCSS): {km.inertia_:7.1f} | Silhouette: {sil:.4f}")
    if sil > best_sil:
        best_k, best_sil, best_labels = k, sil, labels

# Inspect K=3 student segments (Low / Medium / High performers)
km3 = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
df_cluster_profile = df[score_cols].copy()
df_cluster_profile["Cluster"] = km3.fit_predict(X_scores_scaled)
print("\nK=3 Student Segment Mean Scores:")
print(df_cluster_profile.groupby("Cluster")[score_cols].mean().round(2))

# 2. DBSCAN (Continuous bell-shaped scores par density gaps nahi hain; anomaly ke liye Module 13 IsolationForest better hai)
# dbscan = DBSCAN(eps=0.5, min_samples=6)
# db_labels = dbscan.fit_predict(X_scores_scaled)
# n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
# n_db_noise = list(db_labels).count(-1)
# print(f"\nDBSCAN (eps=0.5, min_samples=6) -> Clusters: {n_db_clusters} | Noise/Outlier students (-1): {n_db_noise}")

# 3. Hierarchical (K-Means se kam Silhouette 0.3737 vs 0.4060 diya, isliye K-Means kaafi hai)
# agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
# agg_labels = agg.fit_predict(X_scores_scaled)
# print(f"Hierarchical (Ward, K=3) Silhouette: {silhouette_score(X_scores_scaled, agg_labels):.4f}")

# ==============================================================================
# MODULE 13: Dimensionality Reduction (PCA, t-SNE) & Anomaly Detection (Isolation Forest)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 13: PCA, t-SNE & Isolation Forest Anomaly Detection")
print("=" * 70)

# 1. PCA (Sirf 3 score columns / 14 total features hain — real-world me dimension reduction zaroori nahi)
# pca = PCA(n_components=0.95, random_state=42)
# X_scores_pca = pca.fit_transform(X_scores_scaled)
# print(
#     f"PCA (95% var): {X_scores_scaled.shape[1]} score dims -> {X_scores_pca.shape[1]} PCs | "
#     f"Explained Variance Ratios: {np.round(pca.explained_variance_ratio_, 4)}"
# )

# 2. t-SNE (Sirf 2D plotting ke liye hota hai, transform() nahi hota — production me zaroori nahi)
# tsne = TSNE(n_components=2, perplexity=30, random_state=42)
# X_scores_tsne = tsne.fit_transform(X_scores_scaled)
# print(f"t-SNE 2D Projection Shape: {X_scores_tsne.shape}")

# 3. Isolation Forest: Multi-subject anomalous student score profiles detect karna (~2%)
iso = IsolationForest(n_estimators=150, contamination=0.02, random_state=42)
iso_preds = iso.fit_predict(df[score_cols])  # +1 = Normal, -1 = Anomaly
anomaly_idx = np.where(iso_preds == -1)[0]
print(f"Isolation Forest detected {len(anomaly_idx)} anomalous students out of {len(df)}:")
print(df.loc[anomaly_idx[:5], score_cols])

# ==============================================================================
# MODULE 14: Cross-Validation & Hyperparameter Tuning (KFold, StratifiedKFold, Search)
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 14: Cross-Validation & Hyperparameter Tuning (Zero Leakage)")
print("=" * 70)

# 1. Stratified 5-Fold CV for Classification (on X_temp=800 rows, Test set locked!)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf_cv_scores = cross_val_score(
    master_clf_pipe, X_temp, y_temp_clf, cv=skf, scoring="roc_auc", n_jobs=-1
)
print(
    f"Stratified 5-Fold Clf ROC-AUC : {clf_cv_scores.mean():.4f} +/- {clf_cv_scores.std():.4f}"
)

# 2. Standard 5-Fold CV for Regression (Ridge full-feature pipeline)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
reg_cv_scores = cross_val_score(
    master_reg_pipe, X_temp, y_temp_reg, cv=kf, scoring="r2", n_jobs=-1
)
print(
    f"5-Fold Reg R^2 (Ridge)        : {reg_cv_scores.mean():.4f} +/- {reg_cv_scores.std():.4f}"
)

# Note: TimeSeriesSplit aur GroupKFold is dataset me zaroori nahi hain kyunki
# StudentsPerformance.csv me koi Date/Time ya repeated Student_ID column nahi hai.

# 3. Hyperparameter Tuning via RandomizedSearchCV (inside Pipeline — Zero Leakage!)
xgb_search_pipe = Pipeline([
    ("prep", tree_preprocessor),
    ("xgb", XGBClassifier(
        scale_pos_weight=imbalance_ratio,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )),
])

param_dist = {
    "xgb__n_estimators": [50, 100, 150, 200],
    "xgb__learning_rate": [0.03, 0.05, 0.1],
    "xgb__max_depth": [2, 3, 4, 5],
    "xgb__subsample": [0.7, 0.8, 1.0],
    "xgb__colsample_bytree": [0.7, 0.8, 1.0],
}

random_search = RandomizedSearchCV(
    xgb_search_pipe,
    param_distributions=param_dist,
    n_iter=15,
    scoring="roc_auc",
    cv=skf,
    random_state=42,
    n_jobs=-1,
)
random_search.fit(X_temp, y_temp_clf)
print(f"RandomizedSearchCV Best XGB ROC-AUC: {random_search.best_score_:.4f}")
print("Best Params:", random_search.best_params_)

# 4. Optuna Bayesian Tuning (Optional — agar optuna installed ho to run hoga)
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        clf = Pipeline([
            ("prep", tree_preprocessor),
            ("xgb", XGBClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 200),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 5),
                subsample=trial.suggest_float("subsample", 0.7, 1.0),
                scale_pos_weight=imbalance_ratio,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )),
        ])
        return cross_val_score(clf, X_temp, y_temp_clf, cv=skf, scoring="roc_auc", n_jobs=-1).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10)
    print(f"Optuna Best ROC-AUC: {study.best_value:.4f} | Params: {study.best_params}")
except ImportError:
    print("Optuna not installed (optional): pip install optuna")

# ==============================================================================
# MODULE 15: Model Explainability (SHAP) & Final Test Evaluation + Export
# ==============================================================================
print("\n" + "=" * 70)
print("MODULE 15: SHAP Explainability, Locked Test Evaluation & Joblib Export")
print("=" * 70)

# 1. Final Tuned Models ko poore X_temp (800 rows = Train + Val) par fit karo
#    aur pehli baar LOCKED Test Set (200 rows) par evaluate karo!
best_clf_pipe = random_search.best_estimator_
best_clf_pipe.fit(X_temp, y_temp_clf)
test_clf_preds = best_clf_pipe.predict(X_test)
test_clf_probs = best_clf_pipe.predict_proba(X_test)[:, 1]

print(
    f"FINAL TEST Clf (Tuned XGB) -> Acc: {accuracy_score(y_test_clf, test_clf_preds):.4f} | "
    f"ROC-AUC: {roc_auc_score(y_test_clf, test_clf_probs):.4f} | "
    f"PR-AUC: {average_precision_score(y_test_clf, test_clf_probs):.4f}"
)

master_reg_pipe.fit(X_temp, y_temp_reg)
test_reg_preds = master_reg_pipe.predict(X_test)
print(
    f"FINAL TEST Reg (Ridge)     -> MAE: {mean_absolute_error(y_test_reg, test_reg_preds):.3f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, test_reg_preds)):.3f} | "
    f"R^2: {r2_score(y_test_reg, test_reg_preds):.4f}"
)

# 2. SHAP Global & Local Explainability (TreeExplainer on Tuned XGBoost)
try:
    import shap

    xgb_final_model = best_clf_pipe.named_steps["xgb"]
    prep_final = best_clf_pipe.named_steps["prep"]
    X_test_shap = prep_final.transform(X_test)
    feat_names_shap = list(prep_final.get_feature_names_out())

    explainer = shap.TreeExplainer(xgb_final_model)
    shap_values = explainer.shap_values(X_test_shap)

    global_imp = np.abs(shap_values).mean(axis=0)
    print("\nTop 7 Global SHAP Feature Drivers (Mean |SHAP| on Test Set):")
    for fname, val in sorted(zip(feat_names_shap, global_imp), key=lambda t: -t[1])[:7]:
        print(f"  {fname:38s}: {val:.4f}")

    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    row0_shap = shap_values[0]
    print(
        f"\nLocal Explanation (Test Student #0) -> Actual: {y_test_clf.iloc[0]} | "
        f"Pred Prob: {test_clf_probs[0]:.4f} | Base Value: {base_val:.4f} | "
        f"Sum of SHAP: {row0_shap.sum():.4f}"
    )
except ImportError:
    print("SHAP not installed: pip install shap")

# 3. Production Pipeline Export (joblib)
OUT_DIR = Path(__file__).resolve().parent
joblib.dump(best_clf_pipe, OUT_DIR / "student_high_scorer_v1.pkl")
joblib.dump(master_reg_pipe, OUT_DIR / "student_math_regressor_v1.pkl")
print(f"\nExported production pipelines to: {OUT_DIR}")

# ==============================================================================
# PHASE 1 (ADVANCED REGRESSION): Huber, RANSAC, Theil-Sen & Quantile Regression
# ==============================================================================
print("\n" + "=" * 70)
print("PHASE 1 (ADV REGRESSION): Robust Regression & Quantile Intervals")
print("=" * 70)

# 1. Robust Regression Comparison vs OLS (using full preprocessor on X_temp -> X_test)
robust_models = {
    "OLS (LinearRegression)": Pipeline([("prep", preprocessor), ("m", LinearRegression())]),
    "HuberRegressor        ": Pipeline([("prep", preprocessor), ("m", HuberRegressor(epsilon=1.35, max_iter=1000))]),
    # RANSAC & TheilSen 15-30% extreme contamination ke liye hote hain; yahan Huber kaafi hai:
    # "RANSACRegressor       ": Pipeline([
    #     ("prep", preprocessor),
    #     ("m", RANSACRegressor(estimator=LinearRegression(), residual_threshold=10.0, max_trials=500, random_state=42)),
    # ]),
    # "TheilSenRegressor     ": Pipeline([
    #     ("prep", preprocessor),
    #     ("m", TheilSenRegressor(max_subpopulation=500, random_state=42, n_jobs=-1)),
    # ]),
}

for name, pipe in robust_models.items():
    pipe.fit(X_temp, y_temp_reg)
    preds = pipe.predict(X_test)
    print(
        f"{name} -> Test MAE: {mean_absolute_error(y_test_reg, preds):.3f} | "
        f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, preds)):.3f} | "
        f"R^2: {r2_score(y_test_reg, preds):.4f}"
    )

# ransac_step = robust_models["RANSACRegressor       "].named_steps["m"]
# print(
#     f"RANSAC Consensus -> Inliers: {ransac_step.inlier_mask_.sum()} | "
#     f"Outliers ignored: {(~ransac_step.inlier_mask_).sum()}"
# )

# 2. Quantile Regression (Q10 / Q50 / Q90 prediction intervals for math score)
q_preds = {}
for q in [0.1, 0.5, 0.9]:
    q_pipe = Pipeline([
        ("prep", preprocessor),
        ("qreg", QuantileRegressor(quantile=q, alpha=0.001, solver="highs")),
    ])
    q_pipe.fit(X_temp, y_temp_reg)
    q_preds[q] = q_pipe.predict(X_test)
    p_loss = mean_pinball_loss(y_test_reg, q_preds[q], alpha=q)
    print(f"Quantile {q:.1f} -> Pinball Loss: {p_loss:.4f}")

q_coverage = np.mean((q_preds[0.1] <= y_test_reg) & (y_test_reg <= q_preds[0.9]))
print(f"Quantile Q10-Q90 Empirical Coverage (target ~0.80): {q_coverage:.3f}")

# Note (PoissonRegressor, NegativeBinomial, Count GLMs — SKIPPED):
# Exam scores (0-100) bounded continuous/integer marks hain, unbounded event counts nahi
# (e.g., hospital visits), isliye Poisson/NegativeBinomial is dataset par apply nahi hota.

# ==============================================================================
# PHASE 2 (ADVANCED CLASSIFICATION): LDA, QDA & Probability Calibration
# ==============================================================================
print("\n" + "=" * 70)
print("PHASE 2 (ADV CLASSIFICATION): LDA, QDA & Probability Calibration")
print("=" * 70)

# 1. LDA vs QDA (Generative Linear vs Quadratic Boundaries)
lda_pipe = Pipeline([("prep", preprocessor), ("lda", LinearDiscriminantAnalysis(solver="svd"))])
qda_pipe = Pipeline([("prep", preprocessor), ("qda", QuadraticDiscriminantAnalysis(reg_param=0.1))])

for name, pipe in [
    ("LDA (Shared Cov)       ", lda_pipe),
    ("QDA (reg_param=0.1)    ", qda_pipe),
]:
    pipe.fit(X_temp, y_temp_clf)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    print(
        f"{name} -> Test Acc: {accuracy_score(y_test_clf, preds):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_test_clf, probs):.4f} | "
        f"Log-Loss: {log_loss(y_test_clf, probs):.4f}"
    )

# 2. Probability Calibration (Platt Scaling vs Isotonic Regression on Random Forest)
raw_rf = Pipeline([
    ("prep", tree_preprocessor),
    ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1)),
])
platt_rf = CalibratedClassifierCV(estimator=raw_rf, method="sigmoid", cv=5)
isotonic_rf = CalibratedClassifierCV(estimator=raw_rf, method="isotonic", cv=5)

print("\nProbability Calibration Comparison (Random Forest on Test Set):")
for name, model in [
    ("Raw RF                 ", raw_rf),
    ("Platt Scaling (sigmoid)", platt_rf),
    ("Isotonic Regression    ", isotonic_rf),
]:
    model.fit(X_temp, y_temp_clf)
    c_probs = model.predict_proba(X_test)[:, 1]
    print(
        f"  {name} -> Brier: {brier_score_loss(y_test_clf, c_probs):.4f} | "
        f"Log-Loss: {log_loss(y_test_clf, c_probs):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_test_clf, c_probs):.4f}"
    )

# Note (Perceptron, OvR, OvO — SKIPPED):
# Binary target (math >= 80) par LogisticRegression/XGBoost Perceptron se far superior hain,
# aur OvR/OvO sirf >2 classes ke liye hota hai.

# ==============================================================================
# PHASE 3 (ENSEMBLE LEARNING): Voting, Stacking & Out-of-Fold (OOF) Predictions
# ==============================================================================
print("\n" + "=" * 70)
print("PHASE 3 (ENSEMBLES): Voting, Stacking & Out-of-Fold (OOF) Meta-Learning")
print("=" * 70)

# 1. Diverse Classification Base Models (Linear + Tree + Boosting)
ens_clf_base = [
    ("lr", Pipeline([("prep", preprocessor), ("m", LogisticRegression(max_iter=1000, random_state=42))])),
    ("rf", Pipeline([("prep", tree_preprocessor), ("m", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1))])),
    ("xgb", Pipeline([("prep", tree_preprocessor), ("m", XGBClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=-1))])),
]

# Soft Voting ko Stacking(cv=5) ne clearly beat kiya, isliye Voting commented hai:
# voting_clf = VotingClassifier(estimators=ens_clf_base, voting="soft")
stacking_clf = StackingClassifier(
    estimators=ens_clf_base,
    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    cv=5,
    stack_method="predict_proba",
    n_jobs=-1,
)

for name, model in [
    # ("Soft Voting Clf        ", voting_clf),
    ("Stacking Clf (cv=5)    ", stacking_clf),
]:
    model.fit(X_temp, y_temp_clf)
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)
    print(
        f"{name} -> Test Acc: {accuracy_score(y_test_clf, preds):.4f} | "
        f"ROC-AUC: {roc_auc_score(y_test_clf, probs):.4f} | "
        f"PR-AUC: {average_precision_score(y_test_clf, probs):.4f}"
    )

# 2. Diverse Regression Base Models (VotingRegressor & StackingRegressor)
ens_reg_base = [
    ("ridge", Pipeline([("prep", preprocessor), ("m", Ridge(alpha=1.0, random_state=42))])),
    ("rf", Pipeline([("prep", tree_preprocessor), ("m", RandomForestRegressor(n_estimators=150, max_depth=7, random_state=42, n_jobs=-1))])),
    ("xgb", Pipeline([("prep", tree_preprocessor), ("m", XGBRegressor(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42, n_jobs=-1))])),
]

# VotingRegressor (R^2 0.8469) weak models ki wajah se StackingRegressor (0.8514) se kam raha, isliye commented:
# voting_reg = VotingRegressor(estimators=ens_reg_base)
stacking_reg = StackingRegressor(
    estimators=ens_reg_base,
    final_estimator=Ridge(alpha=10.0),
    cv=5,
    n_jobs=-1,
)

for name, model in [
    # ("Voting Regressor       ", voting_reg),
    ("Stacking Regressor     ", stacking_reg),
]:
    model.fit(X_temp, y_temp_reg)
    preds = model.predict(X_test)
    print(
        f"{name} -> Test MAE: {mean_absolute_error(y_test_reg, preds):.3f} | "
        f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, preds)):.3f} | "
        f"R^2: {r2_score(y_test_reg, preds):.4f}"
    )

# 3. Out-of-Fold (OOF) Meta-Features from Scratch (Leakage-Free Meta-Learning)
oof_train_list, oof_test_list = [], []
for _, base_pipe in ens_clf_base:
    oof_p = cross_val_predict(base_pipe, X_temp, y_temp_clf, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    oof_train_list.append(oof_p.reshape(-1, 1))

    fitted = clone(base_pipe).fit(X_temp, y_temp_clf)
    oof_test_list.append(fitted.predict_proba(X_test)[:, 1].reshape(-1, 1))

X_meta_train = np.hstack(oof_train_list)
X_meta_test = np.hstack(oof_test_list)
meta_lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_meta_train, y_temp_clf)
oof_final_probs = meta_lr.predict_proba(X_meta_test)[:, 1]
print(
    f"OOF Scratch Meta-Model -> Test ROC-AUC: {roc_auc_score(y_test_clf, oof_final_probs):.4f} | "
    f"PR-AUC: {average_precision_score(y_test_clf, oof_final_probs):.4f}"
)

# Note (Holdout Blending — SKIPPED): 1000 rows ke chhote dataset par holdout blending
# training data kam kar deta hai; 5-fold OOF Stacking zyada accurate & data-efficient hai.

# ==============================================================================
# PHASE 4 (ADV UNSUPERVISED): GMM (EM) + AIC/BIC & DBI / CHI Cluster Evaluation
# ==============================================================================
print("\n" + "=" * 70)
print("PHASE 4 (ADV UNSUPERVISED): GMM + AIC/BIC & DBI/CHI Cluster Quality")
print("=" * 70)

# 1. GMM Component Selection via BIC (lower BIC = better balance of fit & complexity)
bic_results = []
for k in range(2, 7):
    gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=42)
    gmm.fit(X_scores_scaled)
    bic_results.append((k, gmm.aic(X_scores_scaled), gmm.bic(X_scores_scaled)))
    print(f"GMM K={k} -> AIC: {bic_results[-1][1]:8.1f} | BIC: {bic_results[-1][2]:8.1f}")

best_gmm_k = min(bic_results, key=lambda x: x[2])[0]
print(f"Best GMM Components by BIC: K={best_gmm_k}")

# 2. GMM (K=3) Soft Membership Probabilities + Internal Cluster Evaluation vs K-Means
gmm3 = GaussianMixture(n_components=3, covariance_type="full", n_init=5, random_state=42)
gmm3_labels = gmm3.fit_predict(X_scores_scaled)
gmm3_probs = gmm3.predict_proba(X_scores_scaled)
print("\nGMM (K=3) First 3 Students Soft Membership Probabilities:")
print(np.round(gmm3_probs[:3], 3))

km3_labels = km3.labels_
print("\nInternal Cluster Evaluation (Lower DBI = Better | Higher CHI = Better):")
for cname, clabels in [
    ("K-Means (K=3)", km3_labels),
    ("GMM (K=3)    ", gmm3_labels),
]:
    dbi = davies_bouldin_score(X_scores_scaled, clabels)
    chi = calinski_harabasz_score(X_scores_scaled, clabels)
    sil = silhouette_score(X_scores_scaled, clabels)
    print(f"  {cname} -> DBI: {dbi:.4f} | CHI: {chi:7.1f} | Silhouette: {sil:.4f}")

# Note (Spectral Clustering, BIRCH, Mean Shift, ARI/NMI — SKIPPED):
# - BIRCH sirf massive datasets (100k+ rows) ke liye hota hai (yahan 1000 rows hain).
# - Spectral/Mean Shift continuous Gaussian score cloud par K-Means/GMM se extra value nahi dete.
# - ARI/NMI external ground-truth cluster labels mangte hain jo real unsupervised data me nahi hote.

# ==============================================================================
# PRODUCTION CHECKS (Beyond PDF): Dummy Baseline, Error Audit & .pkl Reload Test
# ==============================================================================
print("\n" + "=" * 70)
print("PRODUCTION CHECKS: Dummy Baseline, Worst-Error Audit & .pkl Inference")
print("=" * 70)

# 1. Dummy Baseline (Zero-Skill Check — prove karta hai models sach me seekh rahe hain)
dummy_clf = DummyClassifier(strategy="most_frequent").fit(X_temp, y_temp_clf)
dummy_probs = dummy_clf.predict_proba(X_test)[:, 1]
dummy_reg = DummyRegressor(strategy="mean").fit(X_temp, y_temp_reg)
dummy_reg_preds = dummy_reg.predict(X_test)
print(
    f"Dummy Classifier (Majority) -> Acc: {dummy_clf.score(X_test, y_test_clf):.4f} | "
    f"ROC-AUC: {roc_auc_score(y_test_clf, dummy_probs):.4f} (vs Tuned XGB: 0.9650)"
)
print(
    f"Dummy Regressor (Mean)      -> MAE: {mean_absolute_error(y_test_reg, dummy_reg_preds):.3f} | "
    f"R^2: {r2_score(y_test_reg, dummy_reg_preds):.4f} (vs Ridge: 0.8513)"
)

# 2. Worst-Error Audit on Test Set (Top 5 largest residuals from final Ridge pipeline)
err_df = X_test.copy()
err_df["actual_math"] = y_test_reg
err_df["pred_math"] = np.round(test_reg_preds, 2)
err_df["abs_error"] = np.abs(err_df["actual_math"] - err_df["pred_math"]).round(2)
print("\nTop 5 Worst Regression Errors (Test Set):")
print(err_df.sort_values("abs_error", ascending=False)[["reading score", "writing score", "gender", "actual_math", "pred_math", "abs_error"]].head(5))

# 3. Reloaded .pkl Inference Sanity Test (Unseen single student input)
loaded_clf = joblib.load(OUT_DIR / "student_high_scorer_v1.pkl")
loaded_reg = joblib.load(OUT_DIR / "student_math_regressor_v1.pkl")

sample_student = pd.DataFrame([{
    "gender": "female",
    "race/ethnicity": "group C",
    "parental level of education": "bachelor's degree",
    "lunch": "standard",
    "test preparation course": "completed",
    "reading score": 88,
    "writing score": 90,
}])
print(
    f"\nReloaded .pkl Inference (Sample Student) -> "
    f"Predicted Math: {loaded_reg.predict(sample_student)[0]:.2f} | "
    f"High_Scorer (>=80) Prob: {loaded_clf.predict_proba(sample_student)[0, 1]:.4f}"
)

# ==============================================================================
# ADVANCED CLASSICAL ML: Anomaly Detection, Nested CV, Stability & Diagnostics
# ==============================================================================
print("\n" + "=" * 70)
print("ADVANCED CLASSICAL ML: Anomaly, Nested CV, MCC, Curves & Intervals")
print("=" * 70)

from scipy import stats as sp_stats
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    learning_curve,
    validation_curve,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# 1-3. Anomaly Detection: LOF, One-Class SVM & Elliptic Envelope (on numeric scores)
anom_X = StandardScaler().fit_transform(X_train[["reading score", "writing score"]])
lof_preds = LocalOutlierFactor(n_neighbors=20, contamination=0.03).fit_predict(anom_X)
ocsvm_preds = OneClassSVM(nu=0.03, kernel="rbf", gamma="scale").fit_predict(anom_X)
ee_preds = EllipticEnvelope(contamination=0.03, random_state=42).fit_predict(anom_X)
print(
    f"1-3. Anomaly Counts (Train) -> LOF: {(lof_preds == -1).sum()} | "
    f"OneClassSVM: {(ocsvm_preds == -1).sum()} | EllipticEnvelope: {(ee_preds == -1).sum()}"
)

# 4. Nested Cross-Validation (Fold-wise preprocessing inside Pipeline)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

nested_prep = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ["reading score", "writing score"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"]),
    ]
)
nested_pipe = Pipeline([("prep", nested_prep), ("clf", RandomForestClassifier(random_state=42))])
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
outer_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
nested_gs = GridSearchCV(
    nested_pipe,
    param_grid={"clf__max_depth": [3, 5, 8]},
    cv=inner_cv,
    scoring="roc_auc",
)
nested_scores = cross_val_score(nested_gs, X_train, y_train_clf, cv=outer_cv, scoring="roc_auc")
print(f"4. Nested CV ROC-AUC (fold-wise preprocessing): {nested_scores.mean():.4f} +/- {nested_scores.std():.4f}")

X_train_num = pd.get_dummies(X_train, drop_first=True, dtype=float)

# 5. Bootstrap Confidence Intervals (95% CI for Test ROC-AUC)
test_probs_clf = loaded_clf.predict_proba(X_test)[:, 1]
rng_bs = np.random.default_rng(42)
bs_aucs = []
y_te_arr = np.asarray(y_test_clf)
for _ in range(500):
    idx = rng_bs.integers(0, len(y_te_arr), len(y_te_arr))
    if len(np.unique(y_te_arr[idx])) < 2:
        continue
    bs_aucs.append(roc_auc_score(y_te_arr[idx], test_probs_clf[idx]))
ci_lo, ci_hi = np.percentile(bs_aucs, [2.5, 97.5])
print(f"5. Bootstrap 95% CI (Test ROC-AUC): ({ci_lo:.4f}, {ci_hi:.4f})")

# 6-7. Matthews Correlation Coefficient (MCC) & Balanced Accuracy
test_preds_05 = (test_probs_clf >= 0.5).astype(int)
mcc_val = matthews_corrcoef(y_test_clf, test_preds_05)
bal_acc = balanced_accuracy_score(y_test_clf, test_preds_05)
print(f"6-7. Test MCC: {mcc_val:.4f} | Balanced Accuracy: {bal_acc:.4f}")

# 8-9. Learning Curves & Validation Curves
lc_res = learning_curve(
    RandomForestClassifier(max_depth=5, random_state=42),
    X_train_num,
    y_train_clf,
    cv=3,
    scoring="roc_auc",
    train_sizes=np.linspace(0.25, 1.0, 4),
    random_state=42,
)
vc_train, vc_val = validation_curve(
    RandomForestClassifier(random_state=42),
    X_train_num,
    y_train_clf,
    param_name="max_depth",
    param_range=[2, 4, 6, 8],
    cv=3,
    scoring="roc_auc",
)
print(
    f"8-9. Learning Curve Val AUC (final): {lc_res[2][-1].mean():.4f} | "
    f"Validation Curve Best max_depth Val AUC: {vc_val.mean(axis=1).max():.4f}"
)

# 10. Feature-Selection Stability (Jaccard Similarity of Top-5 Features across 5 folds)
skf_stab = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
top5_sets = []
for tr_i, _ in skf_stab.split(X_train_num, y_train_clf):
    rf_f = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    rf_f.fit(X_train_num.iloc[tr_i], y_train_clf.iloc[tr_i])
    top5 = set(pd.Series(rf_f.feature_importances_, index=X_train_num.columns).nlargest(5).index)
    top5_sets.append(top5)
jaccards = [
    len(top5_sets[i] & top5_sets[j]) / len(top5_sets[i] | top5_sets[j])
    for i in range(len(top5_sets))
    for j in range(i + 1, len(top5_sets))
]
print(f"10. Feature-Selection Stability (Mean Top-5 Jaccard): {np.mean(jaccards):.4f}")

# 11. Validation-Based Threshold Optimization (CV OOF probs -> Best F1 threshold -> Test)
oof_probs = cross_val_predict(loaded_clf, X_train, y_train_clf, cv=3, method="predict_proba")[:, 1]
thresholds = np.linspace(0.2, 0.8, 61)
best_thr = thresholds[np.argmax([f1_score(y_train_clf, oof_probs >= t) for t in thresholds])]
opt_test_preds = (test_probs_clf >= best_thr).astype(int)
print(
    f"11. Validation-Optimized Threshold: {best_thr:.2f} | "
    f"Test F1: {f1_score(y_test_clf, opt_test_preds):.4f} | Test MCC: {matthews_corrcoef(y_test_clf, opt_test_preds):.4f}"
)

# 12. Regression Prediction Intervals (OOF/CV Uncertainty) + Conformal Prediction
oof_reg_preds = cross_val_predict(loaded_reg, X_train, y_train_reg, cv=5)
oof_resids = np.asarray(y_train_reg) - np.asarray(oof_reg_preds)
oof_resid_sd = np.std(oof_resids, ddof=1)
pi_low = np.asarray(test_reg_preds) - 1.96 * oof_resid_sd
pi_high = np.asarray(test_reg_preds) + 1.96 * oof_resid_sd
coverage = np.mean((np.asarray(y_test_reg) >= pi_low) & (np.asarray(y_test_reg) <= pi_high))

# Split/OOF Conformal Prediction (95% quantile of |OOF residuals|)
q_conf_95 = np.quantile(np.abs(oof_resids), 0.95)
conf_cov = np.mean(
    (np.asarray(y_test_reg) >= np.asarray(test_reg_preds) - q_conf_95)
    & (np.asarray(y_test_reg) <= np.asarray(test_reg_preds) + q_conf_95)
)
test_resids = np.asarray(y_test_reg) - np.asarray(test_reg_preds)
_, shapiro_p = sp_stats.shapiro(test_resids)
print(
    f"12. Regression 95% PI (OOF-based) Coverage: {coverage:.2%} | "
    f"Conformal 95% Coverage: {conf_cov:.2%} (+/-{q_conf_95:.2f}) | "
    f"Test Residual Mean: {np.mean(test_resids):.3f}, Shapiro-Wilk p: {shapiro_p:.4f}"
)
