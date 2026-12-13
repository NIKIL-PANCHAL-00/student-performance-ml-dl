import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ============================================================
# Data Visualization Module 1: Matplotlib & Seaborn (Core ML EDA Charts)
# Dataset: StudentsPerformance.csv
# ============================================================

df = pd.read_csv("StudentsPerformance.csv")
sns.set_theme(style="whitegrid")


# ------------------------------------------------------------
# A. Line Plot (Time-Series ya Deep Learning Loss Curve ke liye)
# ------------------------------------------------------------
# StudentsPerformance.csv mein Date/Time ya ML epochs nahi hain, isliye real project mein
# is dataset par Line Plot use nahi hota (reference ke liye commented):
# epochs = [1, 2, 3, 4, 5]
# train_loss = [0.9, 0.6, 0.4, 0.25, 0.15]
# val_loss = [0.95, 0.65, 0.45, 0.50, 0.65]
# plt.figure(figsize=(7, 4))
# plt.plot(epochs, train_loss, label="Train Loss", marker="o")
# plt.plot(epochs, val_loss, label="Val Loss", marker="s", linestyle="--")
# plt.title("Training vs Validation Loss")
# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.legend()
# plt.show()


# ------------------------------------------------------------
# B. Scatter Plot (Relationship + Hue se 3rd Dimension)
# ------------------------------------------------------------
plt.figure(figsize=(7, 4))
# hue='test preparation course' se har group ko alag color mil jayega!
sns.scatterplot(
    data=df,
    x="reading score",
    y="writing score",
    hue="test preparation course",
    s=60,
    alpha=0.8,
)
plt.title("Reading vs Writing Score by Test Prep")
plt.show()


# ------------------------------------------------------------
# C. Histogram + KDE (Distribution & Skewness Check)
# ------------------------------------------------------------
plt.figure(figsize=(7, 4))
# kde=True se smooth distribution curve ban jata hai
sns.histplot(data=df, x="math score", bins=20, kde=True)
plt.title("Math Score Distribution")
plt.show()


# ------------------------------------------------------------
# D. Boxplot (Outliers Pakadne ka #1 Tool)
# ------------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="math score")
plt.title("Math Score Outliers Check")
plt.show()
# Left side mein 27 se kam wale 8 scores alag dots ki tarah dikhenge!


# ------------------------------------------------------------
# E. Count Plot (Categorical Frequency / Class Imbalance)
# ------------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="race/ethnicity")
plt.title("Count of Each Race/Ethnicity Group")
plt.show()







import numpy as np

# ============================================================
# Data Visualization Module 2: Heatmaps, Pairplots, Subplots & Confusion Matrix
# Dataset: StudentsPerformance.csv
# ============================================================


# ------------------------------------------------------------
# A. Correlation Heatmap (Feature Selection & Multicollinearity Check)
# ------------------------------------------------------------
corr_matrix = df.corr(numeric_only=True)

plt.figure(figsize=(6, 5))
# annot=True -> numbers cells ke andar dikhenge; cmap='coolwarm' -> Red (+1), Blue (-1)
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Scores Correlation Heatmap")
plt.show()


# ------------------------------------------------------------
# B. Pairplot (Poora Dataset 1 Line Mein Scan Karo)
# ------------------------------------------------------------
sns.pairplot(
    df,
    vars=["math score", "reading score", "writing score"],
    hue="test preparation course",
    diag_kind="kde",
)
plt.show()


# ------------------------------------------------------------
# C. Subplots (Side-by-Side Dashboard)
# ------------------------------------------------------------
# 1 row, 3 columns ka grid -> Teeno subjects ke outliers ek hi screen par!
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.boxplot(data=df, y="math score", ax=axes[0])
axes[0].set_title("Math Score Outliers")

sns.boxplot(data=df, y="reading score", ax=axes[1])
axes[1].set_title("Reading Score Outliers")

sns.boxplot(data=df, y="writing score", ax=axes[2])
axes[2].set_title("Writing Score Outliers")

plt.tight_layout()   # Charts aapas mein overlap na hon isliye zaroori hai
plt.show()


# ------------------------------------------------------------
# D. Confusion Matrix Plotting (Model Evaluation ke baad use hota hai)
# ------------------------------------------------------------
# Jab Scikit-Learn classification model train kar lo (e.g. Pass/Fail predict), tab use karte hain:
# cm = np.array([[45, 5],
#                [3, 47]])
# plt.figure(figsize=(5, 4))
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# plt.title("Confusion Matrix")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.show()


# ============================================================
# Bonus Real-World EDA: Categorical vs Score Impact (PDF ke alawa)
# ============================================================

# 1. Grouped Boxplot: Lunch & Gender ka Math Score par impact
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="lunch", y="math score", hue="gender")
plt.title("Math Score by Lunch Type & Gender")
plt.show()

# 2. Barplot: Parental Education vs Average Math Score (Ordered)
edu_order = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]
plt.figure(figsize=(9, 4))
sns.barplot(
    data=df,
    x="parental level of education",
    y="math score",
    order=edu_order,
)
plt.title("Average Math Score by Parental Education")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()


# ============================================================
# Advanced EDA, Model Diagnostics, SHAP & Evaluation Curves
# ============================================================
import numpy as np
from scipy import stats
import shap
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import learning_curve, train_test_split, validation_curve

# 1. Violin Plot (Math Score by Test Prep & Gender)
plt.figure(figsize=(7, 4))
sns.violinplot(data=df, x="test preparation course", y="math score", hue="gender", split=True)
plt.title("Violin Plot: Math Score by Test Prep & Gender")
plt.tight_layout()
plt.show()

# 2. ECDF Plot (Cumulative Distribution of Scores)
plt.figure(figsize=(7, 4))
sns.ecdfplot(data=df[["math score", "reading score", "writing score"]])
plt.title("ECDF Plot: Math, Reading & Writing Scores")
plt.xlabel("Score")
plt.tight_layout()
plt.show()

# 3. Joint Plot (Reading vs Math Score)
g = sns.jointplot(data=df, x="reading score", y="math score", kind="reg", height=6)
g.fig.suptitle("Joint Plot: Reading vs Math Score", y=1.02)
plt.show()

# 4. Regression Plot (Writing vs Math Score)
plt.figure(figsize=(7, 4))
sns.regplot(data=df, x="writing score", y="math score", scatter_kws={"alpha": 0.4}, line_kws={"color": "red"})
plt.title("Regression Plot: Writing Score vs Math Score")
plt.tight_layout()
plt.show()

# Prepare leak-free train/test split for Diagnostics, SHAP & Curves
X_vis = pd.get_dummies(
    df.drop(columns=["math score"]),
    columns=["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"],
    drop_first=True,
    dtype=float,
)
y_vis_reg = df["math score"]
y_vis_clf = (df["math score"] >= 80).astype(int)

X_tr, X_te, y_tr_reg, y_te_reg, y_tr_clf, y_te_clf = train_test_split(
    X_vis, y_vis_reg, y_vis_clf, test_size=0.2, random_state=42, stratify=y_vis_clf
)

lin_reg = LinearRegression().fit(X_tr, y_tr_reg)
y_pred_reg = lin_reg.predict(X_te)
residuals = y_te_reg - y_pred_reg

# 5. Residual Diagnostic Plot
plt.figure(figsize=(7, 4))
sns.residplot(x=y_pred_reg, y=residuals, lowess=True, line_kws={"color": "red"})
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Residual Diagnostic Plot (Predicted vs Residuals)")
plt.xlabel("Predicted Math Score")
plt.ylabel("Residuals")
plt.tight_layout()
plt.show()

# 6. Q-Q Plot (Normality of Residuals)
plt.figure(figsize=(6, 4))
stats.probplot(residuals, dist="norm", plot=plt)
plt.title("Q-Q Plot of Regression Residuals")
plt.tight_layout()
plt.show()

# 7. Feature Importance Visualization (RandomForestRegressor)
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr, y_tr_reg)
importances = pd.Series(rf_reg.feature_importances_, index=X_tr.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 4))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Top 10 Feature Importances (RandomForestRegressor)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# 8. SHAP Summary Plot & 9. SHAP Dependence Plot
explainer = shap.TreeExplainer(rf_reg)
shap_values = explainer.shap_values(X_te)

plt.figure()
shap.summary_plot(shap_values, X_te, show=False)
plt.title("SHAP Summary Plot (Math Score)")
plt.tight_layout()
plt.show()

shap.dependence_plot("reading score", shap_values, X_te, show=False)
plt.title("SHAP Dependence Plot: reading score")
plt.tight_layout()
plt.show()

# 10. ROC Curve & 11. Precision-Recall Curve (Classification: math >= 80)
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr_clf)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
RocCurveDisplay.from_estimator(rf_clf, X_te, y_te_clf, ax=axes[0])
axes[0].set_title("ROC Curve (High Scorer >= 80)")
PrecisionRecallDisplay.from_estimator(rf_clf, X_te, y_te_clf, ax=axes[1])
axes[1].set_title("Precision-Recall Curve (High Scorer >= 80)")
plt.tight_layout()
plt.show()

# 12. Learning Curve & Validation Curve
lc_res = learning_curve(
    rf_clf, X_tr, y_tr_clf, cv=3, scoring="roc_auc", train_sizes=np.linspace(0.2, 1.0, 5), random_state=42
)
train_sizes, train_scores, val_scores = lc_res[0], lc_res[1], lc_res[2]
param_range = [2, 4, 6, 8, 12]
val_train, val_test = validation_curve(
    rf_clf, X_tr, y_tr_clf, param_name="max_depth", param_range=param_range, cv=3, scoring="roc_auc"
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train ROC-AUC")
axes[0].plot(train_sizes, val_scores.mean(axis=1), "o-", label="CV Val ROC-AUC")
axes[0].set_title("Learning Curve (RandomForestClassifier)")
axes[0].set_xlabel("Training Size")
axes[0].set_ylabel("ROC-AUC")
axes[0].legend()

axes[1].plot(param_range, val_train.mean(axis=1), "o-", label="Train ROC-AUC")
axes[1].plot(param_range, val_test.mean(axis=1), "o-", label="CV Val ROC-AUC")
axes[1].set_title("Validation Curve (max_depth)")
axes[1].set_xlabel("max_depth")
axes[1].set_ylabel("ROC-AUC")
axes[1].legend()

plt.tight_layout()
plt.show()
