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
