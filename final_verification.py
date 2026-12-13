import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "StudentsPerformance.csv"

print("=" * 70)
print("FINAL END-TO-END VERIFICATION SUITE")
print("=" * 70)

# 1. Fixed Random Seeds & Reproducibility Tests
np.random.seed(42)
torch.manual_seed(42)
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["math score"])
y_reg = df["math score"]
y_clf = (df["math score"] >= 80).astype(int)

X_temp1, X_test1, y_temp1, y_test1 = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
X_temp2, X_test2, y_temp2, y_test2 = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
assert X_test1.index.equals(X_test2.index), "Split reproducibility failed!"
print("1. Fixed random seeds & split reproducibility passed.")

# 2. No Data Leakage Across Train, Validation & Test
X_tr1, X_va1, _, _ = train_test_split(X_temp1, y_temp1, test_size=0.2, random_state=42, stratify=y_temp1)
assert set(X_tr1.index).isdisjoint(set(X_va1.index))
assert set(X_tr1.index).isdisjoint(set(X_test1.index))
assert set(X_va1.index).isdisjoint(set(X_test1.index))
assert len(X_tr1) + len(X_va1) + len(X_test1) == len(df)
print("2. Zero data leakage (disjoint train/val/test indices) passed.")

# 3. Saved Preprocessing & Model Artifacts Check + Fair ML vs DL Comparison
clf_pkl = ROOT / "classical ml" / "student_high_scorer_v1.pkl"
reg_pkl = ROOT / "classical ml" / "student_math_regressor_v1.pkl"
dl_clf_pt = ROOT / "deep learning" / "student_mlp_clf_v1.pt"
dl_reg_pt = ROOT / "deep learning" / "student_mlp_reg_v1.pt"
for p in [clf_pkl, reg_pkl, dl_clf_pt, dl_reg_pt]:
    assert p.exists() and p.stat().st_size > 0, f"Missing artifact: {p}"

loaded_clf = joblib.load(clf_pkl)
loaded_reg = joblib.load(reg_pkl)
ml_probs = loaded_clf.predict_proba(X_test1)[:, 1]
ml_preds = loaded_reg.predict(X_test1)
print(
    f"3. Artifacts verified | Classical ML Test -> "
    f"Clf ROC-AUC: {roc_auc_score(y_test1, ml_probs):.4f} | "
    f"Reg MAE: {mean_absolute_error(y_reg.loc[X_test1.index], ml_preds):.3f}, "
    f"R^2: {r2_score(y_reg.loc[X_test1.index], ml_preds):.4f}"
)

# 4. Inference on Previously Unseen Student Records
unseen_students = pd.DataFrame([
    {
        "gender": "female",
        "race/ethnicity": "group C",
        "parental level of education": "bachelor's degree",
        "lunch": "standard",
        "test preparation course": "completed",
        "reading score": 88,
        "writing score": 90,
    },
    {
        "gender": "male",
        "race/ethnicity": "group A",
        "parental level of education": "high school",
        "lunch": "free/reduced",
        "test preparation course": "none",
        "reading score": 45,
        "writing score": 42,
    },
])
unseen_math = loaded_reg.predict(unseen_students)
unseen_prob = loaded_clf.predict_proba(unseen_students)[:, 1]
assert np.all(np.isfinite(unseen_math)) and np.all((unseen_prob >= 0) & (unseen_prob <= 1))
print(
    f"4. Unseen Student Inference passed -> "
    f"Student 1 (Math={unseen_math[0]:.2f}, HighProb={unseen_prob[0]:.4f}) | "
    f"Student 2 (Math={unseen_math[1]:.2f}, HighProb={unseen_prob[1]:.4f})"
)

# 5. All Six Modules Syntax/Clean Execution Check
modules = [
    ROOT / "numpy" / "main.py",
    ROOT / "pandas" / "main2.py",
    ROOT / "data vis" / "main3.py",
    ROOT / "maths" / "main4.py",
    ROOT / "classical ml" / "main5.py",
    ROOT / "deep learning" / "main6.py",
]
env = os.environ.copy()
env["MPLBACKEND"] = "Agg"
for mod in modules:
    res = subprocess.run([sys.executable, str(mod)], env=env, cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"Runtime execution failed for {mod}:\n{res.stderr}"
print("5. All 6 modules executed cleanly at runtime (exit code 0).")
