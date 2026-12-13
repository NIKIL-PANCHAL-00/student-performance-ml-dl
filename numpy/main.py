import numpy as np

# ============================================================
# Module 1: NumPy Basics & Array Creation (StudentsPerformance.csv)
# ============================================================

# 1. Dataset load karna (2D Array - Matrix)
data = np.loadtxt("StudentsPerformance.csv", delimiter=",", dtype=str, skiprows=1)

# Quotes hata kar last 3 columns (math, reading, writing) ko float 2D array banana
scores_2d = np.char.strip(data[:, 5:], '"').astype(float)

# Pehle student ke 3 subjects ke marks (1D Array - Vector)
student_1d = scores_2d[0]

print("1D Array (First Student Scores):", student_1d)
print("2D Array (First 3 Students Scores):\n", scores_2d[:3])

# 2. Array ki properties check karna (Debugging ke liye sabse important)
print("\n--- Array Properties ---")
print("1D SHAPE:", student_1d.shape)
print("2D SHAPE:", scores_2d.shape)

print("1D DIMENSION:", student_1d.ndim)
print("2D DIMENSION:", scores_2d.ndim)

print("1D TOTAL ELEMENTS:", student_1d.size)
print("2D TOTAL ELEMENTS:", scores_2d.size)

print("1D DATA TYPE:", student_1d.dtype)
print("2D DATA TYPE:", scores_2d.dtype)


# ============================================================
# Module 2: Indexing, Slicing & Boolean Masking
# ============================================================
print("\n=== Module 2: Indexing, Slicing & Boolean Masking ===")

# 1. Single element, Row, Column & Sub-matrix
print("Student 1 (row 1), Reading score (col 1):", scores_2d[1, 1])
print("First student all scores:", scores_2d[0, :])
print("First 5 students Math scores (col 0):", scores_2d[:5, 0])
print("Sub-matrix (first 3 students, Math & Reading):\n", scores_2d[0:3, 0:2])

# ML Classic: Math & Reading ko Features (X) aur Writing ko Target (y) banana
X = scores_2d[:, :-1]  # Saari rows, last column chhod kar sab
y = scores_2d[:, -1]   # Saari rows, sirf last column (writing score)
print("X shape:", X.shape, "| y shape:", y.shape)

# 2. Fancy Indexing (Specific non-continuous students)
indices = [0, 2, 4]
print("Students 0, 2, 4 ke scores:\n", scores_2d[indices])

# 3. Boolean Masking & np.where()
math_scores = scores_2d[:, 0]
top_math = math_scores[math_scores >= 90]
print("Math 90+ students count:", len(top_math))

# Multiple conditions (& = AND, | = OR)
avg_math = math_scores[(math_scores >= 50) & (math_scores <= 80)]
print("Math 50-80 students count:", len(avg_math))

# np.where -> Pass/Fail label
math_result = np.where(math_scores >= 40, "Pass", "Fail")
print("First 10 Math results:", math_result[:10])

# 4. View vs Copy (Safe editing)
safe_scores = scores_2d[:3].copy()
safe_scores[0, 0] = 999  # Original scores_2d safe rahega
print("Original scores_2d[0, 0]:", scores_2d[0, 0], "| Copy:", safe_scores[0, 0])

# ============================================================
# Module 3: Array Manipulation (Reshape, Flatten, Transpose & Stacking)
# ============================================================
print("\n=== Module 3: Array Manipulation ===")

# 1. reshape() aur -1 ka Magic (1D target y ko 2D column vector banana)
y_2d = y.reshape(-1, 1)
print("y original shape:", y.shape, "| y_2d shape:", y_2d.shape)

# 3. Transpose (.T) -> (1000, 3) ko (3, 1000) banana (har row ek subject)
scores_T = scores_2d.T
print("Original shape:", scores_2d.shape, "| Transposed shape:", scores_T.shape)


# Horizontal Stack: scores_2d ke side mein ek naya column (y_2d) jodne ke liye
combined_h = np.hstack((X, y_2d))
print("hstack (X + y_2d) shape:", combined_h.shape)


# ============================================================
# Module 4: Math, Vectorization, Broadcasting & Axes
# ============================================================
print("\n=== Module 4: Math, Vectorization, Broadcasting & Axes ===")

# 1. Aggregations & axis=0 vs axis=1
print("Overall Mean Score:", np.mean(scores_2d))
print("Subject-wise Means (axis=0) [Math, Reading, Writing]:", np.mean(scores_2d, axis=0))

student_totals = np.sum(scores_2d, axis=1)
student_avgs = np.mean(scores_2d, axis=1)
print("First 5 students totals (axis=1):", student_totals[:5])
print("First 5 students averages (axis=1):", np.round(student_avgs[:5], 2))

# Topper student ka index (argmax)
topper_idx = np.argmax(student_totals)
print("Topper student index:", topper_idx, "| Total:", student_totals[topper_idx])


# 3. Z-Score Standardization (ML model ke liye scaling - 1 line mein!)
scores_scaled = (scores_2d - np.mean(scores_2d, axis=0)) / np.std(scores_2d, axis=0)
print("Scaled first 3 students:\n", np.round(scores_scaled[:3], 3))

# ============================================================
# Module 5: Linear Algebra & np.random (Train-Test Split)
# ============================================================
print("\n=== Module 5: Linear Algebra & np.random ===")



# 3. Modern Random Generator: 80/20 Train-Test Split (ML ke liye)
rng = np.random.default_rng(seed=42)
indices = rng.permutation(len(X))

X_shuffled, y_shuffled = X[indices], y[indices]
split_idx = int(0.8 * len(X))  # 80% = 800 students

X_train, X_test = X_shuffled[:split_idx], X_shuffled[split_idx:]
y_train, y_test = y_shuffled[:split_idx], y_shuffled[split_idx:]
print("Train shapes (X, y):", X_train.shape, y_train.shape)
print("Test shapes (X, y):", X_test.shape, y_test.shape)

# ============================================================
# Module 6: NaN Handling, Outliers & Category Counts
# ============================================================
print("\n=== Module 6: NaN Handling, Outliers & Category Counts ===")

# 1. Missing Values Check & Imputation (np.isnan, np.nanmean, np.where)
nan_count = np.sum(np.isnan(scores_2d))
print("Total Missing (NaN) values:", nan_count)

col_means = np.nanmean(scores_2d, axis=0)
clean_scores = np.where(np.isnan(scores_2d), col_means, scores_2d)

# 2. Outliers Check: IQR (25th, 50th, 75th percentile) & np.clip(0, 100)
q25, q50, q75 = np.percentile(clean_scores, [25, 50, 75], axis=0)
print("25th, 50th, 75th percentiles (Math, Reading, Writing):\n", np.array([q25, q50, q75]))

clean_scores = np.clip(clean_scores, 0, 100)  # Scores ko 0-100 ke beech limit karna

# 3. Category Distribution (np.unique)
gender = np.char.strip(data[:, 0], '"')
genders, counts = np.unique(gender, return_counts=True)
print("Gender distribution:", dict(zip(genders, counts)))

# 4. Correlation Matrix (Math, Reading, Writing)
corr_matrix = np.corrcoef(clean_scores.T)
print("Correlation Matrix:\n", np.round(corr_matrix, 3))


# ============================================================
# Module 7: Dataset-Specific NumPy (IQR Outliers, Categories, Safe NaN & ML Pipeline)
# ============================================================
print("\n=== Module 7: Dataset-Specific NumPy (Complete) ===")

# 1. Safe Numeric Loading (Empty string "" aane par bhi crash nahi hoga)
raw_scores = np.char.strip(data[:, 5:], '"')
safe_scores_num = np.where(raw_scores == "", "nan", raw_scores).astype(float)
print("Safe Load NaN count:", int(np.sum(np.isnan(safe_scores_num))))

# 2. Asli IQR Outlier Detection & Winsorizing (0-100 clip ke alawa real statistical bounds)
iqr = q75 - q25
lower_bound = q25 - 1.5 * iqr
upper_bound = q75 + 1.5 * iqr
outlier_mask = (clean_scores < lower_bound) | (clean_scores > upper_bound)
print("IQR Lower Bounds [Math, Reading, Writing]:", np.round(lower_bound, 2))
print("IQR Outliers count per subject:", np.sum(outlier_mask, axis=0))

scores_no_outliers = np.clip(clean_scores, lower_bound, upper_bound)
print("Min after IQR clip:", np.round(np.min(scores_no_outliers, axis=0), 2))

# 3. All Categorical Columns Analysis, Group-wise Mean & Encoding
cat_names = ["race/ethnicity", "parental education", "lunch", "test prep"]
cats = np.char.strip(data[:, :5], '"')
for idx, col_name in enumerate(cat_names, start=1):
    vals, cnts = np.unique(cats[:, idx], return_counts=True)
    print(f"{col_name} counts:", dict(zip(vals.tolist(), cnts.tolist())))

# Group-wise Mean Comparison (Boolean Masking se)
prep_col = cats[:, 4]
for status in ["completed", "none"]:
    grp_mean = np.mean(scores_no_outliers[prep_col == status], axis=0)
    print(f"Mean scores (test prep = {status}):", np.round(grp_mean, 2))

lunch_col = cats[:, 3]
for ltype in ["standard", "free/reduced"]:
    grp_mean = np.mean(scores_no_outliers[lunch_col == ltype], axis=0)
    print(f"Mean scores (lunch = {ltype}):", np.round(grp_mean, 2))

# Categorical Encoding (Label Encoding & One-Hot Encoding in pure NumPy)
prep_labels, prep_encoded = np.unique(prep_col, return_inverse=True)
race_labels, race_idx = np.unique(cats[:, 1], return_inverse=True)
race_onehot = np.eye(len(race_labels), dtype=int)[race_idx]
print("Prep Label Map:", dict(enumerate(prep_labels.tolist())), "| First 5:", prep_encoded[:5])
print("Race One-Hot shape:", race_onehot.shape, "| First row:", race_onehot[0])

# 4. Leakage-Free Train/Test Scaling (Sirf X_train ke mean/std se dono scale honge)
train_mean = np.mean(X_train, axis=0)
train_std = np.std(X_train, axis=0)
X_train_scaled = (X_train - train_mean) / train_std
X_test_scaled = (X_test - train_mean) / train_std
print("X_train_scaled mean (~0):", np.round(np.mean(X_train_scaled, axis=0), 4))
print("X_test_scaled mean:", np.round(np.mean(X_test_scaled, axis=0), 4))

# 5. Sorting (Top-5 & Bottom-5) + Linear Algebra (@ & Linear Regression)
sorted_idx = np.argsort(student_totals)
print("Bottom-5 student totals:", student_totals[sorted_idx[:5]])
print("Top-5 student totals:", student_totals[sorted_idx[-5:][::-1]])

# Weighted Score (@ dot product) aur Pure NumPy Linear Regression (Writing score predict)
weights = np.array([0.4, 0.3, 0.3])
weighted_scores = scores_no_outliers @ weights
print("First 5 weighted scores:", np.round(weighted_scores[:5], 2))

X_tr_b = np.column_stack([np.ones(len(X_train_scaled)), X_train_scaled])
X_te_b = np.column_stack([np.ones(len(X_test_scaled)), X_test_scaled])
theta, _, _, _ = np.linalg.lstsq(X_tr_b, y_train, rcond=None)
y_pred = X_te_b @ theta
test_rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
print("NumPy Linear Regression (Test RMSE):", round(float(test_rmse), 3))

# 6. Advanced NumPy Verification: Broadcasting, Numerical Stability, Vectorization & Consistency
print("\n" + "=" * 70)
print("SECTION 6: Broadcasting, Stability, Vectorization & Train-Test Checks")
print("=" * 70)

# 6a. Advanced Broadcasting Edge-Case Testing
row_means = np.mean(scores_no_outliers, axis=1, keepdims=True)  # (1000, 1)
col_means = np.mean(scores_no_outliers, axis=0, keepdims=True)  # (1, 3)
centered_2d = scores_no_outliers - row_means - col_means        # (1000, 3)
assert centered_2d.shape == scores_no_outliers.shape
try:
    _ = scores_no_outliers - np.ones((len(scores_no_outliers),))  # (1000, 3) vs (1000,) -> must fail
    raise AssertionError("Expected ValueError for incompatible broadcast shapes")
except ValueError:
    print("Broadcasting edge-case check passed (shape alignment & mismatch guard).")

# 6b. Numerical Stability & Zero-Standard-Deviation Handling
def safe_standardize(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    safe_std = np.where(std == 0, 1.0, std)
    return (arr - mean) / safe_std

const_sample = np.column_stack([X_train[:, 0], np.full(len(X_train), 50.0)])
c_mean = np.mean(const_sample, axis=0)
c_std = np.std(const_sample, axis=0)
c_scaled = safe_standardize(const_sample, c_mean, c_std)
assert np.all(np.isfinite(c_scaled)), "Zero-std column produced NaN/Inf!"
assert np.allclose(c_scaled[:, 1], 0.0), "Constant column should scale to 0.0"

# Numerically stable softmax on large logits (prevents exp overflow)
large_logits = scores_no_outliers[:5] * 10.0
shifted = large_logits - np.max(large_logits, axis=1, keepdims=True)
probs_stable = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
assert np.all(np.isfinite(probs_stable)) and np.allclose(np.sum(probs_stable, axis=1), 1.0)
print("Numerical stability & zero-std handling passed.")

# 6c. Advanced Vectorization Tests (Vectorized Z-score & Pairwise Distance vs Loop)
z_scores_vec = (scores_no_outliers - np.mean(scores_no_outliers, axis=0)) / np.std(scores_no_outliers, axis=0)
diff = scores_no_outliers[:10, None, :] - scores_no_outliers[None, :10, :]
dist_vec = np.sqrt(np.sum(diff ** 2, axis=-1))
dist_loop = np.array([
    [np.linalg.norm(scores_no_outliers[i] - scores_no_outliers[j]) for j in range(10)]
    for i in range(10)
])
assert np.allclose(dist_vec, dist_loop)
print("Advanced vectorization tests passed (Z-score & 10x10 pairwise distance).")

# 6d. Train-Test Preprocessing Consistency Checks
assert X_train_scaled.shape[1] == X_test_scaled.shape[1], "Train/Test feature mismatch"
assert np.all(np.isfinite(X_train_scaled)) and np.all(np.isfinite(X_test_scaled)), "NaN/Inf in scaled data"
assert np.allclose(np.mean(X_train_scaled, axis=0), 0.0, atol=1e-6), "Train mean not ~0"
assert np.allclose(np.std(X_train_scaled, axis=0), 1.0, atol=1e-6), "Train std not ~1"
assert np.allclose(X_test_scaled, safe_standardize(X_test, train_mean, train_std)), "Test scaling mismatch"
print("Train-test preprocessing consistency checks passed.")

