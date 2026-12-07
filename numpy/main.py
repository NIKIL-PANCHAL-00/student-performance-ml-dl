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

# 3. Special Arrays (Placeholders & ML Weights ke liye - abhi is dataset ke liye zaroori nahi)
# print("\n--- Special Arrays ---")
# zeros = np.zeros((2, 3))
# print("Zeros (2x3):\n", zeros)
#
# ones = np.ones((3, 6), dtype=int)
# print("Ones (3x6):\n", ones)
#
# full_arr = np.full((2, 2), 100)  # Max possible score placeholder
# print("Full (2x2 with 100):\n", full_arr)
#
# identity = np.eye(3)  # 3x3 Identity Matrix (3 subjects ke liye)
# print("Identity Matrix (3x3):\n", identity)

# 4. Sequences banana: arange vs linspace (abhi is dataset ke liye zaroori nahi)
# print("\n--- Sequences ---")
# # Student indices 0 se 10 tak step 2 ke saath (stop include nahi hota)
# student_indices = np.arange(0, 10, 2)
# print("arange (0 to 10, step 2):", student_indices)
#
# # Score range 0 se 100 ke beech 5 equal grade-bins (stop include hota hai)
# score_bins = np.linspace(0, 100, 5)
# print("linspace (0 to 100, 5 points):", score_bins)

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

# 2. flatten() vs ravel() (Images/CNNs ke liye zyada use hota hai - abhi zaroori nahi)
# sample_2d = scores_2d[:2].copy()
# flat_copy = sample_2d.flatten()  # Naya copy (safe)
# ravel_view = sample_2d.ravel()   # View (fast)
# print("Flattened first 2 students:", flat_copy)

# 3. Transpose (.T) -> (1000, 3) ko (3, 1000) banana (har row ek subject)
scores_T = scores_2d.T
print("Original shape:", scores_2d.shape, "| Transposed shape:", scores_T.shape)

# 4. Stacking & Splitting
# batch1 = scores_2d[:500]
# batch2 = scores_2d[500:]
# combined_v = np.vstack((batch1, batch2))  # Multiple CSVs/batches jodne ke liye
# print("vstack shape:", combined_v.shape)

# Horizontal Stack: scores_2d ke side mein ek naya column (y_2d) jodne ke liye
combined_h = np.hstack((X, y_2d))
print("hstack (X + y_2d) shape:", combined_h.shape)

# Splitting: 1000 students ko 4 equal batches mein todna (abhi zaroori nahi)
# batches = np.split(scores_2d, 4)
# print("Total batches:", len(batches), "| Each batch shape:", batches[0].shape)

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

# 2. Broadcasting demo (abhi zaroori nahi — Z-score mein broadcasting automatically use hoti hai)
# bonus = np.array([2, 3, 5])  # Math +2, Reading +3, Writing +5
# updated_scores = scores_2d + bonus
# print("First student original:", scores_2d[0], "| With bonus:", updated_scores[0])

# 3. Z-Score Standardization (ML model ke liye scaling - 1 line mein!)
scores_scaled = (scores_2d - np.mean(scores_2d, axis=0)) / np.std(scores_2d, axis=0)
print("Scaled first 3 students:\n", np.round(scores_scaled[:3], 3))

# ============================================================
# Module 5: Linear Algebra & np.random (Train-Test Split)
# ============================================================
print("\n=== Module 5: Linear Algebra & np.random ===")

# 1. Matrix Multiplication (@) demo (abhi zaroori nahi)
# weights = np.array([0.4, 0.3, 0.3])
# weighted_scores = scores_2d @ weights
# print("First 5 students weighted scores:", np.round(weighted_scores[:5], 2))

# 2. Euclidean Distance (np.linalg.norm) demo (abhi zaroori nahi)
# dist = np.linalg.norm(scores_2d[0] - scores_2d[1])
# print("Distance between Student 0 and Student 1:", round(dist, 2))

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
