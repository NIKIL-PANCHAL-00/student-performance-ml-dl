import numpy as np
import pandas as pd
from scipy import stats

# ============================================================
# Maths Module 1: Descriptive Statistics (Data Ki Kahani)
# Dataset: StudentsPerformance.csv
# ============================================================

df = pd.read_csv("StudentsPerformance.csv")
math_scores = df["math score"].to_numpy()


# ------------------------------------------------------------
# 1. Central Tendency (Data ka center kahan hai?)
# ------------------------------------------------------------
print("Mean:", np.mean(math_scores))                            # 66.089
print("Median:", np.median(math_scores))                        # 66.0
# Mode numerical continuous/score columns par real project mein kam useful hota hai (categorical par zyada):
# print("Mode:", stats.mode(math_scores, keepdims=False).mode)


# ------------------------------------------------------------
# 2. Spread (ddof=1 lagane se Sample Std milta hai -> n-1)
# ------------------------------------------------------------
# Variance square units mein hota hai, real reports mein Std Dev zyada readable hota hai:
# print("Variance:", np.var(math_scores, ddof=1))
print("Std Dev:", np.std(math_scores, ddof=1))    # 15.16


# ------------------------------------------------------------
# 3. IQR & Outlier Detection (ML Pipeline ka #1 formula)
# ------------------------------------------------------------
Q1 = np.percentile(math_scores, 25)
Q3 = np.percentile(math_scores, 75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR   # 27.0
upper_bound = Q3 + 1.5 * IQR   # 107.0

outliers = math_scores[(math_scores < lower_bound) | (math_scores > upper_bound)]
print(f"IQR: {IQR}, Lower Bound: {lower_bound}, Upper Bound: {upper_bound}")
print("Outliers:", outliers)   # [18  0 22 24 26 19 23  8]


# ------------------------------------------------------------
# 4. Skewness (0 = symmetric, > 0 = right skewed, < 0 = left skewed)
# ------------------------------------------------------------
print("Skewness:", stats.skew(math_scores))   # -0.2785 (Thoda left-skewed)






# ============================================================
# Maths Module 2: Covariance, Correlation (Pearson vs Spearman) & Z-Score
# Dataset: StudentsPerformance.csv
# ============================================================

reading_scores = df["reading score"].to_numpy()


# ------------------------------------------------------------
# 1. Covariance Matrix — Scale fixed nahi hota, isliye normal EDA mein Pearson/Spearman zyada useful hai (PCA mein use hota hai)
# ------------------------------------------------------------
# cov_matrix = np.cov(math_scores, reading_scores)
# print("Covariance (Math vs Reading):", round(cov_matrix[0, 1], 2))

print("\n--- Module 2: Correlation & Z-Score ---")


# ------------------------------------------------------------
# 2. Pearson vs Spearman Correlation (-1 se +1 ke beech)
# ------------------------------------------------------------
pearson_r, _ = stats.pearsonr(math_scores, reading_scores)
spearman_rho, _ = stats.spearmanr(math_scores, reading_scores)

print(f"Pearson r:    {pearson_r:.3f}")     # 0.818 (Strong linear relationship)
print(f"Spearman rho: {spearman_rho:.3f}")  # 0.804 (Rank-based, outliers se safe)


# ------------------------------------------------------------
# 3. Z-Score Calculation & Outlier Detection (|Z| > 3)
# ------------------------------------------------------------
z_scores = stats.zscore(math_scores)
print("First 5 Z-Scores:", np.round(z_scores[:5], 2))

# Outliers detect karna (Real-world standard: |Z| > 3)
z_outliers = math_scores[np.abs(z_scores) > 3]
print("Z-Score Outliers (|Z| > 3):", z_outliers)   # [18  0 19  8]




# ============================================================
# Maths Module 3: Hypothesis Testing, p-value & Real A/B Testing
# Dataset: StudentsPerformance.csv
# ============================================================

# Real A/B Test: Kya 'test preparation course' complete karne se Math Score sach mein badhta hai?
prep_none = df[df["test preparation course"] == "none"]["math score"].to_numpy()
prep_completed = df[df["test preparation course"] == "completed"]["math score"].to_numpy()

# Independent Two-Sample t-test
t_stat, p_value = stats.ttest_ind(prep_completed, prep_none)

print("\n--- Module 3: Hypothesis Testing (A/B Test) ---")
print(f"Group A (No Prep) Mean:        {prep_none.mean():.2f}")        # 64.08
print(f"Group B (Prep Completed) Mean: {prep_completed.mean():.2f}")   # 69.70
print(f"t-statistic: {t_stat:.3f}")                                  # 5.705
print(f"p-value:     {p_value:.6e}")                                 # 1.54e-08

# Decision Rule
alpha = 0.05
if p_value < alpha:
    print("Result: Reject H0 -> Test Preparation Course statistically marks badhata hai!")
else:
    print("Result: Fail to Reject H0 -> Fark random noise ho sakta hai.")





# ============================================================
# Maths Module 4: Conditional Probability & Bayes' Theorem
# Dataset: StudentsPerformance.csv
# ============================================================

# Event A: High Math Score (>= 80)
# Event B: Test Preparation Course Completed
is_high_math = df["math score"] >= 80
is_prep = df["test preparation course"] == "completed"


# ------------------------------------------------------------
# 1. Conditional Probability — P(A | B)
# ------------------------------------------------------------
p_high_math = is_high_math.mean()              # Prior: P(Math >= 80) = 19.30%
p_high_given_prep = is_high_math[is_prep].mean()  # P(Math >= 80 | Prep Completed) = 24.58%

print("\n--- Module 4: Conditional Probability & Bayes' Theorem ---")
print(f"P(Math >= 80):                  {p_high_math * 100:.2f}%")
print(f"P(Math >= 80 | Prep Completed): {p_high_given_prep * 100:.2f}%")


# ------------------------------------------------------------
# 2. Bayes' Theorem Function — Jab raw dataset (df) already available ho toh Section 1 se seedha P(A|B) mil jata hai,
# isliye is dataset par alag se Bayes formula zaroori nahi (sirf rates diye hon tab use hota hai):
# ------------------------------------------------------------
# def bayes_theorem(prior, p_b_given_a, p_b_given_not_a):
#     p_not_a = 1 - prior
#     p_b = (p_b_given_a * prior) + (p_b_given_not_a * p_not_a)
#     posterior = (p_b_given_a * prior) / p_b
#     return posterior
#
# p_prep_given_high = is_prep[is_high_math].mean()
# p_prep_given_not_high = is_prep[~is_high_math].mean()
# bayes_prob = bayes_theorem(p_high_math, p_prep_given_high, p_prep_given_not_high)
# print(f"Bayes P(Math >= 80 | Prep Completed): {bayes_prob * 100:.2f}%")






# ============================================================
# Maths Module 5: Probability Distributions (Normal, Binomial, Poisson, PDF & CDF)
# Dataset: StudentsPerformance.csv
# ============================================================

# ------------------------------------------------------------
# 1. NORMAL DISTRIBUTION (CDF) — Continuous Exam Marks ke liye Best!
# ------------------------------------------------------------
math_mean = np.mean(math_scores)
math_std = np.std(math_scores, ddof=1)

# P(Math <= 85) aur P(Math > 85) — Normal model vs Actual data comparison
prob_less_85 = stats.norm.cdf(85, loc=math_mean, scale=math_std)
print("\n--- Module 5: Probability Distributions ---")
print(f"Normal Model P(Math <= 85): {prob_less_85 * 100:.2f}% | Actual Data: {(math_scores <= 85).mean() * 100:.2f}%")
print(f"Normal Model P(Math > 85):  {(1 - prob_less_85) * 100:.2f}% | Actual Data: {(math_scores > 85).mean() * 100:.2f}%")


# ------------------------------------------------------------
# 2 & 3. BINOMIAL & POISSON DISTRIBUTIONS (Discrete Count Events ke liye)
# ------------------------------------------------------------
# StudentsPerformance.csv continuous marks ka dataset hai, isliye Binomial/Poisson
# real project mein yahan zaroori nahi (sirf reference ke liye commented):
# p_pass = (math_scores >= 40).mean()
# prob_9_pass = stats.binom.pmf(k=9, n=10, p=p_pass)   # 10 random students mein exact 9 pass hone ka chance
# prob_6_calls = stats.poisson.pmf(k=6, mu=4)         # Per-hour count events ke liye





# ============================================================
# Maths Module 6: Information Theory (Entropy, Cross-Entropy & KL Divergence)
# Dataset: StudentsPerformance.csv
# ============================================================

# 1e-12 (epsilon) add karte hain taaki log(0) se -inf error na aaye
eps = 1e-12


# ------------------------------------------------------------
# 1. Entropy H(p) — Dataset ke Categorical Columns ki Impurity/Uncertainty
# ------------------------------------------------------------
p_gender = df["gender"].value_counts(normalize=True).to_numpy()
p_groups = df["race/ethnicity"].value_counts(normalize=True).to_numpy()

entropy_gender = -np.sum(p_gender * np.log2(p_gender + eps))   # ~0.9991 bits (50-50 split -> max uncertainty)
entropy_groups = -np.sum(p_groups * np.log2(p_groups + eps))   # ~2.1951 bits

print("\n--- Module 6: Information Theory ---")
print(f"Entropy(gender):         {entropy_gender:.4f} bits")
print(f"Entropy(race/ethnicity): {entropy_groups:.4f} bits")


# ------------------------------------------------------------
# 2 & 3. Cross-Entropy & KL Divergence — Model training (predicted q) ya Data Drift ke time use hota hai,
# raw CSV EDA par zaroorat nahi:
# ------------------------------------------------------------
# q_uniform = np.ones_like(p_groups) / len(p_groups)
# cross_entropy = -np.sum(p_groups * np.log2(q_uniform + eps))
# kl_div = np.sum(p_groups * np.log2((p_groups + eps) / (q_uniform + eps)))
# print(f"Cross-Entropy H(p, q):   {cross_entropy:.4f} bits")
# print(f"KL Divergence D_KL:      {kl_div:.4f} bits")
# print(f"Check H(p) + KL:         {entropy_groups + kl_div:.4f} bits")





# ============================================================
# Maths Module 7: Linear Algebra (Vectors, L1/L2 Norms & Cosine Similarity)
# Dataset: StudentsPerformance.csv
# ============================================================

# Har student ek 3D vector hai: [math score, reading score, writing score]
scores_matrix = df[["math score", "reading score", "writing score"]].to_numpy()

# Real-world ML mein L1/L2 Norm, Euclidean Distance (KNN/K-Means), aur Cosine Similarity (NLP)
# algorithms ke andar automatically calculate hote hain — raw tabular script mein manual demo zaroori nahi:
# s0, s1, s3 = scores_matrix[0], scores_matrix[1], scores_matrix[3]
# l1_s0 = np.linalg.norm(s0, ord=1)
# l2_s0 = np.linalg.norm(s0, ord=2)
# dist_0_1 = np.linalg.norm(s0 - s1)
# def cosine_similarity(u, v):
#     return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
# print("Cosine Similarity (S0 vs S1):", cosine_similarity(s0, s1))







# ============================================================
# Maths Module 8: Matrices, Rank, Eigenvalues, Eigenvectors & SVD
# Dataset: StudentsPerformance.csv (scores_matrix: 1000 x 3)
# ============================================================


# ------------------------------------------------------------
# 1. Matrix Rank Check (Redundant column pakadna)
# ------------------------------------------------------------
print("\n--- Module 8: Matrices, Rank, Eigenvalues & SVD ---")
print("Scores Matrix Shape:", scores_matrix.shape)                # (1000, 3)
print("Matrix Rank:", np.linalg.matrix_rank(scores_matrix))     # 3 (Teeno columns independent hain)


# ------------------------------------------------------------
# 2. Eigenvalues & Eigenvectors (3x3 Covariance Matrix -> PCA ka base!)
# ------------------------------------------------------------
cov_3x3 = np.cov(scores_matrix, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eig(cov_3x3)

print("Eigenvalues (Variance):", np.round(eigenvalues.real, 2))   # [610.12, 53.92, 9.95] -> 1st PC ~90.5% info rakhta hai!
print("Eigenvectors (columns):\n", np.round(eigenvectors.real, 4))

# Verify A @ v == lambda * v — Sirf linear algebra proof (real project mein zaroori nahi)
# v1 = eigenvectors[:, 0]
# print("Verify A @ v1 == lambda * v1:", np.allclose(cov_3x3 @ v1, eigenvalues[0] * v1))


# ------------------------------------------------------------
# 3. SVD — 3 columns wale chhote dataset par PCA/SVD compression ki zaroorat nahi (50+ features par use hota hai)
# ------------------------------------------------------------
# U, S, Vt = np.linalg.svd(scores_matrix, full_matrices=False)
# X_reconstructed = U @ np.diag(S) @ Vt
# print("Exact Reconstruction?:", np.allclose(scores_matrix, X_reconstructed))




# ============================================================
# Maths Module 9: Calculus (Derivatives, Gradients & Chain Rule)
# Dataset: StudentsPerformance.csv
# ============================================================

# Real-world tabular ML project mein Scikit-Learn/PyTorch gradients andar se khud calculate karte hain
# (ye manual single-row Chain Rule aur Numerical Gradient Check sirf concept samajhne ke liye hai):
# x = df["reading score"].iloc[1] / 100.0
# y = df["math score"].iloc[1] / 100.0
# w = 0.5
# z = w * x
# loss = (y - z) ** 2
# dL_dz = -2 * (y - z)
# dz_dw = x
# dL_dw = dL_dz * dz_dw
# print(f"Loss: {loss:.4f} | Analytical Gradient: {dL_dw:.4f}")
# eps = 1e-5
# num_grad = (((y - (w + eps) * x) ** 2) - ((y - (w - eps) * x) ** 2)) / (2 * eps)
# print(f"Numerical Gradient Check: {num_grad:.4f}")




# ============================================================
# Maths Module 10: Optimization (Gradient Descent on 1000 Students)
# Dataset: StudentsPerformance.csv
# ============================================================

# Real-world tabular ML project mein Scikit-Learn (LinearRegression / SGDRegressor) ya PyTorch Adam
# ye optimization andar se khud karte hain (ye manual loop sirf intuition samajhne ke liye hai):
# X_norm = reading_scores / 100.0
# y_norm = math_scores / 100.0
# def loss_fn(w):
#     return np.mean((y_norm - w * X_norm) ** 2)
# def grad_fn(w):
#     return np.mean(-2 * X_norm * (y_norm - w * X_norm))
# w, lr, epochs = -1.0, 0.5, 25
# for step in range(1, epochs + 1):
#     w = w - lr * grad_fn(w)
#     if step % 5 == 0 or step == 1:
#         print(f"Step {step:2d} | w = {w:.4f} | MSE Loss = {loss_fn(w):.4f}")


# ============================================================
# Bonus Real-World Statistics: One-Way ANOVA & Chi-Square Test (PDF ke alawa)
# ============================================================

# 1. One-Way ANOVA — 3+ Groups Compare karna (race/ethnicity ke 5 groups vs math_score)
groups_math = [
    group["math score"].to_numpy()
    for _, group in df.groupby("race/ethnicity")
]
f_stat, anova_p = stats.f_oneway(*groups_math)
print("\n--- Bonus: One-Way ANOVA (Race/Ethnicity vs Math Score) ---")
print(f"F-statistic: {f_stat:.3f} | p-value: {anova_p:.6e}")
if anova_p < 0.05:
    print("Result: Reject H0 -> Kam se kam ek group ka average math score significantly alag hai!")
else:
    print("Result: Fail to Reject H0 -> Sab groups ke math scores similar hain.")

# 2. Chi-Square Test of Independence — Categorical vs Categorical (gender vs test_prep)
contingency_table = pd.crosstab(df["gender"], df["test preparation course"])
chi2, chi_p, dof, _ = stats.chi2_contingency(contingency_table)
print("\n--- Bonus: Chi-Square Test (Gender vs Test Prep Course) ---")
print(f"Chi2: {chi2:.3f} | dof: {dof} | p-value: {chi_p:.4f}")
if chi_p < 0.05:
    print("Result: Reject H0 -> Gender aur Test Prep aapas mein dependent hain.")
else:
    print("Result: Fail to Reject H0 -> Gender aur Test Prep independent hain (koi bias nahi).")