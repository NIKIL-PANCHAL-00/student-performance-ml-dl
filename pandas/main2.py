import pandas as pd  # Standard convention, har jagah 'pd' use hota hai

# ============================================================
# Pandas Module 1: Series, DataFrames & Data Inspection
# Dataset: StudentsPerformance.csv
# ============================================================


# ------------------------------------------------------------
# A. Series aur DataFrame banana
# ------------------------------------------------------------

# 1. Series (1D labeled array) — Real-world project mein iski zaroorat nahi hoti (sirf syntax practice ke liye)
# first_student_marks = pd.Series(
#     [72, 72, 74],
#     index=["Math", "Reading", "Writing"]
# )
# print("--- 1D Series ---")
# print(first_student_marks)
# print("Math Marks:", first_student_marks["Math"])  # Output: 72


# 2. DataFrame (Dictionary se table banana) — Real-world mein seedha CSV load karte hain
# sample_data = {
#     "Gender": ["female", "female", "female", "male"],
#     "Lunch": ["standard", "standard", "standard", "free/reduced"],
#     "Math_Score": [72, 69, 90, 47],
#     "Reading_Score": [72, 90, 95, 57],
#     "Writing_Score": [74, 88, 93, 44],
# }
# sample_df = pd.DataFrame(sample_data)
# print("\n--- 2D Sample DataFrame ---")
# print(sample_df)


# ------------------------------------------------------------
# B. CSV / Excel File Load & Save karna
# ------------------------------------------------------------

# 1. CSV load karna (Module 16 ke production-safe options ek hi jagah combined)
df = pd.read_csv(
    "StudentsPerformance.csv",
    na_values=["NA", "N/A", "Unknown", "-"],
    on_bad_lines="skip",
    encoding="utf-8",
)

# Excel ya JSON load karne ka tareeka (sirf reference ke liye):
# df = pd.read_excel("StudentsPerformance.xlsx")
# df = pd.read_json("StudentsPerformance.json")

# 2. Data ko wapas CSV mein save karna (index=False zaroori hai warna extra index column jud jata hai)
# df.to_csv("cleaned_students_performance.csv", index=False)


# ------------------------------------------------------------
# C. Data Inspection (Kisi bhi naye dataset par sabse pehle ye 6 commands!)
# ------------------------------------------------------------

# 1. Top 5 rows dekhna
print("\n--- 1. Head (Top 5 rows) ---")
print(df.head())       # df.head(10) se 10 rows dikhengi

# Optional: Sirf tab use karo jab file ke end mein extra/blank rows ka doubt ho
# print("\n--- Tail (Last 2 rows) ---")
# print(df.tail(2))

# 2. Optional: df.info() mein shape aur column names dono already mil jaate hain
# print("\n--- 2. Shape & Columns ---")
# print("Shape:", df.shape)          # (1000, 8) -> 1000 rows, 8 columns
# print("Columns:", df.columns)      # Saare 8 column names ki list

# 3. Data types, Memory aur Non-Null (Missing values) ek saath dekhna
print("\n--- 3. Info ---")
df.info()

# 4. Numerical columns (math, reading, writing) ka statistical summary
print("\n--- 4. Statistical Summary (Describe) ---")
print(df.describe())

# 5. Categorical (text) columns mein har category kitni baar aayi hai (Class balance check)
print("\n--- 5. Value Counts (Categorical Columns) ---")
print("\nGender:\n", df["gender"].value_counts())
print("\nRace/Ethnicity:\n", df["race/ethnicity"].value_counts())
print("\nParental Education:\n", df["parental level of education"].value_counts())
print("\nLunch:\n", df["lunch"].value_counts())
print("\nTest Preparation Course:\n", df["test preparation course"].value_counts())




# Real-world project mein ek hi script mein dobara import aur read_csv nahi karte (Module 1 mein already load hai)
# import pandas as pd
# df = pd.read_csv("StudentsPerformance.csv")

# ============================================================
# Pandas Module 2: Selecting, Filtering, loc vs iloc
# Dataset: StudentsPerformance.csv
# ============================================================


# ------------------------------------------------------------
# A. Columns Select karna
# ------------------------------------------------------------

# 1. Single column -> Series (1D)
math_scores = df["math score"]
print("--- Single Column (1D Series) ---")
print(math_scores.head(3))

# 2. Multiple columns -> DataFrame (2D) — Double brackets [[ ]] dhyan rakhna!
subset = df[["gender", "math score", "reading score"]]
print("\n--- Multiple Columns (2D DataFrame) ---")
print(subset.head(3))


# ------------------------------------------------------------
# B. loc vs iloc (Interview ka #1 Sawaal)
# ------------------------------------------------------------

# 1. loc vs iloc slicing — Sirf interview/practice demo (real project mein rows 0-2 slice nahi karte)
# print("\n--- loc[0:2, ['gender', 'math score']] (Rows 0, 1, 2 — total 3 rows) ---")
# print(df.loc[0:2, ["gender", "math score"]])
#
# print("\n--- iloc[0:2, 0:2] (Rows 0, 1 & Cols 0, 1 — total 2x2) ---")
# print(df.iloc[0:2, 0:2])

# 3. ML Classic: Features (X) aur Target (y) alag karna
X = df.iloc[:, :-1]   # Saari rows, last column ('writing score') chhod kar sab
y = df.iloc[:, -1]    # Saari rows, sirf last column ('writing score')
print("\nX shape:", X.shape, "| y shape:", y.shape)   # (1000, 7) | (1000,)


# ------------------------------------------------------------
# C. Conditional Filtering (Boolean Masking in Pandas)
# ------------------------------------------------------------

# 1. Single condition: Math score >= 90
high_math = df[df["math score"] >= 90]
print("\nMath >= 90 students:", len(high_math))   # 58 students

# 2. Multiple conditions (& = AND, | = OR, ~ = NOT — parentheses mandatory!)
prep_high = df[(df["test preparation course"] == "completed") & (df["math score"] >= 90)]
print("Prep completed & Math >= 90:", len(prep_high))   # 32 students

# 3. .isin() -> Ek hi column mein multiple values check karna (SQL ke IN jaisa)
groups_ab = df[df["race/ethnicity"].isin(["group A", "group B"])]
print("Group A ya Group B students:", len(groups_ab))   # 279 students

# 4. .query() -> Same filter ka alternative syntax (dono ek saath chalane ki zaroorat nahi)
# Note: Column name mein space ho toh backticks (`...`) lagana zaroori hai!
# fast_filter = df.query("`test preparation course` == 'completed' and `math score` >= 90")
# print("Query result count:", len(fast_filter))   # 32 students


# ------------------------------------------------------------
# D. Condition ke basis par value update karna (Best Practice)
# ------------------------------------------------------------

# Bina business rule ke original scores overwrite nahi karte (ML data kharab ho sakta hai)
# df.loc[df["math score"] < 35, "math score"] = 35
# print("\nUpdate ke baad minimum math score:", df["math score"].min())   # 35



# Agar alag file mein run karo toh niche wali 2 lines uncomment karna:
# import pandas as pd
# df = pd.read_csv("StudentsPerformance.csv")

# ============================================================
# Pandas Module 3: Data Cleaning (Missing Values, Duplicates, Types & Renaming)
# Dataset: StudentsPerformance.csv
# ============================================================


# ------------------------------------------------------------
# A. Missing Values Detect & Handle karna
# ------------------------------------------------------------

# 1. Har column mein kitne NaN hain check karna (EDA ka sabse common command)
print("\n--- Missing Values Count ---")
print(df.isnull().sum())

# 2. Missing rows drop karna (Sirf tab jab missing rows bahut kam hon — yahan demo ke liye commented)
# df_dropped = df.dropna()
# df_sub = df.dropna(subset=["math score"])

# 3. Missing values Fill (Impute) karna — Real-world ML pipeline mein safe rehta hai
# Numerical columns ka fillna neeche Section C (pd.to_numeric ke baad) mein ho raha hai, isliye yahan double fillna zaroori nahi:
# for col in ["math score", "reading score", "writing score"]:
#     df[col] = df[col].fillna(df[col].median())

# Categorical (text) columns ko Mode (sabse zyada aane wali value) se fill
for col in ["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"]:
    df[col] = df[col].fillna(df[col].mode()[0])


# ------------------------------------------------------------
# B. Duplicates Detect & Remove karna
# ------------------------------------------------------------

print("\nDuplicates Count:", df.duplicated().sum())   # 0 duplicates
df = df.drop_duplicates()

# Specific column ke basis par duplicates hatana (sirf jab ID/Name column ho):
# df = df.drop_duplicates(subset=["student_id"], keep="first")


# ------------------------------------------------------------
# C. Data Types Fix karna (pd.to_numeric & astype)
# ------------------------------------------------------------

# Agar kisi score mein galat text ("N/A") aa jaye toh errors='coerce' use NaN bana dega
for col in ["math score", "reading score", "writing score"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].fillna(df[col].median()).astype(int)


# ------------------------------------------------------------
# D. Columns Rename & Drop karna
# ------------------------------------------------------------

# Column rename karna (spaces aur '/' hatana ML pipelines ke liye best habit hai)
df = df.rename(columns={
    "race/ethnicity": "race_ethnicity",
    "parental level of education": "parental_education",
    "test preparation course": "test_prep",
    "math score": "math_score",
    "reading score": "reading_score",
    "writing score": "writing_score",
})

# Faltu column drop karna (is dataset ke saare 8 columns useful hain, isliye commented)
# df = df.drop(columns=["lunch"])

print("\nCleaned Columns:", df.columns.tolist())
print("Final Shape:", df.shape)   # (1000, 8)






# ============================================================
# Pandas Module 4: GroupBy, Aggregations, Pivot Tables & Sorting
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A. Sorting & Top-N (sort_values, nlargest)
# ------------------------------------------------------------

# 1 & 2. Full sort sirf tab chahiye jab poora table order mein save/display karna ho (Top-N ke liye nlargest fast hai)
# top_math = df.sort_values(by="math_score", ascending=False)
# print("\n--- Top 3 Math Scores (sort_values) ---")
# print(top_math[["gender", "race_ethnicity", "math_score"]].head(3))

# multi_sort = df.sort_values(by=["race_ethnicity", "math_score"], ascending=[True, False])
# print("\n--- Multi-Column Sort (Top 3) ---")
# print(multi_sort[["race_ethnicity", "math_score", "reading_score"]].head(3))

# 3. Shortcut: Sirf Top 5 highest math scores (poore data ko sort karne se fast hai)
top_5 = df.nlargest(5, "math_score")
print("\n--- Top 5 Math Scores (nlargest) ---")
print(top_5[["gender", "test_prep", "math_score"]])


# ------------------------------------------------------------
# B. groupby() & Multiple Aggregations (.agg())
# ------------------------------------------------------------

# 1 & 2. Basic groupby aur list-agg — Neeche Named Aggregation (Section 3) zyada clean production standard hai
# prep_avg = df.groupby("test_prep")["math_score"].mean()
# print("\n--- Basic GroupBy (Test Prep Avg Math) ---")
# print(prep_avg)

# prep_stats = df.groupby("test_prep")["math_score"].agg(["count", "mean", "max", "min"])
# print("\n--- Multiple Aggregations (.agg) ---")
# print(prep_stats)

# 3. Alag-alag columns par alag functions (Production standard + reset_index)
summary = df.groupby("race_ethnicity").agg(
    Avg_Math=("math_score", "mean"),
    Max_Reading=("reading_score", "max"),
    Total_Students=("gender", "count"),
).reset_index()
print("\n--- Production Named Aggregation ---")
print(summary)


# ------------------------------------------------------------
# C. ML Feature Engineering Secret: groupby().transform()
# ------------------------------------------------------------

# Har student ke saamne uske group ka average math score add karna (bina rows kam kiye)
df["Group_Avg_Math"] = df.groupby("race_ethnicity")["math_score"].transform("mean")

# Naya powerful ML feature: Kya ye student apne group ke average se zyada score kar raha hai?
df["Above_Group_Avg"] = df["math_score"] - df["Group_Avg_Math"]
print("\n--- GroupBy transform() Features ---")
print(df[["race_ethnicity", "math_score", "Group_Avg_Math", "Above_Group_Avg"]].head())


# ------------------------------------------------------------
# D. Pivot Table (2D Cross-Summary)
# ------------------------------------------------------------

# Rows = parental_education, Columns = test_prep, Values = Average math_score
pivot = pd.pivot_table(
    df,
    values="math_score",
    index="parental_education",
    columns="test_prep",
    aggfunc="mean",
    fill_value=0,   # Jahan koi combination na ho wahan NaN ki jagah 0
)
print("\n--- Pivot Table (Parental Education vs Test Prep Avg Math) ---")
print(pivot)





# ============================================================
# Pandas Module 5: Merging, Concat & Feature Engineering (apply, map)
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A. pd.merge() (Single CSV mein second table nahi hai — multi-table project mein use hota hai)
# ------------------------------------------------------------
# group_meta = pd.DataFrame({
#     "race_ethnicity": ["group A", "group B", "group C", "group D"],
#     "Center": ["North", "South", "East", "West"],
# })
# inner_df = pd.merge(df, group_meta, on="race_ethnicity", how="inner")
# left_df = pd.merge(df, group_meta, on="race_ethnicity", how="left")
# print("\n--- pd.merge() ---")
# print("Inner shape:", inner_df.shape, "| Left shape:", left_df.shape)
# print(left_df[["race_ethnicity", "math_score", "Center"]].tail())


# ------------------------------------------------------------
# B. pd.concat() (Single CSV mein split-stack demo ki zaroorat nahi)
# ------------------------------------------------------------
# part_1 = df[df["gender"] == "female"].head(2)
# part_2 = df[df["gender"] == "male"].head(2)
# stacked_df = pd.concat([part_1, part_2], axis=0, ignore_index=True)
# print("\n--- pd.concat() ---")
# print(stacked_df[["gender", "race_ethnicity", "math_score"]])


# ------------------------------------------------------------
# C. Feature Engineering: map(), apply() aur pd.cut()
# ------------------------------------------------------------

# 1. .map() -> Categories ko numbers mein encode karna (ML models ke liye)
prep_map = {"none": 0, "completed": 1}
df["Prep_Code"] = df["test_prep"].map(prep_map)

# 2. .apply() single column par (lambda function ke saath)
df["Math_Status"] = df["math_score"].apply(lambda x: "Pass" if x >= 40 else "Fail")

# 3. Slow row-wise apply() ki jagah real-world mein fast Vectorized math use karte hain:
# def calc_avg_score(row):
#     return round((row["math_score"] + row["reading_score"] + row["writing_score"]) / 3, 2)
# df["Avg_Score"] = df.apply(calc_avg_score, axis=1)

df["Avg_Score"] = ((df["math_score"] + df["reading_score"] + df["writing_score"]) / 3).round(2)

# 4. pd.cut() -> Continuous number ko bins/categories mein todna (ML Classic!)
df["Grade"] = pd.cut(
    df["Avg_Score"],
    bins=[0, 40, 60, 80, 100],
    labels=["Fail", "Average", "Good", "Topper"],
    include_lowest=True,   # 0 score bhi include ho (NaN na bane)
)

print("\n--- Feature Engineering (map, apply, pd.cut) ---")
print(df[["test_prep", "Prep_Code", "math_score", "Math_Status", "Avg_Score", "Grade"]].head(8))
print("\nGrade Distribution:\n", df["Grade"].value_counts())






# ============================================================
# Pandas Module 6: DateTime, String Ops, One-Hot Encoding & ML-Ready Pipeline
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A. DateTime Feature Engineering (.dt)
# ------------------------------------------------------------
# StudentsPerformance.csv mein koi Date/Time column nahi hai, isliye commented hai.
# Agar real dataset mein 'exam_date' column hota toh aise use karte:
# df["exam_date"] = pd.to_datetime(df["exam_date"])
# df["Year"] = df["exam_date"].dt.year
# df["Month"] = df["exam_date"].dt.month
# df["Day_Name"] = df["exam_date"].dt.day_name()
# df["DayOfWeek"] = df["exam_date"].dt.dayofweek
# df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)


# ------------------------------------------------------------
# B. String Cleaning & Text Feature Engineering (.str)
# ------------------------------------------------------------

# 1. Extra spaces hatao (.strip) aur sabko lowercase karo
df["race_ethnicity"] = df["race_ethnicity"].str.strip().str.lower()
df["parental_education"] = df["parental_education"].str.strip().str.lower()

# 2. Check karo kin students ke parents ke paas degree hai (associate/bachelor/master)
df["Has_Degree"] = df["parental_education"].str.contains("degree", case=False).astype(int)

# 3. 'group b' se letter nikalna — Sirf .str.split() practice demo (real ML mein zaroorat nahi kyunki race_ethnicity encode ho raha hai)
# df["Group_Letter"] = df["race_ethnicity"].str.split(" ").str[1].str.upper()

print("\n--- String Ops (.str) ---")
print(df[["race_ethnicity", "parental_education", "Has_Degree"]].head(6))


# ------------------------------------------------------------
# C & D. One-Hot Encoding (pd.get_dummies) -> 100% ML-Ready DataFrame
# ------------------------------------------------------------

# Temporary text helper columns + test_prep (already Prep_Code 0/1 mein encoded hai) hatana
ml_df = df.drop(columns=["test_prep", "Math_Status", "Grade"], errors="ignore")

# Categorical columns ko 0/1 binary columns mein convert karna (drop_first=True & dtype=int)
ml_ready_df = pd.get_dummies(
    ml_df,
    columns=["gender", "race_ethnicity", "parental_education", "lunch"],
    drop_first=True,
    dtype=int,
)

print("\n--- 100% ML-Ready DataFrame ---")
print("Shape:", ml_ready_df.shape)
print("Non-numeric columns left:", ml_ready_df.select_dtypes(exclude="number").columns.tolist())
print(ml_ready_df.head(3))




# ============================================================
# Pandas Bonus Module 7: Pro-Level Pandas (Time-Series, Memory, Parquet & Reshaping)
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A. Time-Series Features: shift() & rolling()
# ------------------------------------------------------------
# StudentsPerformance.csv mein Date/Time-Series column nahi hai (har row alag student hai),
# isliye Time-Series features yahan apply nahi honge. Stock/Sales data par aise chalate hain:
# sales["Prev_Day_Rev"] = sales["Revenue"].shift(1)
# sales["3Day_Avg"] = sales["Revenue"].rolling(window=3).mean()
# sales["Pct_Change"] = sales["Revenue"].pct_change() * 100


# ------------------------------------------------------------
# B. Memory Optimization (RAM Bachane ka Pro Tareeka)
# ------------------------------------------------------------
# Ye dataset sirf 1000 rows (~155 KB) ka hai — is par RAM optimization ki zaroorat nahi.
# Jab real project mein 5 lakh+ rows (100 MB - 10 GB) hon tab seedha df par lagana:
# print("Before (MB):", round(df.memory_usage(deep=True).sum() / (1024**2), 2))
# for col in ["gender", "race_ethnicity", "parental_education", "lunch", "test_prep"]:
#     df[col] = df[col].astype("category")
# for col in ["math_score", "reading_score", "writing_score"]:
#     df[col] = df[col].astype("int16")
# print("After (MB):", round(df.memory_usage(deep=True).sum() / (1024**2), 2))

# Badi CSV file (e.g. 10 GB) ko chunks mein padhna (ye file sirf 103 KB hai, isliye commented):
# for chunk in pd.read_csv("huge_file.csv", chunksize=100000):
#     process(chunk)


# ------------------------------------------------------------
# C. Parquet Format (Fast Save & Load)
# ------------------------------------------------------------
# Tumhare environment mein pyarrow already installed hai — save karna ho toh uncomment karo:
# opt_df.to_parquet("students_cleaned.parquet", index=False)
# df_fast = pd.read_parquet("students_cleaned.parquet")   # Category/int16 types intact rehte hain!


# ------------------------------------------------------------
# D. Reshaping: melt() & explode()
# ------------------------------------------------------------

# 1. melt(): Sirf tab use karo jab Seaborn/Matplotlib se multi-subject chart banana ho (ML training ke liye zaroori nahi)
# long_scores = pd.melt(
#     df.reset_index(),
#     id_vars=["index", "gender", "test_prep"],
#     value_vars=["math_score", "reading_score", "writing_score"],
#     var_name="Subject",
#     value_name="Marks",
# )
# print("\n--- Melted (Wide -> Long format) ---")
# print("Melted shape:", long_scores.shape)   # (3000, 5)
# print(long_scores.head(6))

# 2. explode(): Is dataset ke kisi cell mein list nahi hai, isliye use nahi hoga:
# exploded_df = skills_df.explode("Skills").reset_index(drop=True)






# ============================================================
# Pandas Module 8: Indexing Mastery (set_index, reset_index, sort_index)
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A, B & C. set_index / reset_index / sort_index (Demo)
# ------------------------------------------------------------
# Is dataset mein koi unique Student_ID ya Date column nahi hai, isliye non-unique
# 'race_ethnicity' ko index banana real project mein zaroori nahi hai:
# idx_df = df[["gender", "race_ethnicity", "math_score"]].set_index("race_ethnicity")
# normal_df = idx_df.reset_index()
# sorted_asc = idx_df.sort_index()
# sorted_desc = idx_df.sort_index(ascending=False)

# Real-world mein sirf filtering/outlier-removal ke baad clean 0..N index ke liye use hota hai:
df = df.reset_index(drop=True)





# ============================================================
# Pandas Module 9: Advanced Missing Value Handling & Outlier Detection
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# 1. Missing Values Detection & Handling (A–E)
# ------------------------------------------------------------

# A. Missing Values Detect karna (Module 3 mein isnull().sum() already check ho chuka hai)
# print("\n--- Module 9: Missing Values Check ---")
# print("Total missing values:", df.isna().sum().sum())
# print("Complete non-missing rows:", df.notna().all(axis=1).sum())

# B. dropna() — Reference options (is dataset mein 0 NaN hain, isliye commented)
# df.dropna()                       # Kisi bhi column mein NaN ho toh row delete
# df.dropna(axis=1)                 # Jis column mein NaN ho wo column delete
# df.dropna(how="all")              # Sirf tab delete jab poori row missing ho
# df.dropna(subset=["math_score"])  # Specific column missing ho tabhi delete

# C. fillna() — Mean / Median / Mode (Module 3 mein already safe imputation kar chuke hain)
# df["math_score"] = df["math_score"].fillna(df["math_score"].mean())
# df["math_score"] = df["math_score"].fillna(df["math_score"].median())
# df["lunch"] = df["lunch"].fillna(df["lunch"].mode()[0])

# D & E. Forward Fill, Backward Fill & interpolate() — Sirf Time-Series/Sequential data ke liye:
# df["math_score"] = df["math_score"].ffill()
# df["math_score"] = df["math_score"].bfill()
# df["math_score"] = df["math_score"].interpolate()


# ------------------------------------------------------------
# 2. Outlier Detection & Handling (IQR Method)
# ------------------------------------------------------------

# A. Summary check (Module 1 mein df.describe() already check ho chuka hai)
# print("\n--- Scores Describe (Outlier Check) ---")
# print(df[["math_score", "reading_score", "writing_score"]].describe())

# B. IQR Method — Teeno score columns par outliers detect & cap karna
limits = {}
for col in ["math_score", "reading_score", "writing_score"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    limits[col] = (lower, upper)
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"\n[{col}] Lower={lower}, Upper={upper} | Outliers={len(outliers)} -> {outliers[col].tolist()}")

# C. Outlier Remove karna (Optional alternative — 1000 rows jaise chhote dataset par rows delete karne ki jagah Capping better hai)
lower_math, upper_math = limits["math_score"]
# clean_df = df[(df["math_score"] >= lower_math) & (df["math_score"] <= upper_math)].reset_index(drop=True)
# print("\nMath outliers remove karne ke baad shape:", clean_df.shape)

# D. Outlier Capping (Winsorization-style — bina rows delete kiye limit par cap karna)
df["math_score_capped"] = df["math_score"].clip(lower=lower_math, upper=upper_math)
print("\nBefore capping min math:", df["math_score"].min(), "| After capping min math:", df["math_score_capped"].min())





# ============================================================
# Pandas Module 10: Advanced GroupBy (agg, transform, filter & rank)
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A. Multiple Columns GroupBy
# ------------------------------------------------------------
multi_group = df.groupby(["gender", "test_prep"])["math_score"].mean()
print("\n--- A. Multiple Columns GroupBy (Gender + Test Prep) ---")
print(multi_group)


# ------------------------------------------------------------
# B. Advanced Aggregation (.agg())
# ------------------------------------------------------------
agg_stats = df.groupby("race_ethnicity")["math_score"].agg(
    ["count", "mean", "sum", "min", "max", "std"]
)
print("\n--- B. Advanced Aggregation (.agg) ---")
print(agg_stats)

# Custom Named Aggregation — Module 4 mein 'summary' already ban chuka hai (duplicate avoid karne ke liye commented)
# summary_m10 = df.groupby("race_ethnicity").agg(
#     Average_Math=("math_score", "mean"),
#     Maximum_Math=("math_score", "max"),
#     Total_Students=("gender", "count"),
# ).reset_index()
# print("\n--- Custom Named Aggregation ---")
# print(summary_m10)


# ------------------------------------------------------------
# C. Advanced Feature Engineering: transform()
# ------------------------------------------------------------
df["Edu_Avg_Reading"] = df.groupby("parental_education")["reading_score"].transform("mean")
df["Reading_Diff"] = df["reading_score"] - df["Edu_Avg_Reading"]
print("\n--- C. transform() (Parental Education Avg Reading) ---")
print(df[["parental_education", "reading_score", "Edu_Avg_Reading", "Reading_Diff"]].head())


# ------------------------------------------------------------
# D. GroupBy Filter (Is dataset ke har group mein 89+ rows hain, koi rare/noisy group nahi — isliye commented)
# ------------------------------------------------------------
# large_groups = df.groupby("race_ethnicity").filter(lambda x: len(x) >= 150)
# high_avg_groups = df.groupby("race_ethnicity").filter(lambda x: x["math_score"].mean() > 67)


# ------------------------------------------------------------
# E. GroupBy + Rank (Advanced Feature Engineering)
# ------------------------------------------------------------
df["Group_Math_Rank"] = df.groupby("race_ethnicity")["math_score"].rank(
    ascending=False,
    method="dense",
)
print("\n--- E. GroupBy + Rank ---")
print(df[["gender", "race_ethnicity", "math_score", "Group_Math_Rank"]].head(8))






# ============================================================
# Pandas Module 11: Advanced Merging & Data Quality
# Dataset: StudentsPerformance.csv (Module 3 & 6 ke baad wale df ke saath)
# ============================================================


# ------------------------------------------------------------
# A, B & C. Advanced Merge (indicator, validate, suffixes)
# Single CSV dataset hai (koi second table nahi), isliye multi-table project ke liye commented:
# ------------------------------------------------------------
# group_lookup = pd.DataFrame({
#     "race_ethnicity": ["group a", "group b", "group c", "group f"],
#     "Scholarship": ["Yes", "Yes", "No", "Yes"],
# })
# merged_track = pd.merge(df, group_lookup, on="race_ethnicity", how="outer", indicator=True)
#
# valid_lookup = pd.DataFrame({
#     "race_ethnicity": ["group a", "group b", "group c", "group d", "group e"],
#     "Region": ["North", "South", "East", "West", "Central"],
# })
# merged_valid = pd.merge(df, valid_lookup, on="race_ethnicity", how="left", validate="many_to_one")
#
# group_avg = df.groupby("race_ethnicity", as_index=False)["math_score"].mean()
# merged_suffix = pd.merge(df, group_avg, on="race_ethnicity", suffixes=("_Student", "_GroupAvg"))


# ------------------------------------------------------------
# D. Duplicate Key Detection (Neeche Section E.3 mein duplicated().sum() already check ho raha hai)
# ------------------------------------------------------------
# print("\n--- D. Duplicate Detection ---")
# print("Exact duplicate rows:", df.duplicated().sum())
# print("Duplicate rows (keep=False):", df.duplicated(keep=False).sum())
# Specific ID column hone par: df.drop_duplicates(subset=["student_id"])


# ------------------------------------------------------------
# E. Data Consistency Checks (Real-World Final Audit)
# ------------------------------------------------------------
print("\n--- E. Data Consistency Checks ---")
print("1. Null values check:\n", df.isna().sum())
print("2. Index unique?:", df.index.is_unique)
print("3. Duplicate records:", df.duplicated().sum())
print("4. Rows:", df.shape[0], "| Columns:", df.shape[1])
print("5. Data types:\n", df.dtypes)


# ------------------------------------------------------------
# F. merge_asof() — Nearest Matching Merge (Time-Series ke liye)
# ------------------------------------------------------------
# StudentsPerformance.csv mein Timestamp/Time column nahi hai, isliye commented hai:
# result = pd.merge_asof(events, prices, on="Time", direction="backward")




# ============================================================
# Pandas Module 12: MultiIndex & Advanced Reshaping
# Dataset: StudentsPerformance.csv (Module 3 & 6 ke baad wale df ke saath)
# ============================================================


# ------------------------------------------------------------
# A, B & C. MultiIndex, xs(), reset_index() — Demo (Real project mein groupby(..., as_index=False) seedha flat table deta hai)
# ------------------------------------------------------------
# summary_tbl = df.groupby(["race_ethnicity", "gender"], as_index=False)[["math_score", "reading_score"]].mean()
# multi_df = summary_tbl.set_index(["race_ethnicity", "gender"])
# print(multi_df.xs("group b", level="race_ethnicity"))
# normal_df = multi_df.reset_index()


# ------------------------------------------------------------
# D. pivot() vs pivot_table()
# ------------------------------------------------------------
# Duplicate combinations ko average karna (race_ethnicity vs lunch)
pivot_m12 = df.pivot_table(
    index="race_ethnicity",
    columns="lunch",
    values="math_score",
    aggfunc="mean",
)
print("\n--- D. pivot_table() (Group vs Lunch Avg Math) ---")
print(pivot_m12)


# ------------------------------------------------------------
# E & F. stack(), unstack(), wide_to_long() — Sirf reporting/year-series reshaping ke liye (is dataset par zaroori nahi)
# ------------------------------------------------------------
# stacked = pivot_m12.stack()
# print(stacked.unstack())
#
# wide_df = df[["math_score", "reading_score", "writing_score"]].head(3).copy()
# wide_df.columns = ["score_math", "score_reading", "score_writing"]
# wide_df["student_id"] = [1, 2, 3]
# long_res = pd.wide_to_long(wide_df, stubnames="score", i="student_id", j="subject", sep="_", suffix=r"\w+").reset_index()


# ============================================================
# Pandas Module 13: Advanced Filtering (query, eval, where, mask)
# Dataset: StudentsPerformance.csv (Module 3 ke renamed columns ke saath)
# ============================================================


# ------------------------------------------------------------
# A. query() — SQL-style Fast & Clean Filtering
# ------------------------------------------------------------
# Basic query syntax variations (sirf ek dynamic @variable filter kaafi hai):
# res1 = df.query("math_score > 85")
# res2 = df.query("math_score > 85 and reading_score > 85")

# External Python variable use karna (@ lagakar)
min_score = 90
res3 = df.query("math_score > @min_score")
print("\n--- A. query() Count ---")
print(f"math_score > {min_score}:", len(res3))   # 50


# ------------------------------------------------------------
# B. eval() — Fast Expression Evaluation (New Columns Banana)
# ------------------------------------------------------------
# Avg_Score Module 5 mein already ban chuka hai, isliye duplicate Mean_Score ki zaroorat nahi:
df = df.eval("""
Total_Score = math_score + reading_score + writing_score
Math_Gap = math_score - Avg_Score
""")

print("\n--- B. eval() ---")
print(df[["math_score", "reading_score", "writing_score", "Total_Score", "Avg_Score", "Math_Gap"]].head(4))


# ------------------------------------------------------------
# C. where() — Condition True ho toh value rakho, False par replace karo
# ------------------------------------------------------------
# Bina other= ke NaN banata hai (clean ML data mein NaN add karna zaroori nahi):
# df["Passed_Math"] = df["math_score"].where(df["math_score"] >= 40)
df["Math_Pass_Only"] = df["math_score"].where(df["math_score"] >= 40, other=0)  # Fail -> 0

print("\n--- C. where() (Low-score students check) ---")
print(df[df["math_score"] < 45][["math_score", "Math_Pass_Only"]].head(6))


# ------------------------------------------------------------
# D. mask() — Valid 90-100 topper marks ko cap karna galat hoga (sirf demo ke liye commented)
# ------------------------------------------------------------
# df["Capped_Math_90"] = df["math_score"].mask(df["math_score"] > 90, other=90)






# ============================================================
# Pandas Module 14: Advanced Binning & Categorical Data
# Dataset: StudentsPerformance.csv (Module 3 & 6 ke baad wale df ke saath)
# ============================================================


# ------------------------------------------------------------
# A. pd.qcut() — Equal-Frequency Quantile Binning
# ------------------------------------------------------------
df["Math_Quartile"] = pd.qcut(
    df["math_score"],
    q=4,
    labels=["Low", "Medium", "High", "Very High"],
)
print("\n--- A. pd.qcut() (4 Quartiles) ---")
print(df["Math_Quartile"].value_counts())


# ------------------------------------------------------------
# B. Duplicate Quantiles (Math_Quartile already ban chuka hai, isliye 10 deciles zaroori nahi)
# ------------------------------------------------------------
# df["Math_Decile"] = pd.qcut(df["math_score"], q=10, duplicates="drop")
# print(df["Math_Decile"].value_counts().sort_index())


# ------------------------------------------------------------
# C. CategoricalDtype — Ordinal Hierarchy Define karna
# ------------------------------------------------------------
# Parental education mein natural order hai (Lowest -> Highest)
edu_order = [
    "some high school",
    "high school",
    "some college",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]
edu_type = pd.CategoricalDtype(categories=edu_order, ordered=True)
df["parental_education"] = df["parental_education"].astype(edu_type)
print("\n--- C. parental_education dtype ---", df["parental_education"].dtype)


# ------------------------------------------------------------
# D. Ordered Categorical Sorting (Sirf sort order verify karne ke liye — ML pipeline mein zaroori nahi)
# ------------------------------------------------------------
# print(df.sort_values("parental_education")[["parental_education", "math_score"]].head(4))
# print(df.sort_values("parental_education")[["parental_education", "math_score"]].tail(4))


# ------------------------------------------------------------
# E. .cat Accessor (Ordinal Encoding & Category Management)
# ------------------------------------------------------------
print("\n--- E. .cat Accessor ---")
print("Categories:", df["parental_education"].cat.categories.tolist())
print("Ordered?:", df["parental_education"].cat.ordered)

# Ordinal numbers (0 to 5) ML model ke liye:
df["Edu_Code"] = df["parental_education"].cat.codes
print(df[["parental_education", "Edu_Code"]].head(6))

# add / remove / rename categories — Sirf .cat practice demo (is dataset mein fixed 6 categories hain)
# edu_demo = df["parental_education"].cat.add_categories(["phd"])
# edu_demo = edu_demo.cat.remove_categories(["phd"])
# edu_short = edu_demo.cat.rename_categories({
#     "some high school": "SHS",
#     "high school": "HS",
#     "some college": "SC",
#     "associate's degree": "Assoc",
#     "bachelor's degree": "Bach",
#     "master's degree": "Mast",
# })
# print("Renamed short sample:", edu_short.head(4).tolist())


# print(df)

# ============================================================
# Pandas Module 15: Advanced Time-Series (resample, expanding, ewm)
# NOTE: StudentsPerformance.csv mein Date column nahi hai, isliye real project mein
# is dataset par Module 15 use NAHI hota (practice ke liye uncomment kar sakte ho).
# ============================================================

# # Simulated Exam_Date (sirf Time-Series syntax demo ke liye):
# ts_df = pd.DataFrame({
#     "Exam_Date": pd.date_range("2026-01-01", periods=6, freq="D"),
#     "Math_Score": df["math_score"].head(6).values,
# }).set_index("Exam_Date")
#
# # A. resample() — Monthly average math score
# monthly = ts_df.resample("ME").mean()
# print("\n--- A. resample('ME').mean() ---")
# print(monthly)
#
# # B. resample() with Aggregations
# daily_agg = ts_df.resample("D").agg({"Math_Score": ["sum", "mean", "max", "min"]})
# print("\n--- B. resample('D').agg() ---")
# print(daily_agg)
#
# # C. expanding() — Cumulative Average
# ts_df["Cumulative_Avg"] = ts_df["Math_Score"].expanding().mean()
#
# # D. ewm() — Exponentially Weighted Moving Average
# ts_df["EWMA"] = ts_df["Math_Score"].ewm(span=3, adjust=False).mean()
# print("\n--- C & D. expanding() & ewm() ---")
# print(ts_df)
#
# # F. Time-Based Filtering
# ts_reset = ts_df.reset_index()
# filtered_ts = ts_reset[ts_reset["Exam_Date"] >= "2026-01-03"]
# print("\n--- F. Time-Based Filtering (>= 2026-01-03) ---")
# print(filtered_ts)







# ============================================================
# Pandas Module 16: Advanced CSV Reading & Large Dataset Handling
# Dataset: StudentsPerformance.csv
# ============================================================


# ------------------------------------------------------------
# A, B, D, F, G, H — Duplicate CSV Reloads Commented
# Real project mein Module 1 ke ek hi pd.read_csv() mein na_values, on_bad_lines, encoding laga dete hain:
# ------------------------------------------------------------
# df_cols = pd.read_csv("StudentsPerformance.csv", usecols=["gender", "math score", "reading score", "writing score"])
# df_typed = pd.read_csv("StudentsPerformance.csv", dtype={"gender": "category", "math score": "int16"})
# df_sample = pd.read_csv("StudentsPerformance.csv", nrows=100)  # 1000 rows ki file par zaroori nahi

# C. parse_dates — Date column nahi hai
# df_dates = pd.read_csv("StudentsPerformance.csv", parse_dates=["Exam_Date"])

# E. chunksize — File sirf ~103 KB hai, chunks zaroori nahi
# for chunk in pd.read_csv("StudentsPerformance.csv", chunksize=250):
#     pass












# ============================================================
# Pandas Module 17: Performance Optimization
# Dataset: StudentsPerformance.csv (Module 3–13 ke baad wale df ke saath)
# ============================================================


# ------------------------------------------------------------
# A, B & C. Memory Usage, Category & Downcasting
# 1000 rows (~150 KB) par RAM optimization zaroori nahi (sirf 100 MB+ bade datasets par lagate hain):
# ------------------------------------------------------------
# perf_df = df.copy()
# for col in ["gender", "race_ethnicity", "lunch", "test_prep"]:
#     perf_df[col] = perf_df[col].astype("category")
# perf_df["math_score"] = pd.to_numeric(perf_df["math_score"], downcast="integer")
# perf_df["Avg_Score"] = perf_df["Avg_Score"].astype("float32")


# ------------------------------------------------------------
# D. Vectorized Operations — Marks double (* 2) karna sirf syntax demo tha (real project mein zaroori nahi)
# ------------------------------------------------------------
# df["Math_Double"] = df["math_score"] * 2


# ------------------------------------------------------------
# E. assign() — Clean Method Chaining se Useful Features Banana (Real-World Standard)
# ------------------------------------------------------------
df = df.assign(
    RW_Total=df["reading_score"] + df["writing_score"],
    RW_Avg=(df["reading_score"] + df["writing_score"]) / 2,
)
print("\n--- E. assign() (Vectorized Language Features) ---")
print(df[["reading_score", "writing_score", "RW_Total", "RW_Avg"]].head(3))


# ------------------------------------------------------------
# F. pipe() — Duplicate removal Module 3 mein already ho chuka hai (sirf modular pipeline demo ke liye commented)
# ------------------------------------------------------------
# def remove_duplicates(data):
#     return data.drop_duplicates()
# def clean_lunch(data):
#     data = data.copy()
#     data["lunch"] = data["lunch"].str.strip().str.lower()
#     return data
# piped_df = df.pipe(remove_duplicates).pipe(clean_lunch)




# ============================================================
# Pandas Module 18: Data Quality & Advanced Data Validation
# Dataset: StudentsPerformance.csv (Module 3–17 ke baad wale df ke saath)
# ============================================================


# ------------------------------------------------------------
# A & B. Range / Multiple Conditions Validation (Neeche Section F ke assert() mein already cover hai)
# ------------------------------------------------------------
# invalid_math = df[(df["math_score"] < 0) | (df["math_score"] > 100)]
# valid_df = df[
#     (df["math_score"] >= 0) & (df["math_score"] <= 100) &
#     (df["reading_score"] >= 0) & (df["reading_score"] <= 100) &
#     (df["writing_score"] >= 0) & (df["writing_score"] <= 100)
# ]


# ------------------------------------------------------------
# C. String Validation — Extra column 'Valid_Group' add karne ki zaroorat nahi (seedha assert mein check)
# ------------------------------------------------------------
# df["Valid_Group"] = df["race_ethnicity"].str.contains(r"^group [a-e]$", na=False, regex=True)


# ------------------------------------------------------------
# D. Unique Value Validation — 'gender' categorical hai (unique nahi hota); index neeche asserted hai
# ------------------------------------------------------------
# print("--- D. Index Unique?:", df.index.is_unique)
# print("Gender Unique?:", df["gender"].is_unique)


# ------------------------------------------------------------
# E. Column Validation (Zaroori columns missing toh nahi?)
# ------------------------------------------------------------
required_columns = [
    "gender",
    "race_ethnicity",
    "parental_education",
    "lunch",
    "test_prep",
    "math_score",
    "reading_score",
    "writing_score",
]
missing_columns = set(required_columns) - set(df.columns)
print("\n--- E. Missing Required Columns:", missing_columns)   # set()


# ------------------------------------------------------------
# F. DataFrame Assertions (Production Gatekeeper Checks)
# ------------------------------------------------------------
assert len(missing_columns) == 0, f"Missing columns: {missing_columns}"
assert df[["math_score", "reading_score", "writing_score"]].notna().all().all()
assert df["math_score"].between(0, 100).all()
assert df["reading_score"].between(0, 100).all()
assert df["writing_score"].between(0, 100).all()
assert df["race_ethnicity"].str.contains(r"^group [a-e]$", na=False, regex=True).all()
assert df.index.is_unique
print("--- F. All Data Quality Assertions Passed! ---")


# ============================================================
# FINAL STEP: 100% Complete Pandas (Correlation, Leakage-Free ML Export & Save)
# ============================================================

# 1. Numerical Correlation Matrix (.corr) — Kaunse features scores se zyada connected hain
corr_cols = ["math_score", "reading_score", "writing_score", "Edu_Code", "Prep_Code", "Has_Degree"]
print("\n--- Final Correlation Matrix (.corr) ---")
print(df[corr_cols].corr().round(2))

# 2. Leakage-Free ML-Ready DataFrame (Sirf clean input features + scores, koi target-derived column nahi)
ml_base = df[[
    "gender",
    "race_ethnicity",
    "Edu_Code",
    "lunch",
    "Prep_Code",
    "Has_Degree",
    "reading_score",
    "writing_score",
    "math_score",
]]

final_ml_df = pd.get_dummies(
    ml_base,
    columns=["gender", "race_ethnicity", "lunch"],
    drop_first=True,
    dtype=int,
)

# Final ML Gatekeeper Assertions
assert final_ml_df.isna().sum().sum() == 0, "ML DataFrame mein NaN nahi hona chahiye!"
assert len(final_ml_df.select_dtypes(exclude="number").columns) == 0, "Sab columns numeric hone chahiye!"

# Final Features (X) aur Target (y) — Example target: math_score
X_final = final_ml_df.drop(columns=["math_score"])
y_final = final_ml_df["math_score"]

print("\n--- Final 100% ML-Ready Summary ---")
print("EDA df shape:", df.shape)
print("ML DataFrame shape:", final_ml_df.shape)
print("X_final shape:", X_final.shape, "| y_final shape:", y_final.shape)
print("ML Columns:", final_ml_df.columns.tolist())

# 3. Cleaned EDA aur ML-Ready CSV files save karna (index=False zaroori hai)
df.to_csv("pandas/cleaned_students_eda.csv", index=False)
final_ml_df.to_csv("pandas/students_ml_ready.csv", index=False)
print("\nSaved: pandas/cleaned_students_eda.csv & pandas/students_ml_ready.csv")

# ==============================================================================
# AUTOMATED DATA-QUALITY, VALIDATION & REPRODUCIBLE PREPROCESSING PIPELINE
# ==============================================================================
print("\n" + "=" * 70)
print("DATA QUALITY, VALIDATION & REPRODUCIBLE PIPELINE CHECKS")
print("=" * 70)

# 1. Automated Data-Quality Testing
required_cols = {"gender", "race_ethnicity", "lunch", "reading_score", "writing_score", "math_score"}
assert required_cols.issubset(df.columns), f"Missing columns: {required_cols - set(df.columns)}"
assert len(df) > 0, "Dataset empty hai!"
assert final_ml_df.isna().sum().sum() == 0, "final_ml_df me NaN nahi hona chahiye!"
assert len(final_ml_df.select_dtypes(exclude="number").columns) == 0, "Sab ML columns numeric hone chahiye!"
print("1. Automated data-quality checks passed.")

# 2. Score Range Validation (0–100)
for sc_col in ["math_score", "reading_score", "writing_score"]:
    assert df[sc_col].between(0, 100).all(), f"{sc_col} me 0-100 ke bahar value mili!"
print("2. Score range validation (0-100) passed.")

# 3. Reproducible Preprocessing Pipeline + Unseen-Category & Missing-Value Handling
def fit_pandas_preprocessor(train_df: pd.DataFrame) -> dict:
    num_cols = ["reading_score", "writing_score"]
    cat_cols = ["gender", "race_ethnicity", "lunch"]
    medians = train_df[num_cols].median().to_dict()
    modes = {c: train_df[c].mode().iloc[0] for c in cat_cols}
    known_cats = {c: sorted(train_df[c].dropna().unique().tolist()) for c in cat_cols}
    train_dummies = pd.get_dummies(train_df[cat_cols], columns=cat_cols, drop_first=True, dtype=int)
    feature_cols = num_cols + train_dummies.columns.tolist()
    return {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "medians": medians,
        "modes": modes,
        "known_cats": known_cats,
        "feature_cols": feature_cols,
    }


def transform_pandas_preprocessor(raw_df: pd.DataFrame, state: dict) -> pd.DataFrame:
    out = raw_df[state["num_cols"] + state["cat_cols"]].copy()
    for c in state["num_cols"]:
        out[c] = out[c].fillna(state["medians"][c]).clip(0, 100)
    for c in state["cat_cols"]:
        # Unseen categories ko train mode se replace karke consistent rakhna
        out[c] = out[c].where(out[c].isin(state["known_cats"][c]), state["modes"][c])
        out[c] = out[c].fillna(state["modes"][c])
    dummies = pd.get_dummies(out[state["cat_cols"]], columns=state["cat_cols"], drop_first=True, dtype=int)
    combined = pd.concat([out[state["num_cols"]], dummies], axis=1)
    return combined.reindex(columns=state["feature_cols"], fill_value=0)


prep_state = fit_pandas_preprocessor(df)
repro_run_1 = transform_pandas_preprocessor(df, prep_state)
repro_run_2 = transform_pandas_preprocessor(df, prep_state)
pd.testing.assert_frame_equal(repro_run_1, repro_run_2)
print("3. Reproducible preprocessing pipeline check passed.")

# 4. Separate Test Dataset: Unseen Category + Missing-Value Imputation Testing
sep_test_df = pd.DataFrame([
    {"gender": "female", "race_ethnicity": "group Z_UNSEEN", "lunch": "standard", "reading_score": 85.0, "writing_score": None},
    {"gender": None, "race_ethnicity": "group B", "lunch": None, "reading_score": None, "writing_score": 70.0},
])
sep_test_out = transform_pandas_preprocessor(sep_test_df, prep_state)
assert sep_test_out.shape == (2, len(prep_state["feature_cols"]))
assert sep_test_out.isna().sum().sum() == 0, "Separate test imputation failed!"
assert list(sep_test_out.columns) == prep_state["feature_cols"], "Column alignment mismatch!"
print("4. Category consistency, unseen-category & separate test imputation checks passed.")