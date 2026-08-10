cat > analysis.py <<'PY'
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATASET
# ==========================================

DATA_PATH = "data/studengtdata.csv"

df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 60)
print("STUDENT PERFORMANCE DATASET")
print("=" * 60)

# Create folder for visualization outputs
os.makedirs("plots", exist_ok=True)

# ==========================================
# 2. BASIC INFORMATION
# ==========================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# 3. DATA TYPES
# ==========================================

print("\nData Types:")
print(df.dtypes)

# ==========================================
# 4. MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# 5. DUPLICATE VALUES
# ==========================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ==========================================
# 6. STATISTICAL SUMMARY
# ==========================================

print("\nStatistical Summary:")
print(df.describe())

# ==========================================
# 7. TARGET VARIABLE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="G3",
    bins=20,
    kde=True
)

plt.title("Distribution of Final Student Grades (G3)")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig("plots/grade_distribution.png", dpi=300)
plt.close()

# ==========================================
# 8. STUDY TIME VS FINAL GRADE
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="studytime",
    y="G3"
)

plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Final Grade (G3)")

plt.tight_layout()
plt.savefig("plots/studytime_vs_grade.png", dpi=300)
plt.close()

# ==========================================
# 9. ABSENCES VS FINAL GRADE
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="absences",
    y="G3"
)

plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade (G3)")

plt.tight_layout()
plt.savefig("plots/absences_vs_grade.png", dpi=300)
plt.close()

# ==========================================
# 10. G1 VS FINAL GRADE
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="G1",
    y="G3"
)

plt.title("First Period Grade vs Final Grade")
plt.xlabel("G1")
plt.ylabel("G3")

plt.tight_layout()
plt.savefig("plots/G1_vs_G3.png", dpi=300)
plt.close()

# ==========================================
# 11. G2 VS FINAL GRADE
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="G2",
    y="G3"
)

plt.title("Second Period Grade vs Final Grade")
plt.xlabel("G2")
plt.ylabel("G3")

plt.tight_layout()
plt.savefig("plots/G2_vs_G3.png", dpi=300)
plt.close()

# ==========================================
# 12. CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include=["int64", "float64"])

correlation = numeric_df.corr()

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Correlation Between Numerical Features")

plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png", dpi=300)
plt.close()

# ==========================================
# 13. CORRELATION WITH TARGET
# ==========================================

print("\nCorrelation with Final Grade (G3):")

target_correlation = correlation["G3"].sort_values(
    ascending=False
)

print(target_correlation)

print("\nAnalysis completed successfully!")
print("Visualization files saved in the 'plots' folder.")

PY