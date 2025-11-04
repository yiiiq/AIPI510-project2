import pandas as pd
import statsmodels.formula.api as smf
import numpy as np
from scipy import stats

def cohen_d(group1, group2):
    """Compute Cohen's d for two independent samples (pooled std)."""
    n1, n2 = len(group1), len(group2)
    s1, s2 = group1.std(ddof=1), group2.std(ddof=1)
    pooled_sd = np.sqrt(((n1 - 1)*s1**2 + (n2 - 1)*s2**2) / (n1 + n2 - 2))
    return (group1.mean() - group2.mean()) / pooled_sd


# Load & Combine Datasets
mat = pd.read_csv("data/student-mat.csv", sep=";")
por = pd.read_csv("data/student-por.csv", sep=";")

mat["course"] = "Math"
por["course"] = "Portuguese"

df = pd.concat([mat, por], ignore_index=True)
df = df.dropna(subset=["paid", "G2", "G3"])

# Convert paid to binary (1 = yes, 0 = no)
df["paid_binary"] = df["paid"].map({"yes": 1, "no": 0})

print(f"Combined dataset shape: {df.shape}")
print(df[["paid_binary", "G2", "G3"]].head())

# Descriptive Statistics
desc = df.groupby("paid_binary")["G3"].describe()
print("\nDescriptive Statistics (G3 by paid class):\n", desc)

# Independent Samples t-test
paid = df[df["paid_binary"] == 1]["G3"]
unpaid = df[df["paid_binary"] == 0]["G3"]
t_stat, p_val = stats.ttest_ind(paid, unpaid, equal_var=False)
d = cohen_d(paid, unpaid)
print(f"\nT-test (Welch) G3: t = {t_stat:.3f}, p = {p_val:.4f}")
print(f"Cohen's d (paid - unpaid) = {d:.3f}")
with open( "results/t_test_results.txt", "w") as f:
    f.write(f"T-test (Welch) for G3 by paid_binary\n")
    f.write(f"t = {t_stat:.6f}, p = {p_val:.6f}\n")
    f.write(f"Cohen's d = {d:.6f}\n")

# Regression Model (controls for G2)
model = smf.ols("G3 ~ paid_binary + G1 + G2 + studytime + absences", data=df).fit(cov_type="HC3")
print("\nRegression Summary:\n", model.summary())

# Save coefficients and confidence intervals
coef_df = model.params.rename("coef").to_frame()
coef_df["std_err"] = model.bse
coef_df["pvalue"] = model.pvalues
coef_df[["ci_lower", "ci_upper"]] = model.conf_int()
coef_df.to_csv("results/regression_coefs.csv")

# assumption checks
shapiro_stat, shapiro_p = stats.shapiro(model.resid)
print(f"\nShapiro-Wilk test on residuals: W = {shapiro_stat:.4f}, p = {shapiro_p:.6f}")
with open("results/assumption_checks.txt", "w") as f:
    f.write("Assumption checks\n")
    f.write(f"Shapiro-Wilk W = {shapiro_stat:.6f}, p = {shapiro_p:.6f}\n")

# Save key outputs
desc.to_csv("results/descriptive_stats.csv")
with open("results/regression_summary.txt", "w") as f:
    f.write(model.summary().as_text())

print("\nAnalysis complete. Results saved in /results folder.")
