# Retry plotting code to generate visualizations for the Student Performance dataset.
import pandas as pd, numpy as np, os, matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

# Attempt to locate combined CSV created earlier; fallback to separate files
csv_path = "data/student_combined.csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
else:
    mat_path = "data/student-mat.csv"
    por_path = "data/student-por.csv"
    if os.path.exists(mat_path) and os.path.exists(por_path):
        mat = pd.read_csv(mat_path, sep=';')
        por = pd.read_csv(por_path, sep=';')
        mat["course"]="Math"
        por["course"]="Portuguese"
        df = pd.concat([mat, por], ignore_index=True)
    else:
        raise FileNotFoundError("Required data files not found in /mnt/data")

# Prepare
df = df.dropna(subset=["paid", "G2", "G3"])
df["paid_binary"] = df["paid"].map({"yes":1,"no":0})

out_dir = Path("results")
out_dir.mkdir(exist_ok=True)

# 1. Boxplot G3 by paid
fig, ax = plt.subplots(figsize=(5,4))
groups = [df[df.paid_binary==0]["G3"], df[df.paid_binary==1]["G3"]]
ax.boxplot(groups, labels=["Not Paid","Paid"])
ax.set_title("Final Grade (G3) by Paid Extra Classes")
ax.set_ylabel("Final Grade (G3)")
plt.tight_layout()
boxpath = out_dir / "boxplot_g3_by_paid.png"
fig.savefig(boxpath)
plt.close(fig)

# 2. Scatter G2 vs G3 with regression line
fig, ax = plt.subplots(figsize=(6,5))
ax.scatter(df["G2"], df["G3"], s=10)
m, b = np.polyfit(df["G2"], df["G3"], 1)
xvals = np.array([df["G2"].min(), df["G2"].max()])
ax.plot(xvals, m*xvals + b)
ax.set_xlabel("Midterm Grade (G2)")
ax.set_ylabel("Final Grade (G3)")
ax.set_title("G2 vs G3 (with fitted line)")
plt.tight_layout()
scatterpath = out_dir / "scatter_g2_g3.png"
fig.savefig(scatterpath)
plt.close(fig)

# 3. Histogram of G3 (combined)
fig, ax = plt.subplots(figsize=(6,4))
ax.hist(df["G3"], bins=15)
ax.set_xlabel("Final Grade (G3)")
ax.set_ylabel("Count")
ax.set_title("Distribution of Final Grades (G3)")
plt.tight_layout()
histpath = out_dir / "hist_g3.png"
fig.savefig(histpath)
plt.close(fig)

# 4. Grouped bar chart: mean G3 by course and paid status
grouped = df.groupby(["course","paid_binary"])["G3"].agg(["mean","count","std"]).reset_index()
pivot_mean = grouped.pivot(index="course", columns="paid_binary", values="mean")
pivot_std = grouped.pivot(index="course", columns="paid_binary", values="std")

fig, ax = plt.subplots(figsize=(6,4))
ind = np.arange(len(pivot_mean.index))
width = 0.35
# If a group is missing (e.g., no paid in a course), fill with zeros to avoid errors
mean0 = pivot_mean.get(0, pd.Series([0]*len(ind), index=pivot_mean.index))
mean1 = pivot_mean.get(1, pd.Series([0]*len(ind), index=pivot_mean.index))
std0 = pivot_std.get(0, pd.Series([0]*len(ind), index=pivot_mean.index))
std1 = pivot_std.get(1, pd.Series([0]*len(ind), index=pivot_mean.index))

ax.bar(ind - width/2, mean0, width, yerr=std0, capsize=5)
ax.bar(ind + width/2, mean1, width, yerr=std1, capsize=5)
ax.set_xticks(ind)
ax.set_xticklabels(pivot_mean.index)
ax.set_ylabel("Mean Final Grade (G3)")
ax.set_title("Mean Final Grade by Course and Paid Status")
ax.legend(["Not Paid","Paid"])
plt.tight_layout()
barpath = out_dir / "bar_mean_g3_by_course_paid.png"
fig.savefig(barpath)
plt.close(fig)

[ str(p) for p in [boxpath, scatterpath, histpath, barpath] ]

