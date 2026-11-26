import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Task 1
df = pd.read_csv("heart.csv")
print("Shape:", df.shape)
print(df.head())

cols = ["age", "chol", "trestbps", "thalach"]
data = df[cols]
print(data.describe())

#Task 2
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, c in zip(axes.ravel(), cols):
    ax.hist(df[c], bins=20, edgecolor="black")
    ax.set_title(c)
    ax.set_xlabel(c)
    ax.set_ylabel("count")
plt.tight_layout()
plt.savefig("distribution.png", dpi=150)
plt.close()

#Task 3
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, c in zip(axes.ravel(), cols):
    stats.probplot(df[c], dist="norm", plot=ax)
    ax.set_title(f"Q-Q plot: {c}")
plt.tight_layout()
plt.savefig("qqplots.png", dpi=150)
plt.close()

for c in cols:
    x = df[c]
    skew = stats.skew(x)
    kurt = stats.kurtosis(x)
    stat, p = stats.shapiro(x)
    print(f"{c:9s} skew = {skew:6.2f} kurtosis = {kurt:6.2f} Shapiro p = {p:.4f}")