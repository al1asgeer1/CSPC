import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

heart = pd.read_csv("heart.csv")
chem = pd.read_csv("chemicals_cancer.csv")

# ================= Task 4: is the effect real? =================
dis = heart.loc[heart["target"] == 1, "thalach"]
hea = heart.loc[heart["target"] == 0, "thalach"]
print("=== Task 4 ===")
print(f"disease: n={len(dis)}, mean={dis.mean():.2f}")
print(f"healthy: n={len(hea)}, mean={hea.mean():.2f}")

# Session 1-də thalach normal çıxmadı -> Mann-Whitney U (rank əsaslı test)
u, p_u = stats.mannwhitneyu(dis, hea, alternative="two-sided")
rbc = 2 * u / (len(dis) * len(hea)) - 1      # rank-biserial effekt ölçüsü
print(f"Mann-Whitney U={u:.1f}, p={p_u:.2e}, rank-biserial={rbc:.2f}")

# çarpaz yoxlama: Welch t-test (böyük n-də CLT səbəbindən də nəticə verməlidir)
t, p_t = stats.ttest_ind(dis, hea, equal_var=False)
print(f"Welch t-test: t={t:.2f}, p={p_t:.2e}")

# qeyri-müəyyənlik: orta ± 95% etibar intervalı
def mean_ci(x):
    h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
    return x.mean(), h

fig, ax = plt.subplots(figsize=(5, 5))
for i, (name, grp) in enumerate([("healthy", hea), ("disease", dis)]):
    m, h = mean_ci(grp)
    print(f"{name}: mean={m:.2f}, 95% CI=[{m-h:.2f}, {m+h:.2f}]")
    ax.scatter(np.random.normal(i, 0.05, len(grp)), grp, alpha=0.25, s=12)
    ax.errorbar(i, m, yerr=h, fmt="o", color="black", capsize=8, markersize=8)
ax.set_xticks([0, 1])
ax.set_xticklabels(["healthy (0)", "disease (1)"])
ax.set_ylabel("thalach (max heart rate)")
ax.set_title("Mean thalach with 95% CI")
plt.tight_layout()
plt.savefig("task4_thalach_groups.png", dpi=150)
plt.close()

# ================= Task 5: age vs thalach =================
print("\n=== Task 5 ===")
r, p_r = stats.pearsonr(heart["age"], heart["thalach"])
rho, p_rho = stats.spearmanr(heart["age"], heart["thalach"])
print(f"Pearson r={r:.2f} (p={p_r:.2e}), Spearman rho={rho:.2f} (p={p_rho:.2e})")

slope, intercept = np.polyfit(heart["age"], heart["thalach"], 1)
xs = np.linspace(heart["age"].min(), heart["age"].max(), 100)
plt.figure(figsize=(6, 5))
plt.scatter(heart["age"], heart["thalach"], alpha=0.5)
plt.plot(xs, slope * xs + intercept, "r-")
plt.xlabel("age")
plt.ylabel("thalach")
plt.title(f"age vs thalach (Spearman rho = {rho:.2f})")
plt.tight_layout()
plt.savefig("task5_age_thalach.png", dpi=150)
plt.close()

# ================= Task 6: naive analysis =================
print("\n=== Task 6 ===")
for c in ["benzene", "cadmium"]:
    r, p = stats.pearsonr(chem[c], chem["malignancy"])
    rho, _ = stats.spearmanr(chem[c], chem["malignancy"])
    print(f"{c:8s} vs malignancy: Pearson r={r:.2f} (p={p:.1e}), Spearman rho={rho:.2f}")

# ================= Task 7: confounding =================
print("\n=== Task 7 ===")
print("Chemicals vs pollution_index:")
for c in ["benzene", "cadmium"]:
    print(f"  {c}: r={chem[c].corr(chem['pollution_index']):.2f}")
print("malignancy vs pollution_index and age:")
print(f"  pollution_index: r={chem['malignancy'].corr(chem['pollution_index']):.2f}")
print(f"  age: r={chem['malignancy'].corr(chem['age']):.2f}")

# (a) pollution_index-i məhdudlaşdır
sub = chem[(chem["pollution_index"] > 40) & (chem["pollution_index"] < 60)]
print(f"\nRestricted to 40 < pollution_index < 60: n={len(sub)}")
for c in ["benzene", "cadmium"]:
    r, p = stats.pearsonr(sub[c], sub["malignancy"])
    print(f"  {c:8s}: r={r:.2f} (p={p:.2e})")

# (b) qismən korrelyasiya: pollution_index və age təsiri çıxarılır
def residuals(y, controls):
    X = np.column_stack([np.ones(len(y))] + [chem[c] for c in controls])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta

print("\nPartial correlation (controlling pollution_index and age):")
ctrl = ["pollution_index", "age"]
res_m = residuals(chem["malignancy"].values, ctrl)
for c in ["benzene", "cadmium"]:
    res_c = residuals(chem[c].values, ctrl)
    r, p = stats.pearsonr(res_c, res_m)
    print(f"  {c:8s}: partial r={r:.2f} (p={p:.2e})")

# ================= Bonus: how unpredictable is a category? =================
print("\n=== Bonus ===")
for col in ["target", "sex"]:
    props = heart[col].value_counts(normalize=True)
    entropy = -(props * np.log2(props)).sum()
    print(f"{col}: proportions\n{props.round(3).to_string()}")
    print(f"  majority-guess accuracy = {props.max():.3f}, "
          f"entropy = {entropy:.3f} bits (max = {np.log2(len(props)):.2f})")