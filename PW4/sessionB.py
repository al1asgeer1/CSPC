import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA

pd.set_option("display.width", 200)

wine = load_wine(as_frame=True)
X = wine.data                 # 178 x 13
cultivar = wine.target        # 0/1/2, B6-ya qədər toxunmayın

print("=== B1 ===")
print(wine.DESCR)
print(X.shape)
desc = X.describe().T[["mean", "std", "min", "max"]]
print(desc.round(2))
print("\nLargest std:\n", desc["std"].sort_values(ascending=False).head(3).round(2))
print("Smallest std:\n", desc["std"].sort_values().head(3).round(3))

print("\n=== B2 ===")
pca_raw = PCA()
pca_raw.fit(X)
print("explained variance ratio:", pca_raw.explained_variance_ratio_[:5].round(4))
print(f"PC1 explains {pca_raw.explained_variance_ratio_[0]:.3f}")

loadings = pd.Series(pca_raw.components_[0], index=X.columns)
print("\nPC1 loadings (sorted by |weight|):")
print(loadings.reindex(loadings.abs().sort_values(ascending=False).index).round(4))

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("\n=== B3 ===")
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("check mean:", Z.mean(axis=0).round(6)[:3], " std:", Z.std(axis=0).round(6)[:3])

pca = PCA()
pca.fit(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
for i, (e, c) in enumerate(zip(evr, cum), 1):
    print(f"PC{i:2d}: ratio = {e:.3f}   cumulative = {c:.3f}")
n90 = int(np.argmax(cum >= 0.9)) + 1
print("components for 90% variance:", n90)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, 14), evr, label="per component")
ax.plot(range(1, 14), cum, "o-", color="red", label="cumulative")
ax.axhline(0.9, color="gray", linestyle="--", label="0.9")
ax.set_xlabel("component")
ax.set_ylabel("explained variance ratio")
ax.legend()
plt.tight_layout()
plt.savefig("scree.png", dpi=150)
plt.close()

load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("\nPC1 loadings (sorted):")
print(load["PC1"].sort_values().round(3).to_string())
print("\nPC2 loadings (sorted):")
print(load["PC2"].sort_values().round(3).to_string())

scores = pca.transform(Z)
plt.figure(figsize=(6, 5))
plt.scatter(scores[:, 0], scores[:, 1], alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wines on PC1-PC2 (scaled)")
plt.tight_layout()
plt.savefig("pca_scatter.png", dpi=150)
plt.close()

print("\n=== B4 ===")

print("k=3, n_init=1:")
for rs in range(8):
    km1 = KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=rs).fit(Z)
    print(f"  random_state={rs}: inertia = {km1.inertia_:.2f}")

ks = range(1, 11)
inertias = []
for k in ks:
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300,
                  random_state=0).fit(Z)
    inertias.append(km_k.inertia_)
    print(f"k={k:2d}  inertia = {km_k.inertia_:.2f}")

plt.figure(figsize=(6, 4))
plt.plot(list(ks), inertias, "o-")
plt.xlabel("k")
plt.ylabel("inertia")
plt.title("Elbow plot")
plt.tight_layout()
plt.savefig("elbow.png", dpi=150)
plt.close()

print("\n=== B5 ===")
K_CLUSTERS = 3   
km = KMeans(n_clusters=K_CLUSTERS, init="k-means++", n_init=10, max_iter=300,
            random_state=0).fit(Z)
print("cluster sizes:", np.bincount(km.labels_))

centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_),
                       columns=X.columns)
print("\nCentres in real units:")
print(centres.round(2).T.to_string())

plt.figure(figsize=(6, 5))
sc = plt.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", alpha=0.8)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"PC1-PC2 coloured by K-Means cluster (k={K_CLUSTERS})")
plt.colorbar(sc, label="cluster")
plt.tight_layout()
plt.savefig("pca_clusters.png", dpi=150)
plt.close()

import os

print("\n=== B6 ===")

def agreement(labels):
    table = pd.crosstab(cultivar, labels)
    return table, table.max(axis=0).sum() / len(cultivar)

km_s = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(Z)
tab_s, agr_s = agreement(km_s.labels_)

km_r = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(X)
tab_r, agr_r = agreement(km_r.labels_)

km_p = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(scores[:, :2])
tab_p, agr_p = agreement(km_p.labels_)

for name, tab, agr in [("scaled", tab_s, agr_s), ("raw", tab_r, agr_r), ("PC1-PC2", tab_p, agr_p)]:
    print(f"\n{name}: agreement = {agr:.3f}")
    print(tab)

agree_df = pd.DataFrame({
    "version": ["K-Means on scaled data", "K-Means on raw data", "K-Means on PC1-PC2"],
    "agreement": [agr_s, agr_r, agr_p],
}).round(3)
print("\n", agree_df.to_string(index=False))

os.makedirs("results", exist_ok=True)
agree_df.to_csv("results/B_agreement.csv", index=False)
print("saved results/B_agreement.csv")