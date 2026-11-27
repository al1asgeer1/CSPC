import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/concrete.csv")

print("duplicates:", df.duplicated().sum())
print("missing per column:")
print(df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="strength")
y = df["strength"]
print("after cleaning:", X.shape, y.shape)

pd.set_option("display.width", 200)
print(df.describe())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(df["cement"], df["strength"], alpha=0.5)
axes[0].set_xlabel("cement (kg/m3)")
axes[0].set_ylabel("strength (MPa)")
axes[0].set_title("strength vs cement")
axes[1].scatter(df["age"], df["strength"], alpha=0.5)
axes[1].set_xlabel("age (days)")
axes[1].set_ylabel("strength (MPa)")
axes[1].set_title("strength vs age")
plt.tight_layout()
plt.savefig("strength_scatter.png", dpi=150)
plt.close()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("\n=== A3 ===")
print("train:", X_train.shape, y_train.shape)
print("test: ", X_test.shape, y_test.shape)

print("\n=== A4 ===")
lr = LinearRegression(fit_intercept=True)
lr.fit(X_train, y_train)

pred_train = lr.predict(X_train)
pred_test = lr.predict(X_test)

terms = " ".join(f"{c:+.4f}*{n}" for c, n in zip(lr.coef_, X.columns))
print(f"strength = {lr.intercept_:.4f} {terms}")
for n, c in zip(X.columns, lr.coef_):
    print(f"  {n:13s} {c:+.4f}")

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))

n, p = X_train.shape
r2_train = r2_score(y_train, pred_train)
r2_adj = 1 - (1 - r2_train) * (n - 1) / (n - p - 1)

print(f"train RMSE = {rmse(y_train, pred_train):.3f}")
print(f"test  RMSE = {rmse(y_test, pred_test):.3f}")
print(f"test  MAE  = {mean_absolute_error(y_test, pred_test):.3f}")
print(f"train R2   = {r2_train:.3f}")
print(f"train adj R2 = {r2_adj:.3f}")
print(f"test  R2   = {r2_score(y_test, pred_test):.3f}")

resid = y_test - pred_test
plt.figure(figsize=(6, 4))
plt.scatter(pred_test, resid, alpha=0.6)
plt.axhline(0, color="red")
plt.xscale("log")
plt.xlabel("predicted strength (MPa, log scale)")
plt.ylabel("residual (true - predicted, MPa)")
plt.title("Linear regression: residuals on test set")
plt.tight_layout()
plt.savefig("residuals_linear.png", dpi=150)
plt.close()


from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

print("\n=== A5 ===")
rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(
        PolynomialFeatures(degree=d, include_bias=False),
        StandardScaler(),
        LinearRegression())
    poly.fit(X_train, y_train)

    p_feat = poly[0].n_output_features_
    pr_train = poly.predict(X_train)
    pr_test = poly.predict(X_test)

    n = X_train.shape[0]
    r2_tr = r2_score(y_train, pr_train)
    r2_adj_tr = 1 - (1 - r2_tr) * (n - 1) / (n - p_feat - 1)

    rows.append({
        "degree": d,
        "p (features)": p_feat,
        "train RMSE": rmse(y_train, pr_train),
        "test RMSE": rmse(y_test, pr_test),
        "train R2": r2_tr,
        "train adj R2": r2_adj_tr,
        "test R2": r2_score(y_test, pr_test),
    })

res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
print("n training rows:", X_train.shape[0])

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

print("\n=== A6 ===")
y_class = (df["strength"] >= 40).astype(int)   # 1 = reaches 40 MPa
print(y_class.value_counts(normalize=True).round(3))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class)


Ks = [1, 3, 5, 7, 15, 25, 51, 101]
knn_rows = []
for K in Ks:
    scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    raw = KNeighborsClassifier(n_neighbors=K)
    scaled.fit(Xc_train, c_train)
    raw.fit(Xc_train, c_train)
    knn_rows.append({
        "K": K,
        "train acc (scaled)": scaled.score(Xc_train, c_train),
        "test acc (scaled)": scaled.score(Xc_test, c_test),
        "test acc (no scaler)": raw.score(Xc_test, c_test),
    })
knn_df = pd.DataFrame(knn_rows).round(3)
print(knn_df.to_string(index=False))

plt.figure(figsize=(6, 4))
plt.plot(knn_df["K"], knn_df["train acc (scaled)"], "o-", label="train (scaled)")
plt.plot(knn_df["K"], knn_df["test acc (scaled)"], "o-", label="test (scaled)")
plt.plot(knn_df["K"], knn_df["test acc (no scaler)"], "o--", label="test (no scaler)")
plt.xscale("log")
plt.xlabel("K (log scale)")
plt.ylabel("accuracy")
plt.title("KNN: accuracy vs K")
plt.legend()
plt.tight_layout()
plt.savefig("knn_sweep.png", dpi=150)
plt.close()


K_CHOSEN = 5  
accs = []
for seed in [0, 1, 2, 3, 4]:
    a_tr, a_te, b_tr, b_te = train_test_split(
        X, y_class, test_size=0.2, random_state=seed, stratify=y_class)
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN))
    m.fit(a_tr, b_tr)
    accs.append(m.score(a_te, b_te))
print(f"\nK = {K_CHOSEN}, test accuracy on 5 splits:", np.round(accs, 3))
print(f"mean = {np.mean(accs):.3f}, std = {np.std(accs):.3f}, "
      f"range = {max(accs) - min(accs):.3f}")


depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_rows = []
for d in depths:
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=d,
                                  min_samples_leaf=1, random_state=0)
    tree.fit(Xc_train, c_train)
    tree_rows.append({
        "max_depth": "None" if d is None else d,
        "leaves": tree.get_n_leaves(),
        "actual depth": tree.get_depth(),
        "train acc": tree.score(Xc_train, c_train),
        "test acc": tree.score(Xc_test, c_test),
    })
tree_df = pd.DataFrame(tree_rows).round(3)
print("\n", tree_df.to_string(index=False))

plt.figure(figsize=(6, 4))
xs = range(len(depths))
plt.plot(xs, tree_df["train acc"], "o-", label="train")
plt.plot(xs, tree_df["test acc"], "o-", label="test")
plt.xticks(xs, tree_df["max_depth"].astype(str))
plt.xlabel("max_depth")
plt.ylabel("accuracy")
plt.title("Decision tree: accuracy vs depth")
plt.legend()
plt.tight_layout()
plt.savefig("tree_depth.png", dpi=150)
plt.close()


tree2 = DecisionTreeClassifier(criterion="entropy", max_depth=2, random_state=0)
tree2.fit(Xc_train, c_train)
print("\nTop of the tree (max_depth=2):")
print(export_text(tree2, feature_names=list(X.columns)))

import os
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score)

print("\n=== A7 ===")
D_CHOSEN = 4   

knn_best = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOSEN))
knn_best.fit(Xc_train, c_train)
tree_best = DecisionTreeClassifier(criterion="entropy", max_depth=D_CHOSEN,
                                   random_state=0)
tree_best.fit(Xc_train, c_train)

def metrics_row(name, model, thr=0.5):
    proba =model.predict_proba(Xc_test)[:, 1]
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, pred, labels=[0, 1]).ravel()
    return {
        "model": name, "threshold": thr,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": accuracy_score(c_test, pred),
        "precision": precision_score(c_test, pred, zero_division=0),
        "recall": recall_score(c_test, pred),
        "F1": f1_score(c_test, pred),
    }

final = pd.DataFrame([
    metrics_row(f"KNN (K={K_CHOSEN})", knn_best),
    metrics_row(f"Tree (depth={D_CHOSEN})", tree_best),
]).round(3)
print(final.to_string(index=False))


proba = knn_best.predict_proba(Xc_test)[:, 1]
print("\nConfusion matrix (rows=true 0/1, cols=pred 0/1), KNN, t=0.5:")
print(confusion_matrix(c_test, (proba >= 0.5).astype(int)))

thr_rows = []
for t in [0.3, 0.5, 0.7, 0.9]:
    pred = (proba >= t).astype(int)
    thr_rows.append({
        "threshold": t,
        "precision": precision_score(c_test, pred, zero_division=0),
        "recall": recall_score(c_test, pred),
    })
print("\nThreshold sweep (KNN):")
print(pd.DataFrame(thr_rows).round(3).to_string(index=False))

os.makedirs("results", exist_ok=True)
final.to_csv("results/A_metrics.csv", index=False)
print("saved results/A_metrics.csv")

from sklearn.inspection import permutation_importance

print("\n=== A8 ===")
names = list(X.columns)

raw_coef = pd.Series(lr.coef_, index=names)

std_pipe = make_pipeline(StandardScaler(), LinearRegression())
std_pipe.fit(X_train, y_train)
std_coef = pd.Series(std_pipe[-1].coef_, index=names)

tree_imp = pd.Series(tree_best.feature_importances_, index=names)

pi_knn = permutation_importance(knn_best, Xc_test, c_test, scoring="f1",
                                n_repeats=20, random_state=0)
pi_tree = permutation_importance(tree_best, Xc_test, c_test, scoring="f1",
                                 n_repeats=20, random_state=0)

imp = pd.DataFrame({
    "raw coef": raw_coef,
    "std coef": std_coef,
    "tree imp": tree_imp,
    "perm KNN": pd.Series(pi_knn.importances_mean, index=names),
    "perm KNN std": pd.Series(pi_knn.importances_std, index=names),
    "perm tree": pd.Series(pi_tree.importances_mean, index=names),
    "perm tree std": pd.Series(pi_tree.importances_std, index=names),
}).round(3)
print(imp.to_string())

print("\nRank by |raw coef|:", list(raw_coef.abs().sort_values(ascending=False).index))
print("Rank by |std coef|:", list(std_coef.abs().sort_values(ascending=False).index))

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
std_coef.plot.barh(ax=axes[0], title="Standardised coef (MPa per SD)")
tree_imp.plot.barh(ax=axes[1], title="Tree importance")
imp["perm KNN"].plot.barh(ax=axes[2], xerr=imp["perm KNN std"],
                          title="Permutation importance (KNN, F1 drop)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

print("\n=== A8 Bonus ===")
def fit_report(Xtr, Xte, label):
    m = LinearRegression().fit(Xtr, y_train)
    print(f"{label:35s} features = {Xtr.shape[1]:2d}   test R2 = "
          f"{r2_score(y_test, m.predict(Xte)):.3f}")

fit_report(X_train, X_test, "plain linear (original)")

Xtr_l, Xte_l = X_train.copy(), X_test.copy()
Xtr_l["age"] = np.log(Xtr_l["age"])
Xte_l["age"] = np.log(Xte_l["age"])
fit_report(Xtr_l, Xte_l, "log(age)")

def add_wb(D):
    D = D.copy()
    D["wb"] = D["water"] / (D["cement"] + D["slag"] + D["ash"])
    return D.drop(columns="water")

Xtr_p, Xte_p = add_wb(Xtr_l), add_wb(Xte_l)
fit_report(Xtr_p, Xte_p, "log(age) + w/b (replaces water)")