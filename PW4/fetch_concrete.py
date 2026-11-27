import os
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)

print(concrete.metadata)
print(concrete.variables)  
X = concrete.data.features.copy()
X.columns = ["cement", "slag", "ash", "water", "superplastic",
             "coarse_agg", "fine_agg", "age"]
y = concrete.data.targets.iloc[:, 0].rename("strength")   # DataFrame -> Series


print(list(zip(concrete.data.features.columns, X.columns)))

os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)
print("saved data/concrete.csv", X.shape, y.shape)