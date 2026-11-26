"""
PW2 Lab B Part 3 -- fit a reaction's rate constant to measured data.

A first-order reaction decays as  C(t) = C0 * exp(-k*t).  You have noisy
concentration-vs-time measurements; find the k that best matches them.
Complete the TODOs. Run:  python kinetics.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# TODO 1: 
data = np.loadtxt("kinetics.csv", delimiter=",", skiprows=1)
t = data[:, 0]
C = data[:, 1]
C0 = C[0]

# TODO 2: 
def total_error(k):
    return np.sum((C - C0 * np.exp(-k[0] * t))**2)

# TODO 3: 
res = minimize(total_error, x0=[0.5], method="SLSQP", bounds=[(0, 5)])
k_fit = res.x[0]
print("Fitted k =", k_fit)

# TODO 4: 
t_smooth = np.linspace(t.min(), t.max(), 200)
plt.scatter(t, C, label="measured")
plt.plot(t_smooth, C0 * np.exp(-k_fit * t_smooth), "r-",
         label=f"fit, k = {k_fit:.3f}")
plt.xlabel("time")
plt.ylabel("concentration")
plt.legend()
plt.savefig("kinetics.png", dpi=150)