"""
PW2 Lab B Part 2 -- three routes to a minimum.

Compare gradient descent, Newton, and SLSQP on two functions:
  2A: f(x) = (x-3)**2 + 1          (easy, one minimum at x=3)
  2B: g(x) = x**4 - 3*x**2 + x + 5 (harder, several stationary points)
Run:  python warmup.py
"""
import numpy as np
from scipy.optimize import newton, minimize

# ---------- 2A: easy convex function ----------
def f(x):   return (x-3)**2 + 1
def df(x):  return 2*(x-3)
def d2f(x): return 2.0

def gradient_descent(dfunc, x0, lr=0.1, tol=1e-8, max_iter=10000):
    x = x0
    for _ in range(max_iter):
        step = lr * dfunc(x)
        x = x - step
        if abs(step) < tol:
            break
    return x

x0 = 0.0
x_gd = gradient_descent(df, x0)
x_nt = newton(df, x0, fprime=d2f)
x_sl = minimize(f, x0, method="SLSQP").x[0]

print("=== 2A ===")
print("Gradient descent:", x_gd)
print("Newton:          ", x_nt)
print("SLSQP:           ", x_sl)

# ---------- 2B: harder landscape ----------
def g(x):   return x**4 - 3*x**2 + x + 5
def dg(x):  return 4*x**3 - 6*x + 1
def d2g(x): return 12*x**2 - 6

print("\n=== 2B ===")
for x0 in (0.0, 2.0):
    x_gd = gradient_descent(dg, x0, lr=0.01)
    x_nt = newton(dg, x0, fprime=d2g)
    x_sl = minimize(g, x0, method="SLSQP").x[0]

    print(f"\nStart x0 = {x0}")
    print(f"Gradient descent: x = {x_gd:.6f}, g = {g(x_gd):.6f}")
    print(f"Newton:           x = {x_nt:.6f}, g = {g(x_nt):.6f}, d2g = {d2g(x_nt):.4f}",
          "-> minimum" if d2g(x_nt) > 0 else "-> maximum")
    print(f"SLSQP:            x = {x_sl:.6f}, g = {g(x_sl):.6f}")