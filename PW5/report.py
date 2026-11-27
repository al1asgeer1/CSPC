import pandas as pd

ev = pd.read_csv("results/events.csv")
closer = ev.loc[ev["R_km"].idxmin(), "file"]
stronger = ev.loc[ev["M"].idxmax(), "file"]

lines = []
for _, r in ev.iterrows():
    lines.append(f"{r['file']}: R = {r['R_km']:.1f} km, M = {r['M']:.2f}, "
                 f"origin time = {r['origin_time']:.1f} s")
lines.append(f"Closer earthquake: {closer}")
lines.append(f"Stronger earthquake: {stronger}")

with open("results/report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")