import numpy as np
import pandas as pd
import os

VP, VS = 6.2, 3.6          
A_CUT, B_CUT = 0.5, 10.0  

def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

def first_above(env, level, start_idx=0):
    return start_idx + np.argmax(env[start_idx:] > level)

def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z, N, E = (d[c].to_numpy() for c in ["Z", "N", "E"])
    fs = 1 / (t[1] - t[0])

    Zf = bandpass(Z, fs, A_CUT, B_CUT)
    Nf = bandpass(N, fs, A_CUT, B_CUT)
    Ef = bandpass(E, fs, A_CUT, B_CUT)

    w = int(0.5 * fs)
    envZ = envelope(Zf, w)
    envH = envelope(np.sqrt(Nf**2 + Ef**2), w)

    iP = first_above(envZ, 0.05 * envZ.max())
    tP = t[iP]
    start = int(np.searchsorted(t, tP + 2))
    iS = first_above(envH, 0.10 * envH.max(), start)
    tS = t[iS]

    R = (tS - tP) / (1/VS - 1/VP) if False else (tS - tP) / (1/VS - 1/VP)
    t0 = tP - R / VP

    PGV = np.max(np.sqrt(N**2 + E**2)) * 100     
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {"file": os.path.basename(csv_file), "tP": tP, "tS": tS,
            "R_km": R, "origin_time": t0, "PGV_cm_s": PGV, "M": M}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = [analyse("data/seismogram_A.csv"),
            analyse("data/seismogram_B.csv")]
    pd.DataFrame(rows).to_csv("results/events.csv", index=False)