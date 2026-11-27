import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

d = pd.read_csv("data/phone.csv")
t_raw = d["Time (s)"].to_numpy()
a_raw = d["Acceleration z (m/s^2)"].to_numpy()

dt = np.diff(t_raw)
print("dt min/mean/max:", dt.min(), dt.mean(), dt.max())

fs = 1 / np.median(dt)
t = np.arange(t_raw[0], t_raw[-1], 1 / fs)
a = np.interp(t, t_raw, a_raw)

A = np.abs(np.fft.rfft(a)) / len(a) * 2
f = np.fft.rfftfreq(len(a), d=1 / fs)
plt.figure()
plt.loglog(f[1:], A[1:])
plt.xlabel("frequency (Hz)"); plt.ylabel("amplitude")
plt.savefig("fig_phone_spectrum.png", dpi=150); plt.close()
print("0 Hz component:", A[0] / 2, "m/s^2")   # ~9.81

def bandpass(x, fs, lo, hi):
    X = np.fft.fft(x)
    ff = np.fft.fftfreq(len(x), d=1 / fs)
    X[(np.abs(ff) < lo) | (np.abs(ff) > hi)] = 0
    return np.fft.ifft(X).real

def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

af = bandpass(a, fs, 0.5, min(40, fs / 2 - 1))
env = envelope(af, max(1, int(0.2 * fs)))

pk, _ = find_peaks(env, height=0.2 * env.max(), distance=int(1.5 * fs))
pk = pk[np.argsort(env[pk])[-4:]]
pk = np.sort(pk)
peaks = env[pk]
print("peak times:", t[pk])
print("peak envelope values:", peaks)

plt.figure(figsize=(10, 4))
plt.plot(t, af, lw=0.4); plt.plot(t, env, "r")
plt.plot(t[pk], env[pk], "ko")
plt.xlabel("time (s)"); plt.ylabel("m/s^2")
plt.savefig("fig_phone_envelope.png", dpi=150); plt.close()

heights = np.array([0.10, 0.20, 0.40, 0.80])   
m, g = 1.5, 9.81                               
E_drop = m * g * heights
A1 = peaks[0]
M_phone = np.log10(peaks / A1)

plt.figure()
plt.plot(np.log10(E_drop), M_phone, "o-")
plt.xlabel("log10(m g h)"); plt.ylabel("M_phone")
plt.savefig("fig_phone_magnitude.png", dpi=150); plt.close()

slope = np.polyfit(np.log10(E_drop), M_phone, 1)[0]
print("slope of M_phone vs log10(E):", slope)