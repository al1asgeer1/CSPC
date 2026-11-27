import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- 1. Look at the record ----------
d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
Nn = d["N"].to_numpy()
E = d["E"].to_numpy()
fs = 1 / (t[1] - t[0])
n = len(t)
print(f"fs = {fs:.1f} Hz, samples = {n}, duration = {t[-1]:.1f} s")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for ax, (name, x) in zip(axes, [("Z", Z), ("N", Nn), ("E", E)]):
    ax.plot(t, x * 1e3, lw=0.5)       # m/s -> mm/s
    ax.set_ylabel(f"{name} (mm/s)")
axes[-1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("fig1_record.png", dpi=150)
plt.close()

# zoom on first 60 s
mask = t < 60
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for ax, (name, x) in zip(axes, [("Z", Z), ("N", Nn), ("E", E)]):
    ax.plot(t[mask], x[mask] * 1e3, lw=0.6)
    ax.set_ylabel(f"{name} (mm/s)")
axes[-1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("fig1_zoom60.png", dpi=150)
plt.close()

for name, x in [("Z", Z), ("N", Nn), ("E", E)]:
    print(f"{name}: max|x| first 60 s = {np.abs(x[mask]).max()*1e3:.4f} mm/s, "
          f"whole record = {np.abs(x).max()*1e3:.4f} mm/s")

# ---------- 2. The spectrum ----------
x = Z - Z.mean()
X = np.fft.fft(x)
f = np.fft.fftfreq(n, d=1/fs)
amp = np.abs(X) / n * 2

# (a) vs index, then vs frequency
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(amp)
axes[0].set_xlabel("array index")
axes[0].set_ylabel("amplitude")
axes[0].set_title("FFT of Z vs index")
axes[1].plot(f, amp)
axes[1].set_xlabel("frequency (Hz) from fftfreq")
axes[1].set_title("FFT of Z vs frequency")
plt.tight_layout()
plt.savefig("fig2a_fft.png", dpi=150)
plt.close()

# (b) quiet part vs whole record, log-log, positive frequencies
def spectrum(sig):
    sig = sig - sig.mean()
    m = len(sig)
    a = np.abs(np.fft.fft(sig)) / m * 2
    ff = np.fft.fftfreq(m, d=1/fs)
    pos = ff > 0
    return ff[pos], a[pos]

fq, aq = spectrum(Z[mask])
fw, aw = spectrum(Z)

plt.figure(figsize=(7, 5))
plt.loglog(fw, aw, label="whole record", alpha=0.7)
plt.loglog(fq, aq, label="quiet part (first 60 s)", alpha=0.7)
plt.xlabel("frequency (Hz)")
plt.ylabel("amplitude")
plt.legend()
plt.tight_layout()
plt.savefig("fig2b_spectra.png", dpi=150)
plt.close()

print("\nquiet part: strongest frequency =", f"{fq[np.argmax(aq)]:.3f} Hz")
print("whole record: strongest frequency =", f"{fw[np.argmax(aw)]:.3f} Hz")

bands = [(0.01, 0.1), (0.1, 1), (1, 10), (10, 50)]
print("\nspectral energy (sum of amp^2) per band:")
for lo, hi in bands:
    eq = np.sum(aq[(fq >= lo) & (fq < hi)]**2)
    ew = np.sum(aw[(fw >= lo) & (fw < hi)]**2)
    print(f"  {lo:5.2f}-{hi:5.2f} Hz: quiet = {eq:.3e}, whole = {ew:.3e}, ratio = {ew/eq:.1f}")

print("allclose:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))

def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real

a, b = 0.5, 10.0
Zf = bandpass(Z, fs, a, b)
Nf = bandpass(Nn, fs, a, b)
Ef = bandpass(E, fs, a, b)

clean = Z - Zf
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
axes[0].plot(t, Z * 1e3, lw=0.5)
axes[0].set_ylabel("Z raw (mm/s)")
axes[1].plot(t, clean * 1e3, lw=0.5)
axes[1].set_ylabel("Z - filtered (mm/s)")
axes[1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("fig3_removed.png", dpi=150)
plt.close()

def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

w = int(0.5 * fs)
envZ = envelope(Zf, w)
envH = envelope(np.sqrt(Nf**2 + Ef**2), w)   

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
axes[0].plot(t, Zf * 1e3, lw=0.4); axes[0].plot(t, envZ * 1e3, "r")
axes[0].set_ylabel("Z filt + env")
axes[1].plot(t, Nf * 1e3, lw=0.4); axes[1].set_ylabel("N filt")
axes[2].plot(t, Ef * 1e3, lw=0.4); axes[2].plot(t, envH * 1e3, "r")
axes[2].set_ylabel("E filt + horiz env")
axes[2].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("fig4_envelopes.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, np.abs(Zf) * 1e3, lw=0.3, color="gray", label="|Zf|")
for sec in [0.05, 0.5, 5]:
    ax.plot(t, envelope(Zf, max(1, int(sec * fs))) * 1e3, label=f"w = {sec} s")
ax.set_xlabel("time (s)"); ax.set_ylabel("mm/s"); ax.legend()
plt.tight_layout()
plt.savefig("fig4_windows.png", dpi=150)
plt.close()

def first_above(env, level, start_idx=0):
    idx = np.argmax(env[start_idx:] > level)
    return start_idx + idx

iP = first_above(envZ, 0.05 * envZ.max())
tP = t[iP]

start = int(np.searchsorted(t, tP + 2))
iS = first_above(envH, 0.10 * envH.max(), start)
tS = t[iS]

tHmax = t[np.argmax(envH)]
print(f"tP = {tP:.2f} s, tS = {tS:.2f} s, horizontal max at {tHmax:.2f} s")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for ax, (name, x) in zip(axes, [("Z", Zf), ("N", Nf), ("E", Ef)]):
    ax.plot(t, x * 1e3, lw=0.4)
    ax.axvline(tP, color="r", label="tP")
    ax.axvline(tS, color="g", label="tS")
    ax.set_ylabel(name)
axes[0].legend()
axes[-1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("fig5_arrivals.png", dpi=150)
plt.close()

from scipy.signal import find_peaks
pk, _ = find_peaks(envH, height=0.5 * envH.max())
print("horizontal envelope peak times:", t[pk][:5])

vp, vs = 6.2, 3.6   # km/s
def distance(tP, tS):
    return (tS - tP) / (1/vs - 1/vp)

R = distance(tP, tS)
R_hi = distance(tP, tS + 1)
R_lo = distance(tP, tS - 1)
t0 = tP - R / vp
print(f"R = {R:.1f} km")
print(f"tS +/- 1 s -> R from {R_lo:.1f} to {R_hi:.1f} km (change +/- {(R_hi-R_lo)/2:.1f} km)")
print(f"origin time = {t0:.2f} s (relative to record start)")

from scipy.signal import spectrogram

ts_, f_, S = spectrogram(Z, fs=fs, nperseg=256)   # raw Z
fmask = f_ <= 10
plt.figure(figsize=(10, 5))
plt.pcolormesh(ts_, f_[fmask], 10 * np.log10(S[fmask] + 1e-30), shading="auto")
plt.colorbar(label="power (dB)")
plt.xlabel("time (s)"); plt.ylabel("frequency (Hz)")
plt.tight_layout()
plt.savefig("fig7_spectrogram.png", dpi=150)
plt.close()

PGV = np.max(np.sqrt(Nn**2 + E**2)) * 100      
M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55
print(f"PGV = {PGV:.4f} cm/s, M = {M:.2f}")

print("log10(2) =", np.log10(2))                       
print("PGV factor for +1 magnitude unit =", 10**0.55)  