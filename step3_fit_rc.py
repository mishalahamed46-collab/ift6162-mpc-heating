"""Step 3 - Fit a 1R1C model T[k+1] = a T + b1 Tout + b2 Q on January data; validate 24 h ahead."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, json, os

DT = 900.0
d = pd.read_csv("data/train_january.csv")
T, To, Q = d["reaTZon_y"].values, d["weaSta_reaWeaTDryBul_y"].values, d["reaQHea_y"].values  # K, K, W

n_train = 20 * 96                     # days 1-20 train, days 21-25 validate (never shuffle)

# --- 1. Least-squares fit on training days: T[k+1] = a T[k] + b1 To[k] + b2 Q[k]
k = np.arange(n_train - 1)
X = np.column_stack([T[k], To[k], Q[k]])
y = T[k + 1]
(a, b1, b2), *_ = np.linalg.lstsq(X, y, rcond=None)

C = DT / b2                           # J/K
UA = (1 - a) / b2                     # W/K
tau_h = C / UA / 3600                 # hours
print(f"a = {a:.6f}   b1 = {b1:.6f}   (1 - a = {1 - a:.6f})   b2 = {b2:.3e}")
print(f"C = {C:.3e} J/K   UA = {UA / 1000:.2f} kW/K   tau = C/UA = {tau_h:.1f} h")

one_step = X @ [a, b1, b2] - y
print(f"one-step RMSE (train) = {np.sqrt(np.mean(one_step**2)):.4f} K   <- looks good no matter what; not the real test")

# --- 2. The real test: simulate 24 h (96 steps) open-loop on validation days
def simulate(T0, To_seq, Q_seq):
    Tp = [T0]
    for j in range(len(Q_seq)):
        Tp.append(a * Tp[-1] + b1 * To_seq[j] + b2 * Q_seq[j])
    return np.array(Tp[1:])

H = 96
starts = range(n_train, len(T) - H, 12)          # a new 24 h prediction every 3 h
errs = []
for s in starts:
    Tp = simulate(T[s], To[s:s + H], Q[s:s + H])
    errs.append(Tp - T[s + 1:s + 1 + H])
errs = np.array(errs)
rmse_by_horizon = np.sqrt(np.mean(errs**2, axis=0))
print(f"24 h open-loop RMSE (validation): after 1 h {rmse_by_horizon[3]:.2f} K, "
      f"6 h {rmse_by_horizon[23]:.2f} K, 24 h {rmse_by_horizon[-1]:.2f} K")

# --- 3. Save parameters and plots
os.makedirs("results", exist_ok=True)
json.dump({"a": a, "b1": b1, "b2": b2, "C_J_per_K": C, "UA_W_per_K": UA, "tau_h": tau_h},
          open("results/rc_params.json", "w"), indent=2)

fig, ax = plt.subplots(2, 1, figsize=(11, 7))
s = n_train
Tp = simulate(T[s], To[s:-1], Q[s:-1])
h = np.arange(len(Tp)) / 4
ax[0].plot(h, T[s + 1:] - 273.15, label="measured")
ax[0].plot(h, Tp - 273.15, label="RC model, open-loop over all 5 val days")
ax[0].set_ylabel("Zone temp [°C]"); ax[0].set_xlabel("hours into validation"); ax[0].legend()
ax[1].plot(np.arange(1, H + 1) / 4, rmse_by_horizon)
ax[1].set_xlabel("prediction horizon [h]"); ax[1].set_ylabel("RMSE [K]")
plt.tight_layout(); plt.savefig("results/rc_fit.png", dpi=120); plt.show()