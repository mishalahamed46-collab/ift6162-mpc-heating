"""Step 6 - Learned correction of the RC model.
1) one-step fit (shown for comparison), 1b) multi-step fit (what the MPC needs), 2) 24 h validation.
Everything in degC and kW so the result plugs straight into the MPC."""
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.optimize import least_squares

P = json.load(open("results/rc_params.json"))
a, b1, b2k = P["a"], P["b1"], P["b2"] * 1000             # b2k: K per kW
c0 = (a + b1 - 1) * 273.15                               # constant term in degC (see step 4)

d = pd.read_csv("data/train_january.csv")
t = d["time"].values
T = d["reaTZon_y"].values - 273.15                       # degC
To = d["weaSta_reaWeaTDryBul_y"].values - 273.15         # degC
Q = d["reaQHea_y"].values / 1000                         # kW
I = d["weaSta_reaWeaHGloHor_y"].values / 1000            # kW/m2 (solar, scaled)
n, n_train, H = len(T), 20 * 96, 96                      # days 1-20 train, 21-25 validate

FEATURES = ["dT", "Q_prev", "occ", "sin_h", "cos_h", "solar", "const"]


def exog(tk, Ik):
    """Forecastable features at time tk: occupancy flag, time of day, solar."""
    hour = (tk % 86400) / 3600
    occ = float(((tk // 86400) % 7 < 5) and (7 <= hour < 19))   # Jan 1 = Monday
    return [occ, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), Ik, 1.0]


def features(k, T_now, T_prev, Q_prev):
    return [T_now - T_prev, Q_prev] + exog(t[k], I[k])


def rc_step(T_now, k):
    return a * T_now + b1 * To[k] + b2k * Q[k] + c0


def simulate(s, th):
    """24 h open-loop prediction from step s with RC + correction weights th (th = 0 -> plain RC)."""
    T_prev, T_now, out = T[s - 1], T[s], []
    for k in range(s, s + H):
        T_next = rc_step(T_now, k) + np.dot(features(k, T_now, T_prev, Q[k - 1]), th)
        out.append(T_next)
        T_prev, T_now = T_now, T_next
    return np.array(out)


# --- 1. One-step fit (for comparison only: this made 24 h predictions WORSE)
ks = np.arange(1, n_train - 1)
X = np.array([features(k, T[k], T[k - 1], Q[k - 1]) for k in ks])
e = np.array([T[k + 1] - rc_step(T[k], k) for k in ks])          # RC one-step errors (residuals)
theta_1step, *_ = np.linalg.lstsq(X, e, rcond=None)

# --- 1b. Multi-step fit: choose weights that minimize the 24 h open-loop error on TRAINING days
train_starts = range(1, n_train - H - 1, 24)                      # a 24 h rollout every 6 h, days 1-20
res = least_squares(lambda th: np.concatenate([simulate(s, th) - T[s + 1:s + 1 + H] for s in train_starts]),
                    np.zeros(len(FEATURES)))                     # start from plain RC
theta = res.x
print("weights:          one-step   multi-step")
for f, w1, w2 in zip(FEATURES, theta_1step, theta):
    print(f"  {f:7s}      {w1:+.4f}     {w2:+.4f}")

# --- 2. Validation on days 21-25 (never used for fitting)
starts = range(n_train, n - H - 1, 12)
def rmse_curve(th):
    err = np.array([simulate(s, th) - T[s + 1:s + 1 + H] for s in starts])
    return np.sqrt((err**2).mean(0))
r_rc, r_1s, r_ms = rmse_curve(np.zeros(len(FEATURES))), rmse_curve(theta_1step), rmse_curve(theta)
print("\n24 h open-loop RMSE on validation days [K]:")
print("            RC    one-step corr   multi-step corr")
for h, i in [(1, 3), (6, 23), (12, 47), (24, 95)]:
    print(f"  {h:2d} h    {r_rc[i]:.2f}       {r_1s[i]:.2f}            {r_ms[i]:.2f}")

json.dump({"features": FEATURES, "theta": theta.tolist(), "fit": "multi-step (24 h) least squares"},
          open("results/correction.json", "w"), indent=2)

# --- 3. Plots
hour = (t[ks] % 86400) / 3600
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].scatter(hour, e, s=3, alpha=0.4)
ax[0].set_xlabel("hour of day"); ax[0].set_ylabel("RC one-step error [K]"); ax[0].set_title("RC errors (train)")
hh = np.arange(1, H + 1) / 4
ax[1].plot(hh, r_rc, label="RC")
ax[1].plot(hh, r_1s, label="RC + one-step correction", alpha=0.6)
ax[1].plot(hh, r_ms, label="RC + multi-step correction", linewidth=2)
ax[1].set_xlabel("prediction horizon [h]"); ax[1].set_ylabel("RMSE [K]")
ax[1].set_title("24 h open-loop error (validation days)"); ax[1].legend()
plt.tight_layout(); plt.savefig("results/learned_correction.png", dpi=120); plt.show()