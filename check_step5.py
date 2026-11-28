"""Compare RC-MPC vs baseline over the same steps of the test period."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import step4_mpc as M                     # MARGIN = 0 here -> official comfort bound

m = pd.read_csv("data/mpc_rc_peak_heat_day.csv")
b = pd.read_csv("data/baseline_log.csv").iloc[:len(m)]
print("first times (should match):", m["time"].iloc[0], b["time"].iloc[0])

lo, _ = M.comfort_bounds(m["time"].values)                 # degC, official lower bound
for name, df in [("baseline", b), ("RC-MPC", m)]:
    T = df["reaTZon_y"].values - 273.15
    E = df["reaQHea_y"].sum() * 900 / 3.6e6                  # kWh of district heat
    V = np.sum(np.maximum(lo - T, 0)) * 0.25                 # K·h below the lower bound
    print(f"{name:9s} heat {E:7.0f} kWh   violation {V:5.2f} K·h")

h = (m["time"] - m["time"].iloc[0]) / 3600
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(h, m["reaTZon_y"] - 273.15, label="RC-MPC zone T")
ax[0].plot(h, b["reaTZon_y"] - 273.15, label="baseline zone T", alpha=0.7)
ax[0].plot(h, m["setpoint_sent"] - 273.15, "--", label="MPC setpoint sent")
ax[0].step(h, lo, label="comfort lower bound", color="k")
ax[0].set_ylabel("°C"); ax[0].legend()
ax[1].plot(h, m["reaQHea_y"] / 1000, label="RC-MPC actual heat")
ax[1].plot(h, b["reaQHea_y"] / 1000, label="baseline heat", alpha=0.7)
ax[1].step(h, m["Q_plan_kW"], "--", label="MPC planned heat")
ax[1].set_ylabel("kW"); ax[1].set_xlabel("hours from start of test period"); ax[1].legend()
plt.tight_layout(); plt.savefig("results/check_step5.png", dpi=120); plt.show()