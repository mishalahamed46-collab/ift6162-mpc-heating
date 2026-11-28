import pandas as pd, matplotlib.pyplot as plt
d = pd.read_csv("data/train_test1day.csv")
h = (d["time"] - d["time"].iloc[0]) / 3600
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(h, d["setpoint_sent"] - 273.15, label="setpoint sent")
ax[0].plot(h, d["reaTZon_y"] - 273.15, label="zone temp")
ax[0].plot(h, d["weaSta_reaWeaTDryBul_y"] - 273.15, label="outdoor")
ax[0].set_ylabel("°C"); ax[0].legend()
ax[1].plot(h, d["reaQHea_y"] / 1000); ax[1].set_ylabel("Heat [kW]"); ax[1].set_xlabel("hours")
plt.tight_layout(); plt.savefig("results/check_1day.png"); plt.show()