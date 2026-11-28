import pandas as pd
jan = pd.read_csv("data/train_january.csv")["weaSta_reaWeaHGloHor_y"]
feb = pd.read_csv("data/mpc_rc_peak_heat_day.csv")["weaSta_reaWeaHGloHor_y"]
for name, s in [("January (train)", jan), ("February (test)", feb)]:
    print(f"{name:16s} mean {s.mean():6.1f} W/m2   max {s.max():6.1f} W/m2   "
          f"daily energy {s.sum() * 0.25 / 1000 / (len(s) / 96):.2f} kWh/m2/day")