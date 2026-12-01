"""Pack the real BOPTEST run traces into a small JSON file for the website's closed-loop explorer.
Run from the repo root:  python make_site_data.py   ->  site_data.json (commit it next to index.html)"""
import json
import pandas as pd

RUNS = {  # key used by the website: (controller label, margin [K], run log)
    "baseline": ("Baseline", None, "data/baseline_log.csv"),
    "rc_0.5":   ("RC-MPC", 0.5, "data/mpc_rc_peak_heat_day.csv"),
    "rc_0.25":  ("RC-MPC", 0.25, "data/mpc_rc_m025_peak_heat_day.csv"),
    "rc_0":     ("RC-MPC", 0.0, "data/mpc_rc_m0_peak_heat_day.csv"),
    "ls_0.5":   ("Learned MPC (with solar)", 0.5, "data/mpc_learned_peak_heat_day.csv"),
    "ls_0.25":  ("Learned MPC (with solar)", 0.25, "data/mpc_learned_m025_peak_heat_day.csv"),
    "ls_0":     ("Learned MPC (with solar)", 0.0, "data/mpc_learned_m0_peak_heat_day.csv"),
    "ln_0.5":   ("Learned MPC (no solar)", 0.5, "data/mpc_learned_nosolar_m05_peak_heat_day.csv"),
    "ln_0.25":  ("Learned MPC (no solar)", 0.25, "data/mpc_learned_nosolar_m025_peak_heat_day.csv"),
}

ref = pd.read_csv("data/mpc_rc_peak_heat_day.csv")      # has the official comfort bound column
n = len(ref)
out = {"t_h": ((ref["time"] - ref["time"].iloc[0]) / 3600).round(3).tolist(),
       "lo": (ref["lo_official"] - 273.15).round(2).tolist(),
       "runs": {}}
for key, (ctrl, margin, path) in RUNS.items():
    d = pd.read_csv(path)
    assert len(d) >= n, f"{path}: only {len(d)} steps (expected {n})"
    assert abs(d["time"].iloc[0] - ref["time"].iloc[0]) < 1, f"{path}: does not start at the same time"
    out["runs"][key] = {"controller": ctrl, "margin": margin,
                        "T": (d["reaTZon_y"].iloc[:n] - 273.15).round(2).tolist(),     # degC
                        "Q": (d["reaQHea_y"].iloc[:n] / 1000).round(1).tolist()}      # kW
    print(f"{key:8s} {path}  ok")

json.dump(out, open("site_data.json", "w"), separators=(",", ":"))
print(f"saved site_data.json ({n} steps per run)")
