"""Step 7 - Results: KPI table, Pareto plot (energy vs discomfort), decision plot, warm-up start times."""
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt

# (label, controller group, margin [K], KPI file)
RUNS = [
    ("Baseline",                "Baseline",             None, "results/baseline_kpis.json"),
    ("RC-MPC m=0.5",            "RC-MPC",               0.5,  "results/mpc_rc_kpis.json"),
    ("RC-MPC m=0.25",           "RC-MPC",               0.25, "results/mpc_rc_m025_kpis.json"),
    ("RC-MPC m=0",              "RC-MPC",               0.0,  "results/mpc_rc_m0_kpis.json"),
    ("Learned+solar m=0.5",     "Learned (with solar)", 0.5,  "results/mpc_learned_kpis.json"),
    ("Learned+solar m=0.25",    "Learned (with solar)", 0.25, "results/mpc_learned_m025_kpis.json"),
    ("Learned+solar m=0",       "Learned (with solar)", 0.0,  "results/mpc_learned_m0_kpis.json"),
    ("Learned no-solar m=0.5",  "Learned (no solar)",   0.5,  "results/mpc_learned_nosolar_m05_kpis.json"),
    ("Learned no-solar m=0.25", "Learned (no solar)",   0.25, "results/mpc_learned_nosolar_m025_kpis.json"),
]

# --- 1. KPI table
rows = []
for label, group, margin, path in RUNS:
    k = json.load(open(path))
    rows.append(dict(run=label, controller=group, margin_K=margin,
                     tdis_Kh=k["tdis_tot"], idis_ppmh=k["idis_tot"], ener_kWh_m2=k["ener_tot"],
                     cost_EUR_m2=k["cost_tot"], pdih_kW_m2=k["pdih_tot"]))
tab = pd.DataFrame(rows)
e0 = tab.loc[tab.run == "Baseline", "ener_kWh_m2"].item()
tab["energy_vs_baseline_%"] = 100 * (tab["ener_kWh_m2"] / e0 - 1)
tab.to_csv("results/kpi_table.csv", index=False)
pd.set_option("display.width", 160)
print(tab.round(4).to_string(index=False))

# --- 2. Pareto plot: energy vs discomfort
fig, ax = plt.subplots(figsize=(8, 5.5))
for group, style in [("RC-MPC", "o-"), ("Learned (with solar)", "s--"), ("Learned (no solar)", "^-")]:
    g = tab[tab.controller == group].sort_values("margin_K")
    ax.plot(g["tdis_Kh"], g["ener_kWh_m2"], style, label=group)
    for _, r in g.iterrows():
        ax.annotate(f"{r.margin_K:g} K", (r.tdis_Kh, r.ener_kWh_m2), textcoords="offset points",
                    xytext=(5, 4), fontsize=8)
b = tab[tab.controller == "Baseline"]
ax.plot(b["tdis_Kh"], b["ener_kWh_m2"], "k*", markersize=14, label="Baseline")
ax.set_xscale("symlog", linthresh=0.1)
ax.set_xlabel("Discomfort tdis_tot [K·h]  (symlog scale)")
ax.set_ylabel("Energy ener_tot [kWh/m²]")
ax.set_title("14-day February test: energy vs discomfort (lower-left is better)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("results/pareto.png", dpi=150)

# --- 3. Decision plot: same 2 days, three controllers (margin 0.5 for both MPCs)
base = pd.read_csv("data/baseline_log.csv")
rc = pd.read_csv("data/mpc_rc_peak_heat_day.csv")
ln = pd.read_csv("data/mpc_learned_nosolar_m05_peak_heat_day.csv")
k0, n = 7 * 96, 2 * 96                       # day index 7 of the test (a Monday), 48 h
sl = slice(k0, k0 + n)
h = (rc["time"].values[sl] - rc["time"].values[k0]) / 3600
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for df, name in [(base, "Baseline"), (rc, "RC-MPC"), (ln, "Learned MPC (no solar)")]:
    ax[0].plot(h, df["reaTZon_y"].values[sl] - 273.15, label=name)
    ax[1].plot(h, df["reaQHea_y"].values[sl] / 1000, label=name)
ax[0].step(h, rc["lo_official"].values[sl] - 273.15, "k", where="pre", label="comfort lower bound")
ax[0].set_ylabel("Zone temp [°C]"); ax[0].legend()
ax[1].set_ylabel("Heat [kW]"); ax[1].set_xlabel("hours from Monday 00:00"); ax[1].legend()
ax[0].set_title("Same 48 h, three controllers: what each one decides")
plt.tight_layout(); plt.savefig("results/decisions.png", dpi=150)


# --- 4. Warm-up start times: first step before 08:00 on weekdays with heat > 100 kW
def warmup_starts(df):
    t, q = df["time"].values, df["reaQHea_y"].values / 1000
    day = (t // 86400).astype(int)
    out = {}
    for d in np.unique(day):
        if d % 7 >= 5:                       # skip weekends
            continue
        idx = np.where((day == d) & ((t % 86400) / 3600 < 8) & (q > 100))[0]
        out[d] = (t[idx[0]] % 86400) / 3600 if len(idx) else np.nan
    return pd.Series(out)

ws = pd.DataFrame({"Baseline": warmup_starts(base), "RC-MPC": warmup_starts(rc),
                   "Learned (no solar)": warmup_starts(ln)})
fmt = lambda x: "-" if np.isnan(x) else f"{int(x):02d}:{int(round((x % 1) * 60)):02d}"
print("\nWarm-up start (first step with > 100 kW before 08:00), weekdays:")
print(ws.map(fmt).to_string())
ws.to_csv("results/warmup_starts.csv")
plt.show()