"""
Step 1 - Run a BOPTEST building with its built-in baseline controller,
log every measurement, and print the KPIs (energy, cost, comfort, emissions).

Usage:
    pip install requests pandas matplotlib
    python step1_baseline.py                      # uses the public BOPTEST web service
    python step1_baseline.py --url http://127.0.0.1   # if you run BOPTEST locally in Docker

Output:
    data/baseline_log.csv      - every measurement at every 15-min step
    results/baseline_kpis.json - BOPTEST's official KPIs for this run
    results/baseline_plot.png  - zone temperature and power over the test period
"""
import argparse
import json
import sys

import os
import requests
import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="https://api.boptest.net")
parser.add_argument("--testcase", default="singlezone_commercial_hydronic")
parser.add_argument("--period", default="typical_heat_day",
                    help="BOPTEST test period, e.g. typical_heat_day or peak_heat_day")
parser.add_argument("--price", default="dynamic",
                    help="electricity price scenario: constant, dynamic or highly_dynamic")
parser.add_argument("--step", type=int, default=900, help="control step in seconds (900 = 15 min)")
parser.add_argument("--insecure", action="store_true",
                    help="skip the SSL certificate check (only if the BOPTEST server certificate has expired)")
args = parser.parse_args()

URL = args.url.rstrip("/")
VERIFY = not args.insecure
if not VERIFY:
    import urllib3
    urllib3.disable_warnings()
    print("WARNING: SSL certificate check is OFF (--insecure). Fine for simulation data only.")
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)


def call(method, path, **kwargs):
    """Send one API request and return its 'payload' (BOPTEST wraps results in it)."""
    r = requests.request(method, f"{URL}/{path}", timeout=300, verify=VERIFY, **kwargs)
    r.raise_for_status()
    body = r.json()
    return body.get("payload", body)


# 1. Start the test case and get its id
print(f"Connecting to {URL} ...")
testid = call("POST", f"testcases/{args.testcase}/select")["testid"]
print(f"Test case '{args.testcase}' started, testid = {testid}")

try:
    # 2. Look at what the building exposes
    measurements = call("GET", f"measurements/{testid}")
    inputs = call("GET", f"inputs/{testid}")
    print(f"\n{len(measurements)} measurements available, e.g.:")
    for name in list(measurements)[:15]:
        print(f"  {name:35s} {measurements[name].get('Description', '')}")
    print(f"\n{len(inputs)} control inputs available (not used yet - baseline runs itself).")

    print("\nSetting up the test (includes a 1-week warmup, can take a few minutes)...")
    # 3. Set the control step and the test scenario (this also initializes the simulation)
    call("PUT", f"step/{testid}", json={"step": args.step})
    first = call("PUT", f"scenario/{testid}",
                 json={"time_period": args.period, "electricity_price": args.price})
    print(f"\nScenario set: period={args.period}, price={args.price}")

    # 4. Run the baseline: advancing with no inputs lets the built-in controller act
    rows = []
    step = 0
    while True:
        y = call("POST", f"advance/{testid}", json={})
        if not y:            # empty payload = end of the test period
            break
        rows.append(y)
        step += 1
        if step % 96 == 0:
            print(f"  simulated {step // 96} day(s)")
        if step > 96 * 60:   # safety stop (60 days)
            break

    log = pd.DataFrame(rows)
    log.to_csv("data/baseline_log.csv", index=False)
    print(f"\nRan {len(log)} steps, saved data/baseline_log.csv")

    # 5. Official KPIs
    kpis = call("GET", f"kpi/{testid}")
    with open("results/baseline_kpis.json", "w") as f:
        json.dump(kpis, f, indent=2)
    print("\nBaseline KPIs:")
    for k, v in kpis.items():
        print(f"  {k:12s} {v}")

    # 6. Quick plot: zone temperature (first measurement with 'TZon' in its name) and any power signals
    t_days = log["time"] / 86400 if "time" in log else range(len(log))
    tz = [c for c in log.columns if "TZon" in c]
    pw = [c for c in log.columns if c.startswith("rea") and ("P" in c[3:5]) and c.endswith("_y")]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    if tz:
        ax[0].plot(t_days, log[tz[0]] - 273.15)
        ax[0].set_ylabel(f"{tz[0]} [°C]")
    for c in pw[:3]:
        ax[1].plot(t_days, log[c] / 1000, label=c)
    ax[1].set_ylabel("Power [kW]")
    ax[1].set_xlabel("Time [days of year]")
    if pw:
        ax[1].legend()
    fig.tight_layout()
    fig.savefig("results/baseline_plot.png", dpi=120)
    print("Saved results/baseline_plot.png")

finally:
    # 7. Always free the test case
    call("PUT", f"stop/{testid}")
    print(f"\nStopped test case {testid}")