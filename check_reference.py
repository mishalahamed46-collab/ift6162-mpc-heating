"""Reproduce BOPTEST's reference KPIs: baseline controller, peak_heat_day, dynamic price, first 2 days."""
import requests, pandas as pd
URL, TO = "http://127.0.0.1:8000", 300
ref = pd.read_csv(r"C:\Users\Lenovo\Desktop\project1-boptest\testing\references"
                  r"\singlezone_commercial_hydronic\kpis_peak_heat_day_dynamic.csv").set_index("keys")["value"]

def call(m, p, **kw):
    b = requests.request(m, f"{URL}/{p}", timeout=TO, **kw).json()
    return b.get("payload", b)

tid = call("POST", "testcases/singlezone_commercial_hydronic/select")["testid"]
try:
    call("PUT", f"step/{tid}", json={"step": 900})
    call("PUT", f"scenario/{tid}", json={"time_period": "peak_heat_day", "electricity_price": "dynamic"})
    for _ in range(2 * 96):
        call("POST", f"advance/{tid}", json={})          # empty input = baseline controller
    kpi = call("GET", f"kpi/{tid}")
    print(f"{'KPI':10s} {'reference':>12s} {'mine':>12s}")
    for k in ["tdis_tot", "idis_tot", "ener_tot", "cost_tot", "emis_tot", "pdih_tot"]:
        print(f"{k:10s} {float(ref[k]):12.5f} {float(kpi[k] or 0):12.5f}")
finally:
    requests.put(f"{URL}/stop/{tid}", timeout=TO)