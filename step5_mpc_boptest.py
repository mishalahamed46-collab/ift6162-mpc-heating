"""Step 5 - MPC in closed loop with BOPTEST. --model rc (controller #2) or learned (controller #3)."""
import argparse, json, os, time
import numpy as np, pandas as pd, requests
import step4_mpc as M

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000")
p.add_argument("--testcase", default="singlezone_commercial_hydronic")
p.add_argument("--period", default="peak_heat_day")
p.add_argument("--price", default="dynamic")            # same as the baseline run
p.add_argument("--days", type=int, default=0, help="0 = full test period")
p.add_argument("--qmax", type=float, default=200.0, help="kW, heater limit used by the MPC")
p.add_argument("--margin", type=float, default=0.5, help="K above the official occupied lower bound")
p.add_argument("--model", choices=["rc", "learned"], default="rc")
p.add_argument("--tag", default=None, help="output name; defaults to the model name")
args = p.parse_args()
URL = args.url.rstrip("/")
M.Q_MAX, M.MARGIN = args.qmax, args.margin
TAG = args.tag or args.model
if args.model == "learned":
    import mpc_learned as L
os.makedirs("data", exist_ok=True); os.makedirs("results", exist_ok=True)
OUT = f"data/mpc_{TAG}_{args.period}.csv"


def call(method, path, **kw):
    r = requests.request(method, f"{URL}/{path}", timeout=300, **kw)
    r.raise_for_status()
    try:
        body = r.json()
    except ValueError:
        return r.text
    return body.get("payload", body) if isinstance(body, dict) else body


def setpoint_from_plan(Qp, Tp):
    """Turn the MPC plan into a zone setpoint [K] for BOPTEST's local controller.
    Force full heat / no heat only if the plan holds for the next hour (avoids chattering)."""
    hold = Qp[:4]
    if np.all(hold >= 0.95 * M.Q_MAX):       # sustained full heat (warm-up) -> force it
        return 25.0 + 273.15
    if np.all(hold <= 0.05 * M.Q_MAX):       # sustained zero heat (coasting) -> force off
        return 15.0 + 273.15
    return Tp[1] + 273.15                    # otherwise: track the planned temperature


testid = call("POST", f"testcases/{args.testcase}/select")["testid"]
print("testid", testid, "| model", args.model)
try:
    call("PUT", f"step/{testid}", json={"step": M.DT})
    first = call("PUT", f"scenario/{testid}",
                 json={"time_period": args.period, "electricity_price": args.price})
    y = first.get("time_period") if isinstance(first, dict) else None
    if not isinstance(y, dict) or "reaTZon_y" not in y:       # fallback: one baseline step to get a measurement
        y = call("POST", f"advance/{testid}", json={})
    print(f"start time = day {y['time'] / 86400:.2f}, T = {y['reaTZon_y'] - 273.15:.2f} °C")

    if args.model == "learned":
        prob, par, Q, T = L.build_mpc()
    else:
        prob, par, Q, T = M.build_mpc()
    n_max = args.days * 96 if args.days else 10**9
    rows, k, t_start, y_prev = [], 0, time.time(), y
    while k < n_max:
        try:
            fc = call("PUT", f"forecast/{testid}",
                      json={"point_names": ["TDryBul", "HGloHor", "LowerSetp[1]", "UpperSetp[1]"],
                            "horizon": M.N * M.DT, "interval": M.DT})
        except requests.HTTPError as e:                       # forecast past the end of the test period
            print(f"forecast unavailable after {k} steps ({e}); ending run")
            break
        To_fc = np.array(fc["TDryBul"], dtype=float)[:M.N]               # for steps k .. k+N-1
        sol_fc = np.array(fc["HGloHor"], dtype=float)[:M.N]              # W/m2, steps k .. k+N-1
        lo_fc = np.array(fc["LowerSetp[1]"], dtype=float)[1:M.N + 1]     # for predicted T at k+1 .. k+N
        hi_fc = np.array(fc["UpperSetp[1]"], dtype=float)[1:M.N + 1]

        t0 = time.time()
        try:
            if args.model == "learned":
                Qp, Tp, lo = L.plan(prob, par, Q, T, y["reaTZon_y"], y["time"], To_fc, lo_fc, hi_fc,
                                    y_prev["reaTZon_y"], y_prev["reaQHea_y"], sol_fc)
            else:
                Qp, Tp, lo = M.plan(prob, par, Q, T, y["reaTZon_y"], y["time"], To_fc, lo_fc, hi_fc)
            q_plan = Qp[0]
            sp = setpoint_from_plan(Qp, Tp)
        except RuntimeError as e:
            print("solver failed, fallback 21 °C:", e)
            sp, q_plan = 21.0 + 273.15, np.nan
        sp = float(np.clip(sp, 283.15, 303.15))               # BOPTEST input limits
        solve_s = time.time() - t0

        y_next = call("POST", f"advance/{testid}", json={"oveTZonSet_u": sp, "oveTZonSet_activate": 1})
        if not y_next:                                        # end of test period
            break
        row = dict(y_next)
        row.update(setpoint_sent=sp, Q_plan_kW=q_plan, solve_s=solve_s,
                   lo_official=lo_fc[0], hi_official=hi_fc[0])  # official bounds at this row's time
        rows.append(row); y_prev, y = y, y_next; k += 1
        if k % 96 == 0:
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(f"day {k // 96} done  ({(time.time() - t_start) / 60:.1f} min)")

    pd.DataFrame(rows).to_csv(OUT, index=False)
    kpis = call("GET", f"kpi/{testid}")
    json.dump(kpis, open(f"results/mpc_{TAG}_kpis.json", "w"), indent=2)
    print(f"\nsaved {OUT} ({len(rows)} steps)\nKPIs:")
    for kk, v in kpis.items():
        print(f"  {kk:12s} {v}")
finally:
    try:
        call("PUT", f"stop/{testid}")
        print("stopped", testid)
    except Exception as e:
        print("warning: stop failed:", e)