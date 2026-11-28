"""Step 2 - January training data: random setpoints, log everything."""
import argparse, os
import numpy as np, pandas as pd, requests

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000")
p.add_argument("--testcase", default="singlezone_commercial_hydronic")
p.add_argument("--days", type=int, default=25)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
URL, DT, DAY = args.url.rstrip("/"), 900, 86400
os.makedirs("data", exist_ok=True)
OUT = "data/train_january.csv" if args.days > 1 else "data/train_test1day.csv"

def call(method, path, **kw):
    r = requests.request(method, f"{URL}/{path}", timeout=300, **kw)
    r.raise_for_status()
    try:
        body = r.json()
    except ValueError:          # e.g. /stop returns plain text, not JSON
        return r.text
    return body.get("payload", body) if isinstance(body, dict) else body

# Random setpoint schedule: hold a value in [16, 24] degC for 2-8 h, repeat
rng = np.random.default_rng(args.seed)
n_steps = args.days * 96
sp = []
while len(sp) < n_steps:
    sp += [rng.uniform(16, 24)] * int(rng.integers(8, 33))   # 8-32 steps = 2-8 h
sp = np.array(sp[:n_steps]) + 273.15                          # degC -> K

testid = call("POST", f"testcases/{args.testcase}/select")["testid"]
print("testid", testid)
try:
    call("PUT", f"step/{testid}", json={"step": DT})
    # Start day 2 after a 2-day warmup; 25 days -> ends day 27, before the Feb test warmup (day 28)
    call("PUT", f"initialize/{testid}", json={"start_time": 2 * DAY, "warmup_period": 2 * DAY})

    rows = []
    for k in range(n_steps):
        u = {"oveTZonSet_u": float(sp[k]), "oveTZonSet_activate": 1}
        y = call("POST", f"advance/{testid}", json=u)
        y["setpoint_sent"] = sp[k]
        rows.append(y)
        if (k + 1) % 96 == 0:
            pd.DataFrame(rows).to_csv(OUT, index=False)   # checkpoint every day
            print(f"day {(k + 1) // 96} done")
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("saved", OUT, len(rows), "steps")
finally:
    try:
        call("PUT", f"stop/{testid}")
        print("stopped", testid)
    except Exception as e:      # a failed stop shouldn't hide the real result or error
        print("warning: stop failed:", e)