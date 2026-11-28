import requests
URL, TO = "http://127.0.0.1:8000", 120          # 2-min timeout on every request
tid = requests.post(f"{URL}/testcases/singlezone_commercial_hydronic/select", timeout=TO).json()["testid"]
print("testid", tid)
try:
    r = requests.put(f"{URL}/forecast/{tid}", timeout=TO,
                     json={"point_names": ["LowerSetp[1]", "UpperSetp[1]"], "horizon": 86400, "interval": 3600})
    print("status", r.status_code)
    print(r.text[:2000])
finally:
    requests.put(f"{URL}/stop/{tid}", timeout=TO)
    print("stopped")