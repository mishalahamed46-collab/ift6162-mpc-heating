"""Step 4 - Economic MPC on the RC model. Offline tests only (no BOPTEST yet).
Inside the MPC everything is in degC and kW (good numerical scaling); BOPTEST uses K and W."""
import json, time
import numpy as np, pandas as pd, cvxpy as cp, matplotlib.pyplot as plt

DT, N = 900.0, 96                        # 15-min steps, 24 h horizon
P = json.load(open("results/rc_params.json"))
a, b1, b2 = P["a"], P["b1"], P["b2"]     # fitted in K and W
b2k = b2 * 1000                          # K per kW (same model, Q in kW)
c0 = (a + b1 - 1) * 273.15               # constant term when T is in degC (a + b1 != 1 exactly)
d = pd.read_csv("data/train_january.csv")

PRICE = 0.0828                           # EUR/kWh, district heating (fixed)
Q_MAX = float(d["reaQHea_y"].max()) / 1000   # kW, largest heat seen in January (overridden in step 5)
RHO = 1000.0                             # EUR per K·h of comfort violation (tuning knob)
MARGIN = 0.0                             # K added to the occupied lower bound (safety margin)


def comfort_bounds(t):
    """Approximate comfort band [degC], used ONLY for the offline tests below.
    In BOPTEST runs (step 5) the official bounds come from the BOPTEST forecast instead."""
    t = np.asarray(t, dtype=float)
    day = (t // 86400).astype(int)
    hour = (t % 86400) / 3600
    occ = ((day % 7) < 5) & (hour >= 7) & (hour < 19)    # Jan 1 = Monday (verified by CO2)
    return np.where(occ, 21.0 + MARGIN, 15.0), np.full(t.shape, 26.0)   # official upper bound: 26 degC


def build_mpc():
    """Build once; only parameter values change at each step (fast re-solve)."""
    T0, To = cp.Parameter(), cp.Parameter(N)
    lo, hi = cp.Parameter(N), cp.Parameter(N)
    Q, T = cp.Variable(N), cp.Variable(N + 1)            # kW, degC
    s = cp.Variable(N, nonneg=True)                      # comfort slack [K]
    cons = [T[0] == T0,
            T[1:] == a * T[:-1] + b1 * To + b2k * Q + c0,   # RC model in degC / kW
            Q >= 0, Q <= Q_MAX,
            T[1:] >= lo - s, T[1:] <= hi + s]
    cost = PRICE * cp.sum(Q) * DT / 3600 + RHO * cp.sum(s) * DT / 3600   # EUR
    return cp.Problem(cp.Minimize(cost), cons), dict(T0=T0, To=To, lo=lo, hi=hi), Q, T


def plan(prob, par, Q, T, T_now_K, t_now, To_forecast_K, lo_K=None, hi_K=None):
    """One MPC decision. Inputs in K (as BOPTEST gives them); outputs Q [kW], T [degC], lower bound [degC].
    If lo_K/hi_K (official BOPTEST comfort bounds for steps 1..N) are given they are used; else the approximate band."""
    if lo_K is None:
        lo, hi = comfort_bounds(t_now + DT * np.arange(1, N + 1))
    else:
        lo = np.asarray(lo_K, dtype=float) - 273.15
        hi = np.asarray(hi_K, dtype=float) - 273.15
        lo = np.where(lo > 16.0, lo + MARGIN, lo)          # safety margin only when occupied
    par["T0"].value = float(T_now_K) - 273.15
    par["To"].value = np.asarray(To_forecast_K, dtype=float) - 273.15
    par["lo"].value, par["hi"].value = lo, hi
    prob.solve()
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"MPC solve failed: {prob.status}")
    return Q.value, T.value, lo


def setpoint_from_plan(Qp, Tp):
    """Turn the MPC plan into a zone setpoint [K] for BOPTEST's local controller.
    Force full heat / no heat only if the plan holds for the next hour (avoids chattering)."""
    hold = Qp[:4]
    if np.all(hold >= 0.95 * Q_MAX):         # sustained full heat (warm-up) -> force it
        return 25.0 + 273.15
    if np.all(hold <= 0.05 * Q_MAX):         # sustained zero heat (coasting) -> force off
        return 15.0 + 273.15
    return Tp[1] + 273.15                    # otherwise: track the planned temperature


if __name__ == "__main__":
    t = d["time"].values
    T_meas, To_meas = d["reaTZon_y"].values, d["weaSta_reaWeaTDryBul_y"].values

    prob, par, Q, T = build_mpc()
    k0 = np.where(np.isclose(t, 7 * 86400))[0][0]       # midnight, day 7 = a Monday

    # --- Test A: one 24 h plan from Monday midnight
    t_s = time.time()
    Qp, Tp, lo = plan(prob, par, Q, T, T_meas[k0], t[k0], To_meas[k0:k0 + N])
    print(f"Test A: solve time {time.time() - t_s:.2f} s, planned energy {Qp.sum() * DT / 3600:.0f} kWh")

    # --- Test B: 3 days closed loop (Mon-Wed); the 'plant' is the RC model itself (perfect model)
    T_sim, Ts, Qs, Los = T_meas[k0], [], [], []
    t_s = time.time()
    for k in range(k0, k0 + 3 * 96):
        Qk, _, lok = plan(prob, par, Q, T, T_sim, t[k], To_meas[k:k + N])
        T_sim = a * T_sim + b1 * To_meas[k] + b2 * Qk[0] * 1000     # plant in K and W; apply first step only
        Ts.append(T_sim - 273.15); Qs.append(Qk[0]); Los.append(lok[0])
    Ts, Qs, Los = map(np.array, (Ts, Qs, Los))
    print(f"Test B: {len(Ts)} steps, avg solve {(time.time() - t_s) / len(Ts):.3f} s/step, "
          f"energy {Qs.sum() * DT / 3600:.0f} kWh, "
          f"comfort violation {np.sum(np.maximum(Los - Ts, 0)) * DT / 3600:.2f} K·h")

    # --- Plots
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex="col")
    hA = np.arange(1, N + 1) / 4
    ax[0, 0].plot(hA, Tp[1:], label="planned T"); ax[0, 0].step(hA, lo, label="lower bound")
    ax[0, 0].set_title("Test A: one 24 h plan (Monday)"); ax[0, 0].set_ylabel("°C"); ax[0, 0].legend()
    ax[1, 0].step(hA, Qp); ax[1, 0].set_ylabel("Q [kW]"); ax[1, 0].set_xlabel("hours from midnight")
    hB = np.arange(1, len(Ts) + 1) / 4
    ax[0, 1].plot(hB, Ts, label="T (closed loop)"); ax[0, 1].step(hB, Los, label="lower bound")
    ax[0, 1].set_title("Test B: 3 days closed loop on RC model"); ax[0, 1].legend()
    ax[1, 1].step(hB, Qs); ax[1, 1].set_xlabel("hours")
    plt.tight_layout(); plt.savefig("results/mpc_offline.png", dpi=120); plt.show()