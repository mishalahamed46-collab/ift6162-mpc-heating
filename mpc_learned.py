"""Controller #3 model: RC + learned correction (multi-step fitted weights from results/correction.json).
Same MPC as step 4 (degC, kW); only the prediction model changes. No solar feature (see step 6)."""
import json
import numpy as np, cvxpy as cp
import step4_mpc as M

C = json.load(open("results/correction.json"))
th = np.array(C["theta"])                 # [dT, Q_prev, occ, sin_h, cos_h, const]
w_dT, w_Q, th_x = th[0], th[1], th[2:]
N, DT = M.N, M.DT


def exog_matrix(t_start):
    """Forecastable features for steps 0..N-1, built exactly as in step 6."""
    tk = t_start + DT * np.arange(N)
    hour = (tk % 86400) / 3600
    occ = ((((tk // 86400) % 7) < 5) & (hour >= 7) & (hour < 19)).astype(float)
    return np.column_stack([occ, np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), np.ones(N)])


def build_mpc():
    T0, Tprev, Qprev = cp.Parameter(), cp.Parameter(1), cp.Parameter(1)   # degC, degC, kW
    To, lo, hi = cp.Parameter(N), cp.Parameter(N), cp.Parameter(N)
    X = cp.Parameter((N, 4))
    Q, T = cp.Variable(N), cp.Variable(N + 1)
    s = cp.Variable(N, nonneg=True)
    Tall, Qall = cp.hstack([Tprev, T]), cp.hstack([Qprev, Q])            # prepend T[-1], Q[-1]
    corr = w_dT * (Tall[1:N + 1] - Tall[0:N]) + w_Q * Qall[0:N] + X @ th_x  # learned correction (linear)
    cons = [T[0] == T0,
            T[1:] == M.a * T[:-1] + M.b1 * To + M.b2k * Q + M.c0 + corr,  # RC + correction
            Q >= 0, Q <= M.Q_MAX,
            T[1:] >= lo - s, T[1:] <= hi + s]
    cost = M.PRICE * cp.sum(Q) * DT / 3600 + M.RHO * cp.sum(s) * DT / 3600
    par = dict(T0=T0, Tprev=Tprev, Qprev=Qprev, To=To, lo=lo, hi=hi, X=X)
    return cp.Problem(cp.Minimize(cost), cons), par, Q, T


def plan(prob, par, Q, T, T_now_K, t_now, To_fc_K, lo_K, hi_K, T_prev_K, Q_prev_W, solar_Wm2=None):
    """solar_Wm2 is accepted for compatibility with step 5 but no longer used."""
    lo = np.asarray(lo_K, dtype=float) - 273.15
    hi = np.asarray(hi_K, dtype=float) - 273.15
    lo = np.where(lo > 16.0, lo + M.MARGIN, lo)                 # safety margin only when occupied
    par["T0"].value = float(T_now_K) - 273.15
    par["Tprev"].value = np.array([float(T_prev_K) - 273.15])
    par["Qprev"].value = np.array([float(Q_prev_W) / 1000])
    par["To"].value = np.asarray(To_fc_K, dtype=float) - 273.15
    par["lo"].value, par["hi"].value = lo, hi
    par["X"].value = exog_matrix(t_now)
    prob.solve()
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"MPC solve failed: {prob.status}")
    return Q.value, T.value, lo