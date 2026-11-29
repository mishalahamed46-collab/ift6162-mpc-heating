"""Tests: physical consistency, discretization, limiting cases, actuation logic.
Run from the repo root:  python -m pytest -q"""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # so relative data paths work
import step4_mpc as M

P = json.load(open("results/rc_params.json"))
C, UA, DT = P["C_J_per_K"], P["UA_W_per_K"], 900.0


def test_fit_is_physically_consistent():
    """Forward Euler implies b1 = 1 - a; the free fit should land close to it."""
    assert abs(P["b1"] - (1 - P["a"])) / (1 - P["a"]) < 0.10
    assert C > 0 and UA > 0


def test_time_constant_is_plausible():
    """Heavy building: tau between 1 h and 1 week, and much longer than the 15-min step."""
    tau = C / UA
    assert 3600 < tau < 7 * 86400
    assert tau > 20 * DT


def test_euler_matches_exact_ode():
    """24 h of C dT/dt = UA (To - T) + Q: forward Euler at 900 s vs an accurate ODE solver."""
    Q, To, T0 = 100e3, 0.0, 20.0
    T_e = [T0]
    for _ in range(96):
        T_e.append(T_e[-1] + DT / C * (UA * (To - T_e[-1]) + Q))
    sol = solve_ivp(lambda t, T: (UA * (To - T) + Q) / C, (0, 96 * DT), [T0],
                    t_eval=np.arange(97) * DT, rtol=1e-9, atol=1e-9)
    assert np.max(np.abs(np.array(T_e) - sol.y[0])) < 0.05     # K


def _plan(T_now_C=20.0, lo_C=None, hi_C=40.0, t_now=7 * 86400):
    prob, par, Q, T = M.build_mpc()
    To = np.full(M.N, 273.15)                                  # 0 degC outside
    lo = None if lo_C is None else np.full(M.N, lo_C + 273.15)
    hi = None if lo_C is None else np.full(M.N, hi_C + 273.15)
    return M.plan(prob, par, Q, T, T_now_C + 273.15, t_now, To, lo, hi)


def test_no_heat_when_comfort_is_always_satisfied():
    """Limiting case: a comfort band that is never binding -> the economic MPC uses zero heat."""
    Qp, Tp, lo = _plan(lo_C=5.0)
    assert np.allclose(Qp, 0, atol=1e-3)


def test_no_heater_means_no_heat_and_violations():
    """Limiting case: Q_max = 0 -> no heat is planned and the room falls below a 21 degC bound."""
    old = M.Q_MAX
    try:
        M.Q_MAX = 0.0
        Qp, Tp, lo = _plan(T_now_C=21.0, lo_C=21.0)
        assert np.allclose(Qp, 0, atol=1e-6)
        assert Tp[-1] < 21.0
    finally:
        M.Q_MAX = old


def test_bigger_margin_costs_more_energy():
    """Monotonicity: tightening the occupied bound (larger margin) never lowers planned energy."""
    old = M.MARGIN
    try:
        M.MARGIN = 0.0
        E0 = _plan()[0].sum()
        M.MARGIN = 1.0
        E1 = _plan()[0].sum()
        assert E1 > E0
    finally:
        M.MARGIN = old


def test_setpoint_rule():
    """Actuation mapping: sustained full heat -> 25 degC, sustained zero -> 15 degC, else track the plan."""
    Tp = np.full(M.N + 1, 21.0)
    full = np.full(M.N, M.Q_MAX)
    zero = np.zeros(M.N)
    mixed = np.r_[M.Q_MAX, 0.0, M.Q_MAX, 0.0, np.zeros(M.N - 4)]
    assert M.setpoint_from_plan(full, Tp) == 25.0 + 273.15
    assert M.setpoint_from_plan(zero, Tp) == 15.0 + 273.15
    assert M.setpoint_from_plan(mixed, Tp) == 21.0 + 273.15