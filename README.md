# Economic MPC with Learned Residual Dynamics for Energy-Efficient Building Heating

**Mishal Ahamed Harlavi**, Polytechnique Montréal
IFT6162 Reinforcement Learning and Optimal Control (Prof. Pierre-Luc Bacon), Fall 2026

**Website (interactive results):** https://mishalahamed46-collab.github.io/ift6162-mpc-heating/

## What this project does

A large building is slow to heat (its time constant is about 27 hours), so a controller that plans ahead can save energy. This project compares three heating controllers on the [BOPTEST](https://ibpsa.github.io/project1-boptest/) building `singlezone_commercial_hydronic`, a university building in Copenhagen:

1. **Baseline:** the building's built-in rule-based controller.
2. **RC-MPC:** an economic model predictive controller. Every 15 minutes it plans the next 24 hours with a one-node RC model, applies the first step and plans again.
3. **Learned MPC:** the same MPC, with a linear correction learned from data added to the RC model's prediction.

The question: if a learned model predicts the building better, does the MPC make better heating decisions?

## Main results

All numbers are BOPTEST's official KPIs over the 14-day `peak_heat_day` test period (February), which was never used for fitting. The full table is in `results/kpi_table.csv`.

| Controller | Energy (kWh/m²) | vs baseline | Discomfort (K·h) | Peak heat (kW/m²) |
|---|---|---|---|---|
| Baseline | 3.322 | – | 0.122 | 0.0354 |
| RC-MPC, 0.5 K margin | 3.168 | −4.6% | 0.047 | 0.0374 |
| RC-MPC, 0.25 K margin | 3.076 | −7.4% | 0.143 | 0.0382 |
| Learned MPC (no solar), 0.5 K | 3.293 | −0.9% | 0.000 | 0.0430 |
| Learned MPC (no solar), 0.25 K | 3.193 | −3.9% | 0.175 | 0.0436 |

- RC-MPC uses 7.4% less energy than the baseline with similar discomfort, or 4.6% less energy with 61% less discomfort.
- The learned correction cuts the 24-hour prediction error from 1.64 K to 1.08 K, but the learned MPC saves less energy than RC-MPC at every margin.
- Take-home: judge a learned model by the decisions it makes in closed loop, not by its prediction accuracy.

## Method in brief

**Model.** Forward Euler of C dT/dt = UA (T_out − T) + Q at 15-minute steps:

T(k+1) = a·T(k) + b1·T_out(k) + b2·Q(k)

a, b1 and b2 are fitted by least squares on January data collected with random setpoints. This gives C ≈ 7.8 × 10⁸ J/K, UA ≈ 8.0 kW/K and τ = C/UA ≈ 27 h.

**MPC.** A linear program in CVXPY, solved every 15 minutes over a 24-hour horizon (96 steps):

- minimize: heat price × energy + ρ × comfort slack (ρ = 1000 €/K·h)
- subject to: the model, 0 ≤ Q ≤ Q_max (200 kW), and T ≥ BOPTEST's lower comfort bound + margin − slack
- The margin (0, 0.25 or 0.5 K) is added during occupied hours only.

The plan is sent to BOPTEST as a zone setpoint:

- 25 °C if the plan is full heat for the next hour,
- 15 °C if it is zero heat for the next hour,
- the planned temperature otherwise.

**Learned correction.** A linear term added to the RC prediction at every step:

correction = w1·ΔT + w2·Q_prev + w3·occupied + w4·sin(hour) + w5·cos(hour) + w6

The weights are fitted on 24-hour rollouts (multi-step least squares), the way the MPC uses the model. A one-step fit is shown for comparison: it drifts to about 2.2 K error at 12 hours. A first version also used solar radiation; it was dropped because January had too little sun to learn from.

## Repository layout

| File | What it does | Main outputs |
|---|---|---|
| `step1_baseline.py` | Runs the built-in controller and logs it | `data/baseline_log.csv`, `results/baseline_kpis.json`, `results/baseline_plot.png` |
| `check_reference.py` | Compares the baseline's first 48 h with BOPTEST's reference KPIs | Printout (exact match) |
| `step2_training_data.py` | Collects January data with random setpoints | `data/train_january.csv` |
| `check_1day.py` | Plots a 1-day trial to check that the setpoint override works | `results/check_1day.png` |
| `step3_fit_rc.py` | Fits the RC model and checks 24 h predictions on held-out days | `results/rc_params.json`, `results/rc_fit.png` |
| `check_solar.py` | Compares January and February solar radiation | Printout |
| `step4_mpc.py` | The MPC (`build_mpc`, `plan`, `setpoint_from_plan`) and offline tests | `results/mpc_offline.png` |
| `step5_mpc_boptest.py` | Runs an MPC in closed loop with BOPTEST | `data/mpc_<tag>_peak_heat_day.csv`, `results/mpc_<tag>_kpis.json` |
| `check_step5.py` | Plots the first 48 h of a closed-loop run | `results/check_step5.png` |
| `step6_learned.py` | Fits the learned correction (one-step vs multi-step) and validates it | `results/correction.json`, `results/learned_correction_nosolar.png` |
| `mpc_learned.py` | The MPC with the learned correction added to the model | used by step 5 with `--model learned` |
| `step7_results.py` | Collects all KPIs and draws the result plots | `results/kpi_table.csv`, `results/pareto.png`, `results/decisions.png`, `results/warmup_starts.csv` |
| `list_forecast_points.py` | Lists BOPTEST's available forecast variables | Printout |
| `tests/test_project.py` | 7 pytest tests | |
| `make_site_data.py` | Packs the run logs for the website | `site_data.json` |
| `index.html` | The project website | |

## How to reproduce

**1. Install**

```
pip install -r requirements.txt
```

**2. Start BOPTEST locally**

Run BOPTEST in Docker by following the [BOPTEST README](https://github.com/ibpsa/project1-boptest). The API should then be at `http://127.0.0.1:8000`.

**3. Run the pipeline**

Step 1 defaults to the public BOPTEST service and the `typical_heat_day` period, so set both explicitly:

```
python step1_baseline.py --url http://127.0.0.1:8000 --period peak_heat_day
python check_reference.py
python step2_training_data.py
python step3_fit_rc.py
python step4_mpc.py
python step6_learned.py
```

**4. Run the closed-loop tests**

Each run takes about 14 simulated days. The default margin is 0.5 K.

```
python step5_mpc_boptest.py --model rc                                # RC-MPC, 0.5 K
python step5_mpc_boptest.py --model rc --margin 0.25 --tag rc_m025
python step5_mpc_boptest.py --model rc --margin 0    --tag rc_m0
python step5_mpc_boptest.py --model learned --margin 0.5  --tag learned_nosolar_m05
python step5_mpc_boptest.py --model learned --margin 0.25 --tag learned_nosolar_m025
python step7_results.py
```

The "with solar" runs (`mpc_learned_*.csv`) used an earlier version of `step6_learned.py` that included solar radiation as a seventh feature. The current version fits the final model without solar.

**5. Run the tests**

```
python -m pytest -q
```

The 7 tests check:

- the fitted model is physically consistent (b1 ≈ 1 − a, plausible τ),
- forward Euler matches an exact ODE solution within 0.05 K over 24 h,
- the MPC plans no heat when comfort never binds,
- the MPC reports comfort violations when the heater is removed,
- a larger margin costs more energy,
- the plan-to-setpoint rule behaves as described.

## How the numbers were checked

- **Reproduced result:** the baseline's first 48 h match BOPTEST's stored reference KPIs exactly. Discomfort 0.12211 K·h, energy 0.56341 kWh/m², cost 0.04614 €/m², peak 0.02774 kW/m².
- **Unseen test period:** models are fitted on January days 1–20, validated on January days 21–25, and tested on the 14-day February period.
- **Independent scoring:** all reported scores are BOPTEST's own KPIs from its detailed simulation, never from the controller's model.
- **Reproducibility:** the simulator is deterministic and the training setpoints are seeded, so runs reproduce exactly.

## Limitations

- Simulation only: one building, one 14-day period, perfect weather forecasts.
- The MPC plans heat but can only send a setpoint. The building's local controller decides the actual heat, which can exceed the 200 kW planning limit. The resulting on/off heating raised peak demand by 6–8% for RC-MPC.
- The heat price is constant in this test case, so there is no cheap period to shift heating into.

## Next steps

- Retrain the correction on data from the MPC's own operation (DAgger-style), or fit it for the decision rather than for prediction.
- Size the margin from the model's uncertainty (chance constraints).
- Add a terminal value from dynamic programming and a peak-demand penalty.

## References

1. International Energy Agency, "Buildings," iea.org.
2. D. Blum et al., "Building optimization testing framework (BOPTEST) for simulation-based benchmarking of control strategies in buildings," *Journal of Building Performance Simulation*, 14(5), 586–610, 2021.
