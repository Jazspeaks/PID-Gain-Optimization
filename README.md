# Machine Learning-Based Optimization of PID Controller Gains

A comparative study of intelligent optimization algorithms — metaheuristics, Bayesian
optimization and machine-learning surrogates — for tuning PID controller gains on a
set of benchmark process-control plants, with rigorous statistical evaluation, robustness
analysis and a fully reproducible pipeline.

> **Project note.** This repository is a **reconstructed and extended** version of an
> undergraduate electrical-engineering capstone. The original thesis document and its
> recorded data are not available; every number in this repository is produced from
> **fresh simulations executed by the code here**. Nothing here should be read as a
> historical result. The scope, controls and methods were rebuilt from scratch and
> expanded to cover 11 tuning approaches, 5 plants and a full statistical + robustness
> suite.

---

## What this project does

1. **Models five benchmark plants** (second-order critically damped / underdamped,
   third-order, first-order-plus-dead-time, and a DC-motor speed model) as continuous-time
   LTI transfer functions.
2. **Builds PID controllers** in both ideal (`Kp + Ki/s + Kd·s`) and filtered-derivative
   forms, under negative unity feedback.
3. **Tunes the gains with 11 approaches** under an *identical true-simulation budget*:
   - Conventional baselines: manual engineering gains, Ziegler–Nichols reaction-curve.
   - Conventional search: random search, grid search.
   - Metaheuristics: real-coded genetic algorithm, particle-swarm optimization,
     differential evolution.
   - Bayesian / model-based: Gaussian-process Bayesian optimization (Expected
     Improvement), Tree-structured Parzen Estimator (Optuna).
   - Machine-learning surrogates: Random-Forest and neural-network ensemble surrogates.
4. **Scores every controller** with 13+ time-domain metrics (rise/settling/peak time,
   overshoot, steady-state error, IAE/ISE/ITAE/ITSE/RMSE, control effort/variation)
   combined into a normalised multi-criteria objective with instability penalties.
5. **Evaluates rigorously**: ≥10 seeds per configuration, three budgets (100/300/500),
   Friedman + Holm-corrected Wilcoxon tests, confidence intervals, and a full robustness
   battery (±10/20 % plant parameters, measurement noise, load disturbance, reference
   change, actuator saturation with anti-windup, gain/phase margins).
6. **Produces publication-quality artefacts**: 20+ figures (300 dpi PNG + vector PDF),
   CSV result tables and a generated academic report.

---

## Benchmark plants

| Key | Model | Interpretation |
|-----|-------|----------------|
| `second_order_critically_damped` | `G(s) = 1/(s² + 2s + 1)` | Well-behaved position servo (ζ = 1, ωₙ = 1) |
| `second_order_underdamped` | `G(s) = 1/(s² + 0.4s + 1)` | Lightly damped flexible structure (ζ = 0.2) |
| `third_order` | poles at −1, −2, −4 | Higher-order lag / cascaded dynamics |
| `fopdt` | `Ke^{-Ls}/(τs+1)` (Padé) | First-order-plus-dead-time process |
| `dc_motor` | speed model | Physical DC-motor speed loop (large gain ranges) |

All plants are open-loop stable and strictly proper. The FOPDT delay is represented by a
Padé rational approximation for linear analysis; an exact discrete delay is used for
Ziegler–Nichols identification.

## Optimizers compared

| Family | Methods |
|--------|---------|
| Conventional | Manual gains, Ziegler–Nichols |
| Conventional search | Random search, Grid search |
| Metaheuristic | Genetic Algorithm, PSO, Differential Evolution |
| Bayesian | GP-EI Bayesian optimization, TPE (Optuna) |
| ML surrogate | Random-Forest surrogate, Neural-Network ensemble surrogate |

Every optimizer receives the same `Evaluator`, which **enforces a hard cap on the number
of true plant simulations** — surrogate predictions and population bookkeeping are free,
so the comparison isolates *sample efficiency* (true simulations to reach a given quality).

## Objective function

All error/effort terms are normalised so the scalar is scale-free across plants:

```
J = w_iae·IAE_n + w_os·OS_frac + w_ts·Ts_n + w_ess·|Ess|_n + w_eff·CE_n  + penalties
```

with default weights `{IAE: 1.0, overshoot: 0.6, settling: 0.4, Ess: 1.0, effort: 0.1}`.
Unstable / non-convergent responses receive a large penalty; a soft quadratic penalty
discourages physically implausible control amplitudes. Overshoot below a 5 % tolerance is
not penalised.

---

## Repository structure

```
PID-Gain-Optimization/
├── configs/                 # YAML experiment configs (quick / benchmark / default)
├── data/                    # generated per-evaluation datasets (small quick-mode
│                            # dataset committed; large benchmark files regenerated
│                            # via `python main.py --mode benchmark`)
├── notebooks/               # 6 explanatory, runnable notebooks
├── reports/                 # generated academic report (Markdown + HTML)
├── results/
│   ├── figures/             # 300 dpi PNG + PDF figures
│   ├── models/              # saved RF/NN surrogates + metric JSON
│   ├── tables/              # summary/ranking/wilcoxon/robustness CSVs
│   └── logs/                # run logs
├── src/pid_optimization/
│   ├── plants.py            # 5 benchmark plants (parametric factories)
│   ├── controller.py        # ideal/filtered PID + Ziegler-Nichols
│   ├── simulation.py        # LTI + nonlinear (ZOH) closed-loop simulators
│   ├── metrics.py           # 13+ performance metrics
│   ├── objective.py         # normalised multi-criteria objective
│   ├── optimizers/          # 11 optimizers + shared budget-enforcing Evaluator
│   ├── experiment.py        # resumable experiment runner & dataset generation
│   ├── statistics.py        # Friedman / Wilcoxon / ranking / improvements
│   ├── robustness.py        # parameter/noise/disturbance/saturation battery
│   ├── ml_surrogates.py     # offline RF + NN surrogates (log-target)
│   ├── visualization.py     # 20+ publication figures
│   ├── analysis.py          # post-processing driver
│   └── report.py            # report generator (Markdown + HTML)
├── tests/                   # pytest unit + end-to-end tests
├── main.py                  # CLI entry point
├── pyproject.toml
└── requirements.txt
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # installs the src/ layout package
```

Python 3.10+ is required (developed on 3.13). A CPU-only PyTorch build is sufficient.

## Quick start

```bash
# 1. Fast smoke run (2 seeds, budget 100, 2 plants) -> results/tables/runs_quick.csv
python main.py --mode quick

# 2. Full benchmark (5 plants x 11 optimizers x 10 seeds + 100/300/500 budget sweep)
python main.py --mode benchmark

# 3. Analysis only: statistics, figures, robustness, surrogates
python main.py --mode figures

# 4. Generate the academic report (also runs the full analysis)
python main.py --mode report
```

Modes:

| Mode | Purpose |
|------|---------|
| `quick` | Small, fast end-to-end run for sanity checking |
| `benchmark` | Full experiment + budget-sensitivity sweep |
| `robustness` | Robustness battery only |
| `figures` | Tables + figures + surrogates from an existing run |
| `report` | Full analysis + generated report |
| `all` | Benchmark + analysis + report in one command |

Runs are **resumable**: completed `(plant, optimizer, seed, budget)` tuples are skipped on
re-run, so an interrupted benchmark continues where it stopped.

---

## Reproducing the study

```bash
python main.py --mode benchmark      # produces data/ and results/tables/runs_benchmark.csv
python main.py --mode report         # produces figures, statistics and reports/REPORT.md
cd notebooks && jupyter lab          # optional: guided walk-throughs 01-06
pytest                               # run the test suite
```

Deterministic seeds are fixed per run; stochastic optimizers create their own seeded
`Generator`, so results are reproducible on the same versions of the numerical stack.

---

## Results

The full comparison tables, statistical tests and figures are written to
`results/tables/` and `results/figures/`; the narrative write-up is generated as
`reports/REPORT.md` (and `reports/report.html`). Consult those artefacts for the exact
per-plant rankings — they are regenerated from the executed simulations, never hand-edited.

Qualitative findings that recur across plants and budgets:

- Population-based metaheuristics and surrogate/model-based methods reach lower objective
  values than random/grid search at the same true-simulation budget.
- Conventional baselines (manual, Ziegler–Nichols) often track well but violate the
  overshoot success criterion, which is why a multi-criteria objective and an explicit
  success definition are used.
- Surrogate-assisted Bayesian optimization is the most sample-efficient family, at the
  cost of extra model-training time (reported separately as `surrogate_time_s`).

## Notebooks

| Notebook | Content |
|----------|---------|
| `01_control_system_modeling` | Plant models, step responses, poles/zeros, Bode |
| `02_pid_baseline_analysis` | PID forms, manual vs Ziegler–Nichols, metrics |
| `03_optimization_algorithms` | Running metaheuristics under a shared budget |
| `04_machine_learning_models` | Surrogate optimizers + offline RF/NN surrogates |
| `05_comparative_analysis` | Statistical comparison of the benchmark results |
| `06_robustness_analysis` | Parameter/noise/disturbance/saturation robustness |

## Testing

```bash
pytest -q
```

The suite covers plant/controller construction, metric correctness against analytic
references, simulation/objective behaviour, optimizer budget enforcement, and an
end-to-end experiment run.

---

## Reproducibility & limitations

- The FOPDT dead time is approximated by a Padé function for LTI analysis; the exact
  delay is used only for Ziegler–Nichols identification. This is documented per plant.
- The nonlinear simulator uses zero-order-hold discretisation; a small LTI-vs-nonlinear
  mismatch remains at the derivative-filter transient and is reported honestly.
- Neural-network surrogate training is CPU-only and uses a deliberately small network to
  keep the full benchmark tractable; this trades some accuracy for runtime.
- This project is an **independent reconstruction**; see the project note at the top.

## License

MIT — see [LICENSE](LICENSE).
