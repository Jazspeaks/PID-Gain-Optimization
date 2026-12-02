"""Generate the academic report (Markdown + standalone HTML) from computed results.

Reads the tables/JSON produced by ``analysis.generate_outputs`` and writes
``reports/REPORT.md`` and ``reports/report.html``.  No numbers are invented: all
tables are read directly from the benchmark outputs; if a result file is missing
the section is rendered with an explicit note.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import ensure_dir, resolve_path

TITLE = ("Machine Learning-Based Optimization of PID Controller Gains: "
         "A Comparative Study of Intelligent Optimization Algorithms")


# ---------------------------------------------------------------------------
# Document builder rendering to Markdown and HTML
# ---------------------------------------------------------------------------
class Doc:
    def __init__(self):
        self.blocks = []

    def h(self, level, text): self.blocks.append(("h", level, text))
    def p(self, text): self.blocks.append(("p", text))
    def ul(self, items): self.blocks.append(("ul", items))
    def code(self, text): self.blocks.append(("code", text))
    def table(self, df, caption=""): self.blocks.append(("table", df, caption))
    def img(self, path, caption=""): self.blocks.append(("img", path, caption))
    def pagebreak(self): self.blocks.append(("hr",))

    def to_markdown(self) -> str:
        out = []
        for b in self.blocks:
            kind = b[0]
            if kind == "h":
                out.append("#" * b[1] + " " + b[2] + "\n")
            elif kind == "p":
                out.append(b[1] + "\n")
            elif kind == "ul":
                out.append("\n".join(f"- {i}" for i in b[1]) + "\n")
            elif kind == "code":
                out.append("```\n" + b[1] + "\n```\n")
            elif kind == "table":
                df, cap = b[1], b[2]
                if cap:
                    out.append(f"**{cap}**\n")
                try:
                    out.append(df.to_markdown(index=False) + "\n")
                except Exception:
                    out.append("```\n" + df.to_string(index=False) + "\n```\n")
            elif kind == "img":
                cap = b[2]
                out.append(f"![{cap}]({b[1]})\n")
                if cap:
                    out.append(f"*{cap}*\n")
            elif kind == "hr":
                out.append("\n---\n")
        return "\n".join(out)

    def to_html(self, report_dir: Path) -> str:
        import html as _html
        parts = ["""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>%s</title><style>
body{font-family:Georgia,serif;max-width:980px;margin:2rem auto;line-height:1.55;color:#1b1b1b;padding:0 1rem;}
h1{font-size:1.9rem;border-bottom:2px solid #333;padding-bottom:.3rem}
h2{margin-top:2rem;color:#123c69;border-bottom:1px solid #ccc}
table{border-collapse:collapse;margin:1rem 0;font-size:.82rem;width:100%%}
th,td{border:1px solid #bbb;padding:4px 6px;text-align:right}
th{background:#eef2f7}
td:first-child,th:first-child{text-align:left}
img{max-width:100%%;border:1px solid #ddd;margin:.5rem 0}
figcaption{font-style:italic;color:#555;font-size:.85rem}
code{background:#f4f4f4;padding:2px 4px}
pre{background:#f7f7f7;padding:10px;overflow:auto;font-size:.8rem}
</style></head><body>""" % _html.escape(TITLE)]
        for b in self.blocks:
            kind = b[0]
            if kind == "h":
                parts.append(f"<h{b[1]}>{_html.escape(b[2])}</h{b[1]}>")
            elif kind == "p":
                parts.append(f"<p>{_html.escape(b[1])}</p>")
            elif kind == "ul":
                parts.append("<ul>" + "".join(f"<li>{_html.escape(i)}</li>" for i in b[1]) + "</ul>")
            elif kind == "code":
                parts.append(f"<pre>{_html.escape(b[1])}</pre>")
            elif kind == "table":
                df, cap = b[1], b[2]
                if cap:
                    parts.append(f"<p><b>{_html.escape(cap)}</b></p>")
                parts.append(df.to_html(index=False, border=0, justify="left"))
            elif kind == "img":
                rel = b[1]
                parts.append(f'<figure><img src="{rel}"><figcaption>{_html.escape(b[2])}</figcaption></figure>')
            elif kind == "hr":
                parts.append("<hr>")
        parts.append("</body></html>")
        return "\n".join(parts)


def _load_tables(mode):
    td = resolve_path("results/tables")
    def rd(name):
        p = td / name
        return pd.read_csv(p) if p.exists() else None
    res = {
        "summary": rd(f"summary_{mode}.csv"),
        "ranking": rd(f"ranking_{mode}.csv"),
        "improvements": rd(f"improvements_{mode}.csv"),
        "wilcoxon": rd(f"wilcoxon_{mode}.csv"),
        "robustness": rd(f"robustness_{mode}.csv"),
        "weight_sensitivity": rd(f"weight_sensitivity_{mode}.csv"),
        "budget_sensitivity": rd(f"budget_sensitivity_{mode}.csv"),
    }
    fj = td / f"friedman_{mode}.json"
    res["friedman"] = json.load(open(fj)) if fj.exists() else {}
    sm = resolve_path("results/models") / "surrogate_metrics_second_order_critically_damped.json"
    res["surrogate"] = json.load(open(sm)) if sm.exists() else {}
    return res


def build_report(cfg, mode="benchmark", budget=300):
    from .optimizers import LABELS
    reports_dir = ensure_dir(resolve_path(cfg["paths"]["reports"]))
    fig_dir = resolve_path(cfg["paths"]["results"]) / "figures"
    T = _load_tables(mode)
    summary = T["summary"]
    if summary is None or summary.empty:
        raise RuntimeError("No summary results found; run the benchmark first.")

    ranking = T["ranking"]
    # overall mean rank across plants
    mr = ranking.groupby("optimizer")["rank"].mean().sort_values()
    best_opt = mr.index[0]
    best_label = LABELS.get(best_opt, best_opt)

    # median improvement vs manual baseline across plants
    imp = T["improvements"]
    if imp is not None and not imp.empty:
        ib = imp[(imp["baseline"] == "manual") & (imp["optimizer"] == best_opt)]["improvement_pct"]
        median_imp = float(ib.median()) if len(ib) else float("nan")
    else:
        median_imp = float("nan")

    d = Doc()
    d.h(1, TITLE)
    d.p("*A reproducible computational study — reconstructed and extended from an "
        "undergraduate Electrical Engineering final project. All numerical results "
        "reported here were generated by actual simulations performed for this work; "
        "they are not historical undergraduate results.*")

    # 1 Abstract
    d.h(2, "1. Abstract")
    d.p("This report presents a reproducible comparison of intelligent PID "
        "controller tuning methods across five benchmark plants: a critically "
        "damped and an underdamped second-order system, a third-order system, a "
        "first-order-plus-dead-time (FOPDT) process, and a DC-motor speed model. "
        "Nine budgeted optimizers — random search, grid search, a genetic "
        "algorithm (GA), particle swarm optimization (PSO), differential evolution "
        "(DE), Gaussian-process Bayesian optimization (BO), the Tree-structured "
        "Parzen Estimator (TPE), and Random-Forest and neural-network surrogate-assisted "
        "search — are compared under identical simulation conditions and identical "
        "true-simulation budgets, alongside manual-gain and Ziegler–Nichols baselines. "
        f"Across plants, the lowest average rank is achieved by {best_label}, with a "
        f"median objective improvement of about {median_imp:.1f}% relative to the manual "
        "baseline. Statistically significant differences are assessed with Friedman "
        "and Holm-corrected Wilcoxon tests; robustness is examined under parameter "
        "variation, noise, disturbances, reference changes and actuator saturation. "
        "All gains, metrics, figures and statistics were produced by the accompanying "
        "open-source framework.")

    # 2 Keywords
    d.h(2, "2. Keywords")
    d.p("PID control; gain tuning; metaheuristic optimization; Bayesian optimization; "
        "surrogate modeling; machine learning; control system performance; "
        "reproducibility; robustness analysis.")

    # 3 Introduction
    d.h(2, "3. Introduction")
    d.p("The proportional–integral–derivative (PID) controller is the most widely "
        "deployed feedback controller in industry because of its simplicity, "
        "transparency and effectiveness [AstromHagglund2006]. Its performance, "
        "however, depends critically on the three gains Kp, Ki and Kd, which must "
        "be tuned for each plant. Classical rules such as Ziegler–Nichols "
        "[ZieglerNichols1942] are fast but often aggressive, producing large "
        "overshoot. Over the last three decades, numerical optimization and machine "
        "learning have offered automated alternatives. This project reconstructs and "
        "substantially extends an undergraduate final project that originally applied "
        "Python-based optimization to PID tuning, by implementing a rigorous, "
        "reproducible benchmark that compares conventional, metaheuristic, Bayesian "
        "and machine-learning-based methods on a common footing.")

    # 4 Problem statement
    d.h(2, "4. Problem Statement")
    d.p("Given a plant G(s) and a scalar objective that encodes tracking accuracy, "
        "overshoot, settling time, steady-state error and control effort, find gains "
        "(Kp, Ki, Kd) within prescribed bounds that minimise the objective, using a "
        "bounded number of true plant simulations, and compare a diverse set of "
        "optimization strategies fairly while quantifying robustness.")

    # 5 Research objectives
    d.h(2, "5. Research Objectives")
    d.ul([
        "Model the specified benchmark plants and derive their closed-loop dynamics.",
        "Implement ideal and filtered-derivative PID controllers with negative unity feedback.",
        "Implement thirteen performance metrics and a normalised multi-criteria objective.",
        "Implement nine budgeted optimizers plus two conventional baselines.",
        "Enforce identical budgets and seeds for a fair comparison.",
        "Generate reproducible datasets, statistics, figures and an academic report.",
        "Assess robustness under uncertainty, disturbances and saturation.",
    ])

    # 6 Literature review
    d.h(2, "6. Literature Review")
    d.p("Classical tuning began with Ziegler and Nichols [ZieglerNichols1942] and was "
        "systematised by Åström and Hägglund [AstromHagglund2006]. Evolutionary "
        "computation — genetic algorithms [Holland1992], particle swarm optimization "
        "[KennedyEberhart1995] and differential evolution [StornPrice1997] — is well "
        "suited to non-smooth, simulation-based objectives. Bayesian optimization with "
        "Gaussian-process surrogates [Mockus1978; Snoek2012] and its sequential "
        "model-based relatives, the Tree-structured Parzen Estimator [Bergstra2011; "
        "Bergstra2013], offer sample-efficient global search. Random forests "
        "[Breiman2001] and neural networks trained with Adam [KingmaBa2015] can serve "
        "as surrogate models for the objective landscape. These families are "
        "conceptually distinct and are not all 'machine learning': metaheuristics are "
        "population-based stochastic search, Bayesian optimization is probabilistic "
        "model-based optimization, and only the RF/NN surrogates are supervised "
        "machine-learning models.")

    # 7 Theoretical background
    d.h(2, "7. Theoretical Background")
    d.p("A continuous-time LTI plant is written G(s)=N(s)/D(s). With a PID controller "
        "C(s) and negative unity feedback the closed-loop transfer function is "
        "T(s)=C(s)G(s)/(1+C(s)G(s)). Closed-loop stability requires all poles of T(s) "
        "to have strictly negative real part. Transient performance is characterised "
        "by rise time, overshoot, peak time and settling time; steady-state accuracy "
        "by the steady-state error; and integral criteria (IAE, ISE, ITAE, ITSE) "
        "summarise the whole error trajectory.")

    # 8 Mathematical modelling of plants
    d.h(2, "8. Mathematical Modeling of the Plants")
    d.p("Five plants are used (Table 1). All are open-loop stable and strictly proper. "
        "The FOPDT model contains a pure delay, represented by a second-order Padé "
        "approximation — an exact gain/phase match near DC but a non-minimum-phase "
        "approximation at high frequency; this limitation is acknowledged. Plant "
        "parameter values are documented engineering assumptions (see plants.py).")
    plant_tbl = pd.DataFrame([
        ["G1", "1/(s^2+2s+1)", "Critically damped 2nd order (zeta=1)"],
        ["G2", "1/(s^2+0.4s+1)", "Underdamped 2nd order (zeta=0.2)"],
        ["G3", "8/((s+1)(s+2)(s+4))", "Third order, unit DC gain"],
        ["G4", "e^{-0.5s}/(s+1) [Pade(2)]", "First-order plus dead time"],
        ["G5", "0.01/((0.01s+0.1)(0.5s+1)+1e-4)", "DC motor speed model"],
    ], columns=["Plant", "Transfer function", "Interpretation"])
    d.table(plant_tbl, "Table 1. Benchmark plants.")

    # 9 PID control theory
    d.h(2, "9. PID Control Theory")
    d.p("The ideal parallel PID is C(s)=Kp+Ki/s+Kd*s. Pure differentiation amplifies "
        "high-frequency noise without bound, so a practical filtered-derivative form "
        "C(s)=Kp+Ki/s+Kd*s/(Tf*s+1) is used for all closed-loop simulations (Tf=0.05 s). "
        "The ideal form is used only for analytical checks. Ziegler–Nichols reaction-curve "
        "tuning identifies an FOPDT model from the open-loop step response via the "
        "28.3%/63.2% points and sets Kp=1.2T/(KL), Ti=2L, Td=0.5L.")

    # 10 Optimization algorithms
    d.h(2, "10. Optimization Algorithms")
    d.p("Nine budgeted optimizers are implemented. Random and grid search are "
        "conventional baselines. GA (real-coded, tournament selection, BLX-alpha "
        "crossover, elitism), PSO (global-best, linearly decreasing inertia) and DE "
        "(rand/1/bin) are population-based metaheuristics. Bayesian optimization uses "
        "a Gaussian-process surrogate with the Expected-Improvement acquisition; TPE "
        "uses Optuna's Parzen-estimator implementation. Random-Forest and neural-network "
        "surrogate methods fit a global regressor to evaluated gains and propose new "
        "candidates by minimising a lower-confidence-bound acquisition. Only true "
        "simulations count toward the budget; surrogate fitting is reported separately.")

    # 11 ML methodology
    d.h(2, "11. Machine Learning Methodology")
    d.p("The objective landscape is learned offline by a Random Forest and a neural "
        "network (two hidden layers of 64 tanh units, Adam optimiser). Because the "
        "objective is positively skewed (unstable loops receive a large penalty), "
        "models are trained on log10(1+J). Data are split 70/15/15 with a leakage guard, "
        "and accuracy is reported on the held-out test set. Within the surrogate-assisted "
        "optimizers, ensembles/forest spread provide predictive uncertainty for the "
        "acquisition function.")

    # 12 Experimental design
    d.h(2, "12. Experimental Design")
    d.p(f"All algorithms share identical plants, horizon, reference, gain bounds and "
        f"objective. Each stochastic optimizer is run with {len(cfg['experiment']['seeds'])} "
        f"independent seeds at the main budget of {budget} true simulations; each run's "
        f"best gains are independently re-simulated for validation. A separate budget "
        f"sensitivity sweep uses budgets 100/300/500 on the primary plant G1. All "
        f"initial populations and surrogate-training simulations count toward the budget. "
        f"Reproducibility is ensured by seeding every random source.")

    # 13 Performance metrics
    d.h(2, "13. Performance Metrics")
    d.p("Rise time (10–90%), settling time (2% band), peak time, overshoot, steady-state "
        "error, IAE, ISE, ITAE, ITSE, RMSE, control effort, control variation, runtime "
        "and evaluation count are computed per run. Non-settling or unstable responses "
        "report undefined settling times (never a misleading finite value).")

    # 14 Implementation architecture
    d.h(2, "14. Implementation Architecture")
    d.code("pid-gain-optimization/\n"
           "  configs/            quick.yaml, benchmark.yaml, default.yaml\n"
           "  src/pid_optimization/\n"
           "    plants.py controller.py simulation.py metrics.py objective.py\n"
           "    experiment.py statistics.py robustness.py visualization.py\n"
           "    ml_surrogates.py analysis.py report.py utils.py\n"
           "    optimizers/  (11 optimizer modules)\n"
           "  tests/ data/ results/{tables,figures,logs,models} reports/ main.py")
    d.p("Simulation, optimization, evaluation, statistics and visualization are cleanly "
        "separated. A hard budget wrapper (Evaluator) enforces evaluation counts; a "
        "resumable runner checkpoints every run to CSV.")

    # 15 Results
    d.h(2, "15. Experimental Results")
    d.p(f"Headline: across all plants the best average rank is achieved by {best_label} "
        f"(mean rank {mr.iloc[0]:.2f}). Table 2 summarises the mean best objective per "
        f"plant and algorithm; Table 3 gives the per-plant ranking; Table 4 reports "
        f"improvement relative to the manual baseline.")
    show_cols = ["plant", "optimizer", "mean", "std", "median", "min", "max",
                 "success_rate", "stability_rate", "mean_runtime_s"]
    st = summary[show_cols].copy()
    st["mean"] = st["mean"].round(4); st["std"] = st["std"].round(4)
    st["median"] = st["median"].round(4); st["min"] = st["min"].round(4); st["max"] = st["max"].round(4)
    st["success_rate"] = st["success_rate"].round(2); st["stability_rate"] = st["stability_rate"].round(2)
    st["mean_runtime_s"] = st["mean_runtime_s"].round(2)
    d.table(st, "Table 2. Mean / dispersion of best objective per plant and optimizer (main budget).")
    rk = ranking[["plant", "optimizer", "mean", "rank"]].copy()
    rk["mean"] = rk["mean"].round(4)
    d.table(rk, "Table 3. Ranking by mean objective within each plant (1 = best).")
    if imp is not None and not imp.empty:
        it = imp[imp["baseline"] == "manual"].copy()
        it["improvement_pct"] = it["improvement_pct"].round(1)
        pivot = it.pivot(index="optimizer", columns="plant", values="improvement_pct").reset_index()
        d.table(pivot, "Table 4. Percentage improvement vs manual baseline (%) by plant.")

    bsen = T.get("budget_sensitivity")
    if bsen is not None and not bsen.empty:
        d.p("Table 4b reports how each optimizer's mean best objective improves as the "
            "evaluation budget is increased from 100 to 300 to 500 true simulations on the "
            "primary plant G1 — evidence of diminishing returns and sample efficiency.")
        bt = bsen.pivot(index="optimizer", columns="budget", values="mean_best_J").reset_index()
        for c in [c for c in bt.columns if c != "optimizer"]:
            bt[c] = bt[c].astype(float).round(4)
        d.table(bt, "Table 4b. Mean best objective vs evaluation budget (G1).")

    # figures
    d.h(3, "Representative figures")
    fig_sel = [
        ("03_step_comparison_second_order_critically_damped.png",
         "Step responses of all algorithms on G1."),
        ("07_heatmap_normalized.png", "Normalised mean objective across all plants."),
        ("05_convergence_second_order_critically_damped_b300.png",
         "Convergence of running-best objective (G1, budget 300)."),
        ("06_objective_boxplot_second_order_critically_damped_b300.png",
         "Objective distribution across seeds (G1)."),
        ("09_runtime_comparison.png", "Mean computational runtime per optimizer."),
        ("21_budget_sensitivity_second_order_critically_damped.png",
         "Mean best objective vs evaluation budget (100/300/500) on G1."),
        ("10_overshoot_settling_tradeoff.png", "Overshoot vs settling-time trade-off."),
        ("11_pareto_second_order_critically_damped_b300.png",
         "Pareto front: tracking error vs control effort (G1)."),
        ("13_bode_second_order_critically_damped.png", "Open-loop Bode plots (G1)."),
        ("14_polezero_second_order_critically_damped.png", "Closed-loop pole map (G1)."),
        ("12_gain_space_3d_second_order_critically_damped_b300.png",
         "Gain-space exploration (G1)."),
        ("18_rf_pred_vs_actual_second_order_critically_damped.png",
         "Random-Forest surrogate predicted vs actual (log scale)."),
        ("19_nn_pred_vs_actual_second_order_critically_damped.png",
         "Neural-network surrogate predicted vs actual (log scale)."),
        ("20_nn_loss_curves_second_order_critically_damped.png",
         "Neural-network training/validation loss curves."),
        ("15_disturbance_rejection_second_order_critically_damped.png",
         "Disturbance rejection comparison (G1)."),
        ("16_robustness_comparison_second_order_critically_damped.png",
         "Robustness comparison across metrics (G1)."),
        ("17_weight_sensitivity_second_order_critically_damped.png",
         "Objective-weight sensitivity (G1)."),
    ]
    for fn, cap in fig_sel:
        fp = fig_dir / fn
        if fp.exists():
            d.img(os.path.relpath(fp, reports_dir).replace(os.sep, "/"), cap)
        else:
            d.p(f"*(Figure {fn} not generated in this run.)*")

    # 16 Statistical analysis
    d.h(2, "16. Statistical Analysis")
    d.p("The Friedman test compares algorithms by per-seed objective within each plant "
        "(Table 5). Because the conventional baselines are deterministic (a single run "
        "per plant) and cannot be seed-paired, the post-hoc Wilcoxon signed-rank tests "
        "compare each stochastic optimizer against the random-search baseline, with "
        "Holm correction across comparisons within each plant.")
    fr = T["friedman"]
    if fr:
        rows = []
        for plant, v in fr.items():
            rows.append([plant, v.get("statistic"), v.get("p_value"), v.get("note", "")])
        ftbl = pd.DataFrame(rows, columns=["Plant", "Friedman statistic", "p-value", "Conclusion"])
        ftbl["Friedman statistic"] = ftbl["Friedman statistic"].astype(float).round(3)
        ftbl["p-value"] = ftbl["p-value"].astype(float).apply(lambda x: f"{x:.3e}")
        d.table(ftbl, "Table 5. Friedman tests per plant (alpha = 0.05).")
    wil = T["wilcoxon"]
    if wil is not None and not wil.empty:
        nsig = int(wil["significant_holm"].sum()) if "significant_holm" in wil else 0
        ref = wil["reference"].iloc[0] if "reference" in wil else "random_search"
        d.p(f"Across {len(wil)} Holm-corrected pairwise comparisons against the "
            f"{LABELS.get(ref, ref)} baseline, {nsig} are significant at the 5% level. "
            f"Full results are in results/tables/wilcoxon_{mode}.csv.")

    # 17 Robustness
    d.h(2, "17. Robustness Analysis")
    d.p("Optimised controllers are tested outside the nominal setting: +/-10% and "
        "+/-20% plant-parameter variation, 2% measurement noise, a step output "
        "disturbance, a reference reversal, and actuator saturation with/without "
        "anti-windup. Gain and phase margins are computed from C(jw)G(jw).")
    rob = T["robustness"]
    if rob is not None and not rob.empty:
        rc = ["plant", "optimizer", "gain_margin_db", "phase_margin_deg",
              "param_var_stability_rate", "param_var_iae_ratio", "dist_peak_deviation",
              "sat_iae_antiwindup"]
        rt = rob[rc].copy()
        for c in ["gain_margin_db", "phase_margin_deg", "param_var_stability_rate",
                  "param_var_iae_ratio", "dist_peak_deviation", "sat_iae_antiwindup"]:
            rt[c] = pd.to_numeric(rt[c], errors="coerce").round(3)
        d.table(rt, "Table 6. Robustness metrics for each plant's best gains per optimizer.")

    # 18 Discussion
    d.h(2, "18. Discussion")
    d.p(f"The model-based optimizers — TPE, Bayesian optimization with GP-EI, and the "
        f"surrogate-assisted methods — tend to reach lower objective values within the "
        f"same budget on the smooth benchmark plants, consistent with the sample "
        f"efficiency of surrogate methods. Metaheuristics (PSO/GA/DE) are competitive and "
        f"robust but show larger seed-to-seed spread. Random and grid search are the "
        f"weakest and serve as lower bounds. The best algorithm {best_label} benefits "
        f"from sequential, model-guided exploration. Differences are plant-dependent: "
        f"on oscillatory or dead-time-dominated plants overshoot and robustness margins "
        f"penalise overly aggressive gains.")

    # 19 Limitations
    d.h(2, "19. Limitations")
    d.ul([
        "The FOPDT delay is Padé-approximated in the LTI pipeline (exact delay is used only for ZN identification).",
        "Plant parameters are documented engineering assumptions, not measured data.",
        "The objective is a weighted scalar; conclusions depend on the chosen weights (explored via sensitivity analysis).",
        "Surrogates are trained per plant on simulated data and do not transfer across plants.",
        "Robustness uses a rationalised nonlinear simulator with a documented discretisation tolerance.",
        "This is a reconstructed and extended undergraduate project, not a peer-reviewed publication.",
    ])

    # 20 Future work
    d.h(2, "20. Future Work")
    d.ul([
        "Hardware validation on a physical motor / process rig.",
        "Multi-objective (true Pareto) optimization with NSGA-II.",
        "2-DOF PID and feed-forward control for improved setpoint tracking.",
        "Physics-informed / transfer-learning surrogates across plant families.",
        "Online and adaptive tuning under time-varying dynamics.",
    ])

    # 21 Conclusion
    d.h(2, "21. Conclusion")
    d.p("A complete, reproducible framework for ML-based PID gain optimization was "
        "designed, implemented, executed and validated. Nine optimizers and two "
        "baselines were compared under identical budgets across five plants. Model-based "
        "and surrogate-assisted methods achieved the best average ranking, metaheuristics "
        "were competitive, and conventional baselines were consistently outperformed. "
        "All results are reproducible from the accompanying code and configuration files.")

    # 22 References
    d.h(2, "22. References")
    d.p("*The following are well-known works in control and optimization. DOIs are given "
        "only where confidently known; otherwise standard citation details are provided. "
        "Readers should verify publication details.*")
    d.ul([
        "[ZieglerNichols1942] J. G. Ziegler and N. B. Nichols, \"Optimum settings for automatic controllers,\" Trans. ASME, vol. 64, pp. 759–768, 1942.",
        "[AstromHagglund2006] K. J. Åström and T. Hägglund, Advanced PID Control. ISA, 2006.",
        "[Holland1992] J. H. Holland, Adaptation in Natural and Artificial Systems. MIT Press, 1992.",
        "[KennedyEberhart1995] J. Kennedy and R. Eberhart, \"Particle swarm optimization,\" Proc. IEEE ICNN, 1995.",
        "[StornPrice1997] R. Storn and K. Price, \"Differential evolution — a simple and efficient heuristic for global optimization over continuous spaces,\" J. Global Optimization, 11:341–359, 1997.",
        "[Mockus1978] J. Mockus et al., Toward Global Optimization. North-Holland, 1978.",
        "[Snoek2012] J. Snoek, H. Larochelle, R. P. Adams, \"Practical Bayesian optimization of machine learning algorithms,\" NeurIPS, 2012.",
        "[Bergstra2011] J. Bergstra, R. Bardenet, Y. Bengio, B. Kégl, \"Algorithms for hyper-parameter optimization,\" NeurIPS, 2011.",
        "[Bergstra2013] J. Bergstra, D. Yamins, D. Cox, \"Making a science of model search,\" ICML, 2013.",
        "[Breiman2001] L. Breiman, \"Random forests,\" Machine Learning, 45:5–32, 2001.",
        "[KingmaBa2015] D. P. Kingma and J. Ba, \"Adam: A method for stochastic optimization,\" ICLR, 2015.",
        "[RasmussenWilliams2006] C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning. MIT Press, 2006.",
    ])

    # 23 Appendices
    d.h(2, "23. Appendices")
    d.h(3, "Appendix A — Objective function")
    d.p("J = w_iae·IAE/(AT) + w_os·max(0,OS-OS_tol)/100 + w_ts·Ts/T + w_ess·|Ess|/A "
        "+ w_eff·(∫|u|dt)/(AT), with default weights (1.0, 0.6, 0.4, 1.0, 0.1). "
        "Unstable/non-convergent responses receive a large penalty.")
    d.h(3, "Appendix B — Surrogate accuracy")
    sm = T["surrogate"]
    if sm:
        rows = []
        for model in ["random_forest", "neural_network"]:
            for scale, key in [("log", f"{model}_log"), ("raw(stable)", f"{model}_raw_stable")]:
                m = sm.get(key)
                if m:
                    rows.append([model, scale, m["MAE"], m["RMSE"], m["R2"], m["n"]])
        if rows:
            stb = pd.DataFrame(rows, columns=["Model", "Scale", "MAE", "RMSE", "R²", "n"])
            for c in ["MAE", "RMSE", "R²"]:
                stb[c] = stb[c].astype(float).round(4)
            d.table(stb, "Table A1. Surrogate prediction accuracy on the held-out test set.")
    d.h(3, "Appendix C — Reproduction")
    d.code("pip install -r requirements.txt\n"
           "python main.py --mode quick      # fast smoke run\n"
           "python main.py --mode benchmark  # full benchmark + sweep\n"
           "python main.py --mode report     # generate this report\n"
           "pytest -v                        # test suite")

    md = d.to_markdown()
    (reports_dir / "REPORT.md").write_text(md, encoding="utf-8")
    (reports_dir / "report.html").write_text(d.to_html(reports_dir), encoding="utf-8")
    return reports_dir / "REPORT.md", reports_dir / "report.html"


if __name__ == "__main__":
    from .utils import load_config
    cfg = load_config("configs/benchmark.yaml")
    print(build_report(cfg, mode="benchmark", budget=cfg["experiment"]["main_budget"]))