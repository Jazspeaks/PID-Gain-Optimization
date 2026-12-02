"""Offline surrogate-model analysis: Random Forest and neural-network models
trained to predict the objective from PID gains, with rigorous accuracy
reporting (MAE, RMSE, R^2) and prediction-vs-actual / loss-curve figures.

The objective is positively skewed (unstable closed loops receive a large
penalty), so models are trained on ``log10(1 + J)``; accuracy is reported on both
the log scale and the back-transformed objective scale.  Train/validation/test
splits are disjoint and the test set is used only for reporting (no leakage).

This is distinct from the *surrogate-assisted optimizers*: here we train global
surrogates on the pooled dataset to study how well the objective landscape can
be learned from simulated data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .utils import ensure_dir, resolve_path


def _metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def _split(df, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n = len(df)
    n_tr = int(0.7 * n); n_va = int(0.15 * n)
    tr = idx[:n_tr]; va = idx[n_tr:n_tr + n_va]; te = idx[n_tr + n_va:]
    # leakage guard: drop test rows whose rounded gain vector also appears in train
    def kvec(d):
        return set(map(tuple, np.round(d[["kp", "ki", "kd"]].to_numpy(dtype=float), 6).tolist()))
    tr_keys = kvec(df.iloc[tr])
    te_keep = [i for i in te
               if tuple(np.round(df.iloc[i][["kp", "ki", "kd"]].to_numpy(dtype=float), 6)) not in tr_keys]
    te = np.array(te_keep) if te_keep else te
    return tr, va, te


def train_surrogates(dataset: pd.DataFrame, plant_key: str, budget: int,
                     figures_dir=None, models_dir=None, seed: int = 42) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import torch.nn as nn
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    df = dataset[(dataset["plant"] == plant_key) & (dataset["budget"] == budget)].copy()
    df = df[df["objective"].notna()].reset_index(drop=True)
    if len(df) < 50:
        return {}
    tr, va, te = _split(df, seed)
    feats = ["kp", "ki", "kd"]
    X = df[feats].to_numpy(dtype=float)
    J = df["objective"].to_numpy(dtype=float)
    ylog = np.log10(1.0 + J)  # stable target for skewed objective

    Xtr, ytr_log = X[tr], ylog[tr]
    Xva, yva_log = X[va], ylog[va]
    Xte, yte_log = X[te], ylog[te]
    yte_raw = J[te]

    results: dict = {}

    # ---- Random Forest ----
    rf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    rf.fit(Xtr, ytr_log)
    p_te_log_rf = rf.predict(Xte)
    p_te_raw_rf = 10 ** p_te_log_rf - 1.0
    results["random_forest_log"] = _metrics(yte_log, p_te_log_rf)
    results["random_forest_raw"] = _metrics(yte_raw, p_te_raw_rf)
    m_st = yte_raw <= 20.0
    if m_st.sum() >= 5:
        results["random_forest_raw_stable"] = _metrics(yte_raw[m_st], p_te_raw_rf[m_st])
    if models_dir:
        ensure_dir(models_dir)
        joblib.dump(rf, str(resolve_path(models_dir) / f"rf_surrogate_{plant_key}.joblib"))

    # ---- Neural Network ----
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    ym, ys = ytr_log.mean(), ytr_log.std() + 1e-8
    def prepX(A):
        return torch.tensor((A - xm) / xs, dtype=torch.float32)
    def prepY(b):
        return torch.tensor(((b - ym) / ys).reshape(-1, 1), dtype=torch.float32)
    Xtr_t, ytr_t = prepX(Xtr), prepY(ytr_log)
    Xva_t, yva_t = prepX(Xva), prepY(yva_log)
    Xte_t = prepX(Xte)
    model = nn.Sequential(nn.Linear(3, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    train_loss, val_loss = [], []
    epochs = 250
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = loss_fn(model(Xtr_t), ytr_t); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(Xva_t), yva_t).item()
        train_loss.append(loss.item()); val_loss.append(vl)
    with torch.no_grad():
        p_te_log_nn = model(Xte_t).numpy().ravel() * ys + ym
    p_te_raw_nn = 10 ** p_te_log_nn - 1.0
    results["neural_network_log"] = _metrics(yte_log, p_te_log_nn)
    results["neural_network_raw"] = _metrics(yte_raw, p_te_raw_nn)
    if m_st.sum() >= 5:
        results["neural_network_raw_stable"] = _metrics(yte_raw[m_st], p_te_raw_nn[m_st])
    if models_dir:
        ensure_dir(models_dir)
        torch.save(model.state_dict(), str(resolve_path(models_dir) / f"nn_surrogate_{plant_key}.pt"))

    # ---- figures (raw objective scale) ----
    fdir = ensure_dir(figures_dir or "results/figures")
    for name, p_raw, r2log, tag, color, num in [
        ("rf", p_te_raw_rf, results["random_forest_log"]["R2"], "Random Forest", "tab:green", "18"),
        ("nn", p_te_raw_nn, results["neural_network_log"]["R2"], "Neural Network", "tab:purple", "19")]:
        fig, ax = plt.subplots(figsize=(5.2, 5))
        a_log = np.log10(1.0 + yte_raw); p_log = np.log10(1.0 + np.clip(p_raw, 0, None))
        ax.scatter(a_log, p_log, s=8, alpha=0.3, color=color)
        lo = min(a_log.min(), p_log.min()); hi = max(a_log.max(), p_log.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_xlabel("Actual log10(1 + objective)"); ax.set_ylabel(f"{tag} predicted log10(1 + objective)")
        ax.set_title(f"{tag} predicted vs actual\nR²(log)={r2log:.3f}")
        fig.savefig(fdir / f"{num}_{name}_pred_vs_actual_{plant_key}.png", dpi=300, bbox_inches="tight")
        fig.savefig(fdir / f"{num}_{name}_pred_vs_actual_{plant_key}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_loss, label="Train loss"); ax.plot(val_loss, label="Validation loss")
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss (standardised log-target)")
    ax.set_title(f"NN surrogate training curves — {plant_key}"); ax.legend()
    fig.savefig(fdir / f"20_nn_loss_curves_{plant_key}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fdir / f"20_nn_loss_curves_{plant_key}.pdf", bbox_inches="tight")
    plt.close(fig)

    results["_train_loss"] = train_loss
    results["_val_loss"] = val_loss
    results["n_train"], results["n_val"], results["n_test"] = len(tr), len(va), len(te)
    if models_dir:
        meta = {k: v for k, v in results.items() if not k.startswith("_")}
        with open(resolve_path(models_dir) / f"surrogate_metrics_{plant_key}.json", "w") as f:
            json.dump(meta, f, indent=2)
    return results