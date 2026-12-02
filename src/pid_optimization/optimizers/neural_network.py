"""Neural-network surrogate-assisted optimisation using PyTorch.

An *ensemble* of small multilayer perceptrons is trained to map candidate PID
gains to the (standardised) objective value.  Ensemble disagreement provides a
predictive standard deviation, and new candidates minimise a lower-confidence
bound ``mu - kappa*std`` over a dense random pool.  Only true simulations count
toward the evaluation budget; training time is reported separately.

The ensemble (rather than a single net) is used so that uncertainty is available
for the acquisition function without Monte-Carlo dropout at inference time.
"""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, lhs_sample, uniform_sample


def _build_mlp(d_in: int, hidden: int = 64, depth: int = 2):
    import torch.nn as nn
    layers = []
    last = d_in
    for _ in range(depth):
        layers += [nn.Linear(last, hidden), nn.Tanh()]
        last = hidden
    layers += [nn.Linear(last, 1)]
    return nn.Sequential(*layers)


class NeuralNetworkOptimizer(BaseOptimizer):
    name = "neural_network"
    is_stochastic = True
    is_ml = True
    family = "surrogate"

    def __init__(self, n_init: int | None = None, n_candidates: int = 1000,
                 ensemble_size: int = 3, hidden: int = 48, epochs: int = 60,
                 lr: float = 1e-2, kappa: float = 1.5, batch_size: int = 15):
        self.n_init = n_init
        self.n_candidates = n_candidates
        self.ensemble_size = ensemble_size
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.kappa = kappa
        self.batch_size = batch_size

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        span = upper - lower
        ev = Evaluator(objective, lower, upper, budget)
        surrogate_time = 0.0

        n_init = min(self.n_init or max(8, budget // 8), budget)
        X = list(lhs_sample(rng, n_init, lower, upper))
        y = [ev(x) for x in X]

        def _train_ensemble(Xa, ya):
            nonlocal surrogate_time
            ts = time.perf_counter()
            Xn = (Xa - lower) / span
            ymean, ystd = ya.mean(), ya.std() + 1e-8
            yn = (ya - ymean) / ystd
            Xt = torch.tensor(Xn, dtype=torch.float32)
            yt = torch.tensor(yn.reshape(-1, 1), dtype=torch.float32)
            nets = []
            for _ in range(self.ensemble_size):
                net = _build_mlp(Xt.shape[1], self.hidden)
                opt = torch.optim.Adam(net.parameters(), lr=self.lr)
                loss_fn = torch.nn.MSELoss()
                net.train()
                for _ in range(self.epochs):
                    opt.zero_grad()
                    loss = loss_fn(net(Xt), yt)
                    loss.backward()
                    opt.step()
                net.eval()
                nets.append(net)
            surrogate_time += time.perf_counter() - ts
            return nets, ymean, ystd

        def _predict(nets, cand, ymean, ystd):
            Cn = (cand - lower) / span
            Ct = torch.tensor(Cn, dtype=torch.float32)
            with torch.no_grad():
                preds = np.stack([n(Ct).numpy().ravel() for n in nets], axis=0)
            mu = preds.mean(axis=0) * ystd + ymean
            std = preds.std(axis=0) * ystd
            return mu, std

        while ev.remaining > 0:
            Xa = np.asarray(X)
            ya = np.asarray(y, float)
            nets, ymean, ystd = _train_ensemble(Xa, ya)
            cand = uniform_sample(rng, self.n_candidates, lower, upper)
            mu, std = _predict(nets, cand, ymean, ystd)
            lcb = mu - self.kappa * std
            order = np.argsort(lcb)
            batch = min(self.batch_size, ev.remaining)
            for j in order[:batch]:
                if ev.remaining <= 0:
                    break
                f = ev(cand[j])
                X.append(cand[j])
                y.append(f)

        return self._finalize(self.name, ev, t0, surrogate_time=surrogate_time,
                              extra={"n_init": n_init, "ensemble_size": self.ensemble_size})