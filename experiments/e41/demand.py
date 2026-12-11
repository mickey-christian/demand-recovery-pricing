"""Censored Poisson recovery followed by the shared v4 Q/DR pricing pipeline.

The likelihood, starting coefficients, bounds and iteration limit follow the
distributed CensoredPoisson estimator. Explicit linear positivity constraints
avoid its L-BFGS-B line-search failure. Pricing uses the common v4 pipeline.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import poisson

from pricing_sim.api import check_inputs, check_prices


class CensoredPoissonDemand:
    """Estimate H(t | X,P) for D = 1 + Poisson(lambda_theta)."""

    def __init__(self, config):
        self.demand_max = int(config["algorithm"]["demand_max"])
        # Parametric identification extends beyond observed complete demands.
        self.observed_max = self.demand_max
        self.tail = "parametric_poisson_to_demand_max"
        self.theta = np.array([2.0, 0.5, 0.5, -2.0])

    @staticmethod
    def design(x1, x2, price):
        return np.column_stack([np.ones_like(x1), np.asarray(x1) ** 2,
                                np.asarray(x2) ** 2, np.asarray(price)])

    def fit(self, train):
        check_inputs(train=train)
        design = self.design(train.x1.to_numpy(), train.x2.to_numpy(),
                             train.price.to_numpy())
        sales = train.sales.to_numpy(float)
        inventory = train.inventory.to_numpy(float)
        complete = train.delta.to_numpy() == 1

        def negative_log_likelihood(theta):
            rate = design @ theta
            if rate.min() <= 1e-8:
                return 1e10
            likelihood = np.where(complete, poisson.logpmf(sales - 1, rate),
                                  poisson.logsf(inventory - 1, rate))
            value = -float(likelihood.sum())
            return value if np.isfinite(value) else 1e10

        def gradient(theta):
            rate = design @ theta
            if rate.min() <= 1e-8:
                return np.zeros(4)
            censored_score = np.exp(poisson.logpmf(inventory - 1, rate)
                                     - poisson.logsf(inventory - 1, rate))
            score = np.where(complete, (sales - 1) / rate - 1, censored_score)
            return -(design.T @ score)

        # Lambda is affine in (X1^2, X2^2, P). Its minimum over [0,1]^3
        # occurs at a corner, so these constraints guarantee a valid mean.
        corners = np.array([[1., x1, x2, price] for x1 in (0., 1.)
                            for x2 in (0., 1.) for price in (0., 1.)])
        result = minimize(
            negative_log_likelihood, self.theta, method="SLSQP", jac=gradient,
            bounds=[(0.5, 20.0), (-5.0, 5.0), (-5.0, 5.0), (-20.0, -0.05)],
            constraints=[LinearConstraint(corners, 0., np.inf)],
            options={"maxiter": 400})
        if not result.success or not np.isfinite(result.fun) or result.fun >= 1e10:
            raise RuntimeError(f"Censored Poisson fit failed: {result.message}")
        self.theta = np.asarray(result.x, dtype=float)
        self.diagnostics = {
            "theta": self.theta.tolist(), "success": bool(result.success),
            "message": str(result.message), "iterations": int(result.nit),
            "negative_log_likelihood": float(result.fun),
            "minimum_training_rate": float((design @ self.theta).min()),
            "minimum_domain_rate": float((corners @ self.theta).min()),
            "n_train": len(train), "n_complete": int(complete.sum()),
        }
        return self

    def survival(self, covariates):
        values = np.asarray(covariates, dtype=float)
        design = self.design(values[:, 0], values[:, 1], values[:, 2])
        rate = np.maximum(design @ self.theta, 1e-9)
        thresholds = np.arange(self.demand_max + 1)
        return poisson.sf(thresholds[None, :] - 1, rate[:, None])

