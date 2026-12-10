from typing import Self

import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_hermitenorm
from sklearn.base import BaseEstimator

from .link_functions import LinkFunction, get_link_function, get_all_link_function_names


class GataModel(BaseEstimator):
    def __init__(
        self,
        *,
        link_function: LinkFunction | str | None = None,
        theta: tuple[float, ...] = (),
        mu: float = 1.0,
        sigma: float = 1.0,
        bounds: tuple[tuple[float | None, float | None], ...] | None = None,
    ) -> None:
        try:
            if isinstance(link_function, str):
                link_function = get_link_function(link_function)
        except KeyError:
            raise ValueError(f"Invalid link function: {link_function}; must be one of {get_all_link_function_names()}")

        self.link_function = link_function
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.bounds = bounds

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        X = self._aggregate(X)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.shape != y.shape:
            raise ValueError("Incompatible sample counts")

        theta = np.asarray(self.theta, dtype=float)

        if self.link_function is not None and theta.size:
            result = minimize(
                self._profile_nll,
                x0=theta,
                args=(X, y),
                method="L-BFGS-B",
                bounds=self.bounds,
            )

            if not result.success:
                raise RuntimeError(result.message)

            theta = result.x

        residuals = self._residuals(X, y, theta)

        if not np.all(np.isfinite(residuals)):
            raise ValueError("Non-finite latent residuals")

        self.theta_ = theta
        self.mu_ = float(residuals.mean())
        self.sigma_ = max(float(residuals.std()), 1e-8)

        return self

    def _residuals(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return self._inverse(y, theta) - self._inverse(X, theta)

    def _profile_nll(self, theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            residuals = self._residuals(X, y, theta)
            variance = max(float(residuals.var()), 1e-16)

            if self.link_function is None:
                log_jacobian = np.zeros_like(y)
            else:
                log_jacobian = self.link_function.log_abs_det_jacobian(y, theta)

            loss = 0.5 * np.log(variance) - np.mean(log_jacobian)

        return float(loss) if np.isfinite(loss) else np.inf

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._aggregate(X)
        theta, mu, sigma = self._parameters()

        h = self._inverse(X, theta)
        nodes, weights = roots_hermitenorm(32)
        values = self._link(h[:, None] + mu + sigma * nodes, theta)

        return values @ weights / np.sqrt(2 * np.pi)
    
    def observe(self, h: float) -> float:
        theta, _, _ = self._parameters()
        return float(self._link(np.asarray(h, dtype=float), theta))

    def latent(self, y: float) -> float:
        theta, _, _ = self._parameters()
        return float(self._inverse(np.asarray(y, dtype=float), theta))

    def step(self, state: float, neighbors: list[float]) -> float:
        _, mu, sigma = self._parameters()
        return float(max([state, *neighbors]) + np.random.normal(mu, sigma))

    def _link(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        if self.link_function is None:
            return x

        return self.link_function(x, theta)

    def _inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        if self.link_function is None:
            return y

        return self.link_function.inverse(y, theta)

    def _parameters(self) -> tuple[np.ndarray, float, float]:
        return (
            getattr(self, "theta_", np.asarray(self.theta, dtype=float)),
            getattr(self, "mu_", self.mu),
            getattr(self, "sigma_", self.sigma),
        )

    @staticmethod
    def _aggregate(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            return X

        if X.ndim == 2:
            return X.max(axis=1)

        raise ValueError("Expected 1D or 2D X")
