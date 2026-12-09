from typing import Protocol

import numpy as np
from scipy.special import expit, logit, ndtr, ndtri


__all__ = [
    "IdentityLink",
    "ExponentialLink",
    "Expm1Link",
    "SigmoidLink",
    "SoftplusLink",
    "TanhLink",
    "ArctanLink",
    "ProbitLink",
    "GompertzLink",
    "AsinhLink",
    "SinhLink",
    "PowerLink",
    "ResidualTanhLink",
    "SoftsignLink",
    "get_link_function",
    "get_all_link_function_names",
]


class LinkFunction(Protocol):
    @property
    def name(self) -> str: ...

    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray: ...

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray: ...

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray: ...


class IdentityLink:
    """g(x) = x."""
    name = "identity"

    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return x

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return y

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.zeros_like(y, dtype=float)


LinearLink = IdentityLink


class ExponentialLink:
    """g(x) = exp(x)."""
    name = "exponential"

    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.exp(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.log(y)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return -np.log(y)


class Expm1Link:
    """g(x) = exp(x) - 1."""
    name = "expm1"

    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.expm1(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.log1p(y)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return -np.log1p(y)


class SigmoidLink:
    """g(x) = K * sigmoid(x)."""
    name = "sigmoid"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return K * expit(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return logit(y / K)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return np.log(K) - np.log(y) - np.log(K - y)


class SoftplusLink:
    """g(x) = alpha * log(1 + exp(x))."""
    name = "softplus"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        return alpha * np.logaddexp(0, x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        z = y / alpha
        return z + np.log(-np.expm1(-z))

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        z = y / alpha
        return -np.log(alpha) - np.log(-np.expm1(-z))


class TanhLink:
    """g(x) = K * tanh(x)."""
    name = "tanh"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return K * np.tanh(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return np.arctanh(y / K)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return -np.log(K) - np.log1p(-(y / K) ** 2)


class ArctanLink:
    """g(x) = K * (atan(x) / pi + 0.5)."""
    name = "arctan"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return K * (np.arctan(x) / np.pi + 0.5)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return np.tan(np.pi * (y / K - 0.5))

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        z = np.pi * (y / K - 0.5)
        return np.log(np.pi) - np.log(K) - 2 * np.log(np.cos(z))


class ProbitLink:
    """g(x) = K * Phi(x)."""
    name = "probit"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return K * ndtr(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return ndtri(y / K)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        z = ndtri(y / K)
        return -np.log(K) + 0.5 * np.log(2 * np.pi) + 0.5 * z**2


class GompertzLink:
    """g(x) = K * exp(-exp(-x))."""
    name = "gompertz"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return K * np.exp(-np.exp(-x))

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return -np.log(-np.log(y / K))

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return -np.log(y) - np.log(-np.log(y / K))


class AsinhLink:
    """g(x) = alpha * asinh(x)."""
    name = "asinh"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        return alpha * np.arcsinh(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        return np.sinh(y / alpha)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        z = y / alpha
        return np.logaddexp(z, -z) - np.log(2 * alpha)


class SinhLink:
    """g(x) = alpha * sinh(x)."""
    name = "sinh"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        return alpha * np.sinh(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        return np.arcsinh(y / alpha)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (alpha,) = theta
        return -np.log(np.hypot(alpha, y))


class PowerLink:
    """g(x) = alpha * sign(x) * ((1 + |x|)**p - 1)."""
    name = "power"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        alpha, p = theta
        return alpha * np.sign(x) * np.expm1(p * np.log1p(np.abs(x)))

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        alpha, p = theta
        return np.sign(y) * np.expm1(np.log1p(np.abs(y) / alpha) / p)

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        alpha, p = theta
        return -np.log(alpha * p) + (1 / p - 1) * np.log1p(np.abs(y) / alpha)


class ResidualTanhLink:
    """g(x) = alpha * x + K * tanh(x)."""
    name = "residual_tanh"
    
    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        alpha, K = theta
        return alpha * x + K * np.tanh(x)

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        alpha, K = theta
        lo = (y - K) / alpha
        hi = (y + K) / alpha

        for _ in range(64):
            mid = (lo + hi) / 2
            mask = self(mid, theta) < y
            lo = np.where(mask, mid, lo)
            hi = np.where(mask, hi, mid)

        return (lo + hi) / 2

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        alpha, K = theta
        x = self.inverse(y, theta)
        derivative = alpha + K * (1 - np.tanh(x) ** 2)

        return -np.log(derivative)


class SoftsignLink:
    """g(x) = K * x / (1 + |x|)."""
    name = "softsign"

    def __call__(self, x: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return K * x / (1 + np.abs(x))

    def inverse(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return y / (K - np.abs(y))

    def log_abs_det_jacobian(self, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        (K,) = theta
        return np.log(K) - 2 * np.log(K - np.abs(y))


ALL_LINK_FUNCTIONS = [
    IdentityLink,
    ExponentialLink,
    Expm1Link,
    SigmoidLink,
    SoftplusLink,
    TanhLink,
    ArctanLink,
    ProbitLink,
    GompertzLink,
    AsinhLink,
    SinhLink,
    PowerLink,
    ResidualTanhLink,
    SoftsignLink,
]

LINK_FUNCTION_MAP = {link.name: link for link in ALL_LINK_FUNCTIONS}


def get_link_function(name: str) -> LinkFunction:
    return LINK_FUNCTION_MAP[name]()


def get_all_link_function_names() -> list[str]:
    return [link.name for link in ALL_LINK_FUNCTIONS]
