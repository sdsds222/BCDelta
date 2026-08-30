from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LocalGeometry:
    key: np.ndarray
    previous_key: np.ndarray | None
    dual: np.ndarray | None
    key_normalized: np.ndarray
    previous_normalized: np.ndarray | None
    coherence: float


def local_geometry(key, previous_key):
    key = np.asarray(key, dtype=np.float64)
    key_energy = max(float(key @ key), 1e-12)
    key_normalized = key / key_energy
    if previous_key is None:
        return LocalGeometry(key, None, None, key_normalized, None, 0.0)

    previous_key = np.asarray(previous_key, dtype=np.float64)
    previous_energy = max(float(previous_key @ previous_key), 1e-12)
    overlap = float(key @ previous_key)
    coherence = float(np.clip(
        overlap * overlap / (key_energy * previous_energy), 0.0, 1.0
    ))
    block = np.stack((key, previous_key), axis=1)
    a, b, c = key_energy, previous_energy, overlap
    determinant = a * b - c * c
    if determinant > 1e-12 * a * b:
        gram_inverse = np.asarray(((b, -c), (-c, a))) / determinant
    else:
        gram_inverse = np.linalg.pinv(block.T @ block, hermitian=True)
    dual = block @ gram_inverse
    return LocalGeometry(
        key, previous_key, dual, key_normalized,
        previous_key / previous_energy, coherence,
    )


class FastWeightOperator:
    """Matched implementations for the decisive CT-Delta ablations."""

    def __init__(self, mode, key_dim, value_dim, eta):
        self.mode = mode
        self.state = np.zeros((key_dim, value_dim), dtype=np.float64)
        self.eta = float(eta)
        self.active = True

    def read(self, key):
        return self.state.T @ key

    def observe(self, geometry, value, previous_value):
        value = np.asarray(value, dtype=np.float64)
        current_error = value - self.state.T @ geometry.key
        if geometry.previous_key is None or self.mode.startswith("delta"):
            correction = np.outer(geometry.key_normalized, current_error)
        else:
            previous_prediction = self.state.T @ geometry.previous_key
            current_dual = geometry.dual[:, 0]
            previous_dual = geometry.dual[:, 1]
            if self.mode == "ct_delta":
                correction = (
                    np.outer(current_dual, current_error)
                    + geometry.coherence * np.outer(
                        previous_dual, value - previous_prediction
                    )
                )
            elif self.mode == "apa2_history":
                correction = (
                    np.outer(current_dual, current_error)
                    + np.outer(previous_dual, previous_value - previous_prediction)
                )
            elif self.mode == "repeat_current":
                correction = (
                    np.outer(current_dual, current_error)
                    + np.outer(previous_dual, value - previous_prediction)
                )
            elif self.mode == "transport_no_gram":
                correction = (
                    np.outer(geometry.key_normalized, current_error)
                    + geometry.coherence * np.outer(
                        geometry.previous_normalized, value - previous_prediction
                    )
                )
            elif self.mode == "local_preconditioned":
                correction = np.outer(current_dual, current_error)
            else:
                raise ValueError(f"unknown mode: {self.mode}")
        self.state += self.eta * correction
        maximum = float(np.max(np.abs(self.state)))
        if not np.isfinite(maximum) or maximum > 1e12:
            self.active = False
            self.state[:] = 0.0


METHOD_SPECS = (
    ("delta_matched", "delta_matched", 0.025),
    ("delta_official", "delta_official", 0.050),
    ("ct_delta", "ct_delta", 0.025),
    ("apa2_history", "apa2_history", 0.025),
    ("repeat_current", "repeat_current", 0.025),
    ("transport_no_gram", "transport_no_gram", 0.025),
    ("local_preconditioned", "local_preconditioned", 0.025),
)


def make_operators(key_dim, value_dim):
    return {
        label: FastWeightOperator(mode, key_dim, value_dim, eta)
        for label, mode, eta in METHOD_SPECS
    }
