from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


EPS = 1e-12


@dataclass(frozen=True)
class PermutationSpec:
    write_key: int
    erase_key: int
    read_key: int
    eta: float
    trace: float
    half_life: float

    @property
    def family(self) -> str:
        labels = ("k", "k1")
        return (
            f"w{labels[self.write_key]}_"
            f"e{labels[self.erase_key]}_"
            f"q{labels[self.read_key]}"
        )

    @property
    def name(self) -> str:
        return (
            f"{self.family}__eta-{self.eta:g}__"
            f"trace-{self.trace:g}__hl-{self.half_life:g}"
        )


def permutation_families():
    return tuple(product((0, 1), repeat=3))


class PermutationBank:
    """Vectorized bank for a v^T - b [W^T c]^T, a,b,c in {k,k1}."""

    def __init__(self, specs, key_dim, value_dim):
        self.specs = tuple(specs)
        count = len(self.specs)
        self.state = np.zeros((count, key_dim, value_dim), dtype=np.float64)
        self.previous = np.zeros((count, key_dim), dtype=np.float64)
        self.has_previous = False
        self.eta = np.asarray([s.eta for s in self.specs], dtype=np.float64)
        self.trace = np.asarray([s.trace for s in self.specs], dtype=np.float64)
        self.unit_decay = np.asarray(
            [2.0 ** (-1.0 / s.half_life) for s in self.specs],
            dtype=np.float64,
        )
        self.write_choice = np.asarray([s.write_key for s in self.specs], dtype=bool)
        self.erase_choice = np.asarray([s.erase_key for s in self.specs], dtype=bool)
        self.read_choice = np.asarray([s.read_key for s in self.specs], dtype=bool)
        self.active = np.ones(count, dtype=bool)
        self._k1 = None

    def advance(self, delta_time):
        decay = self.unit_decay ** max(0.0, float(delta_time))
        self.state *= decay[:, None, None]
        if self.has_previous:
            self.previous *= decay[:, None]

    def read_current(self, key):
        output = np.einsum("mkd,k->md", self.state, key, optimize=True)
        output[~self.active] = np.inf
        return output

    def observe(self, key, value):
        if self.has_previous:
            k1 = (
                self.trace[:, None] * self.previous
                + (1.0 - self.trace)[:, None] * key[None, :]
            )
        else:
            k1 = np.broadcast_to(key, self.previous.shape).copy()

        current = np.broadcast_to(key, self.previous.shape)
        write = np.where(self.write_choice[:, None], k1, current)
        erase = np.where(self.erase_choice[:, None], k1, current)
        query = np.where(self.read_choice[:, None], k1, current)
        prediction = np.einsum("mkd,mk->md", self.state, query, optimize=True)
        update = (
            write[:, :, None] * value[None, None, :]
            - erase[:, :, None] * prediction[:, None, :]
        )
        self.state[self.active] += (
            self.eta[self.active, None, None] * update[self.active]
        )
        self.previous[:] = key
        self.has_previous = True

        norms = np.max(np.abs(self.state), axis=(1, 2))
        bad = (~np.isfinite(norms)) | (norms > 1e12)
        if np.any(bad & self.active):
            self.active[bad] = False
            self.state[bad] = 0.0


@dataclass(frozen=True)
class S3Spec:
    eta: float
    long_half_life: float
    short_ratio: float

    @property
    def name(self):
        return (
            f"s3__eta-{self.eta:g}__long-{self.long_half_life:g}__"
            f"ratio-{self.short_ratio:g}"
        )


class S3Bank:
    def __init__(self, specs, key_dim, value_dim, frequency_scale):
        self.specs = tuple(specs)
        self.count = key_dim // 2
        models = len(self.specs)
        self.state = np.zeros(
            (models, self.count, 2, value_dim), dtype=np.float64
        )
        self.signal = np.zeros((models, self.count), dtype=np.float64)
        self.noise = np.zeros((models, self.count), dtype=np.float64)
        self.eta = np.asarray([s.eta for s in self.specs], dtype=np.float64)
        scale = np.asarray(frequency_scale, dtype=np.float64)
        half_lives = np.asarray([
            s.long_half_life * (s.short_ratio ** scale)
            for s in self.specs
        ])
        self.unit_decay = 2.0 ** (-1.0 / half_lives)
        self.active = np.ones(models, dtype=bool)
        self._contributions = None

    def advance(self, delta_time):
        gamma = self.unit_decay ** max(0.0, float(delta_time))
        self.state *= gamma[:, :, None, None]
        self.signal *= gamma
        self.noise *= gamma

    def read_current(self, key):
        atoms = key.reshape(self.count, 2)
        contributions = np.einsum(
            "li,mlid->mld", atoms, self.state, optimize=True
        )
        evidence = self.signal + self.noise
        gates = np.where(
            evidence > EPS,
            self.signal / np.maximum(evidence, EPS),
            1.0,
        )
        output = np.sum(gates[:, :, None] * contributions, axis=1)
        output[~self.active] = np.inf
        self._contributions = contributions
        return output

    def observe(self, key, value):
        atoms = key.reshape(self.count, 2)
        contributions = self._contributions
        if contributions is None:
            contributions = np.einsum(
                "li,mlid->mld", atoms, self.state, optimize=True
            )
        residual = value[None, :] - np.sum(contributions, axis=1)
        residual_energy = np.sum(residual * residual, axis=1)
        removed = residual[:, None, :] + contributions
        utility = np.sum(removed * removed, axis=2) - residual_energy[:, None]
        utility /= np.maximum(
            residual_energy[:, None] + np.sum(contributions * contributions, axis=2),
            EPS,
        )
        self.signal += np.maximum(utility, 0.0)
        self.noise += np.maximum(-utility, 0.0)

        atom_energy = np.sum(atoms * atoms, axis=1)
        normalizer = max(float(np.mean(atom_energy)), EPS)
        rates = self.eta / normalizer / self.count
        self.state[self.active] += (
            rates[self.active, None, None, None]
            * atoms[None, :, :, None]
            * residual[self.active, None, None, :]
        )
        norms = np.max(np.abs(self.state), axis=(1, 2, 3))
        bad = (~np.isfinite(norms)) | (norms > 1e12)
        if np.any(bad & self.active):
            self.active[bad] = False
            self.state[bad] = 0.0
        self._contributions = None
