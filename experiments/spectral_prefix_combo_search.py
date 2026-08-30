from __future__ import annotations

import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark import TEST_SEEDS
from fuzzy_recall_benchmark import construct_historical_case
from s3_interference_test import load_s3_benchmark


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "spectral_prefix_combo"
VAL_SEEDS = (1709, 3413)
ENVS = (
    "dense_static", "dense_dynamic", "mixed_static",
    "mixed_dynamic", "complex_static", "complex_dynamic",
)


@dataclass(frozen=True)
class Spec:
    family: str
    eta: float
    rate_ratio: float
    long_hl: float
    decay_ratio: float
    protect: float = 0.0
    power: float = 1.0

    @property
    def name(self):
        return (
            f"{self.family}__eta-{self.eta:g}__rate-{self.rate_ratio:g}__"
            f"long-{self.long_hl:g}__decay-{self.decay_ratio:g}__"
            f"protect-{self.protect:g}__power-{self.power:g}"
        )


def candidates():
    specs = []
    for eta in (0.025, 0.05, 0.1):
        for hl in (65536.0, 1e30):
            specs.append(Spec("delta", eta, 1.0, hl, 1.0))
    specs.append(Spec("query_protect", 0.05, 1.0, 1e30, 1.0, 0.75, 0.0))
    for eta in (0.025, 0.05, 0.1):
        for long_hl in (65536.0, 262144.0):
            for decay_ratio in (0.125, 0.25, 0.5):
                for rate_ratio in (0.5, 1.0, 2.0):
                    specs.append(Spec("wavelength_delta", eta, rate_ratio, long_hl, decay_ratio))
    for long_hl in (65536.0, 1e30):
        for decay_ratio in (0.25, 0.5):
            for protect in (0.5, 0.75, 1.0):
                for power in (0.5, 1.0, 2.0):
                    specs.append(Spec("spectral_protect", 0.05, 1.0, long_hl, decay_ratio, protect, power))
    # rate_ratio stores the long-wave protection floor for this family;
    # protect stores the short-wave ceiling.
    for eta in (0.04, 0.05, 0.06):
        for low in (0.25, 0.5, 0.65, 0.75):
            for high in (0.75, 1.0):
                if high >= low:
                    for power in (0.5, 1.0, 2.0):
                        specs.append(Spec("hybrid_protect", eta, low, 1e30, 1.0, high, power))
    # rate_ratio is the whole-key protection coefficient; protect is the
    # additional short-wave pairwise coefficient.
    for eta in (0.05, 0.06):
        for global_strength in (0.25, 0.5, 0.65):
            for spectral_strength in (0.1, 0.25, 0.4):
                if global_strength + spectral_strength <= 0.9:
                    for power in (1.0, 2.0):
                        specs.append(Spec(
                            "combined_protect", eta, global_strength, 1e30,
                            1.0, spectral_strength, power,
                        ))
    for eta in (0.1, 0.2, 0.4):
        for rate_ratio in (0.5, 1.0, 2.0):
            for long_hl in (65536.0, 262144.0):
                for decay_ratio in (0.25, 0.5, 1.0):
                    specs.append(Spec("band_residual", eta, rate_ratio, long_hl, decay_ratio))
    return tuple(specs)


class SpectralBank:
    def __init__(self, specs, key_dim, value_dim, frequency_scale):
        self.specs = tuple(specs)
        self.frequencies = key_dim // 2
        self.bands = 4
        self.band_width = key_dim // self.bands
        n = len(specs)
        self.state = np.zeros((n, key_dim, value_dim), dtype=np.float64)
        self.previous = np.zeros((n, key_dim), dtype=np.float64)
        self.previous_value = None
        self.has_previous = False
        scale = np.asarray(frequency_scale, dtype=np.float64)
        self.scale = scale
        self.eta_rows = np.repeat(np.asarray([
            (
                np.full_like(scale, x.eta)
                if x.family in ("hybrid_protect", "combined_protect")
                else x.eta * (x.rate_ratio ** scale)
            )
            for x in specs
        ]), 2, axis=1)
        half_lives = np.asarray([
            x.long_hl * (x.decay_ratio ** scale) for x in specs
        ])
        self.row_decay = np.repeat(2.0 ** (-1.0 / half_lives), 2, axis=1)
        self.protect_rows = np.asarray([
            (
                x.rate_ratio + (x.protect - x.rate_ratio) * (scale ** x.power)
                if x.family == "hybrid_protect"
                else (
                    x.protect * (scale ** x.power)
                    if x.family != "combined_protect"
                    else x.protect * (scale ** x.power)
                )
            )
            for x in specs
        ])
        self.is_delta = np.asarray([x.family == "delta" for x in specs])
        self.is_query = np.asarray([x.family == "query_protect" for x in specs])
        self.is_wave = np.asarray([x.family == "wavelength_delta" for x in specs])
        self.is_spectral = np.asarray([x.family == "spectral_protect" for x in specs])
        self.is_hybrid = np.asarray([x.family == "hybrid_protect" for x in specs])
        self.is_combined = np.asarray([x.family == "combined_protect" for x in specs])
        self.is_structural_global = np.asarray([x.family == "structural_global" for x in specs])
        self.is_structural_spectral = np.asarray([x.family == "structural_spectral" for x in specs])
        self.is_band_fraction = np.asarray([x.family == "band_fraction_protect" for x in specs])
        self.is_exact_global = np.asarray([x.family == "exact_global" for x in specs])
        self.is_dual_global = np.asarray([x.family == "dual_biorthogonal" for x in specs])
        self.is_isometric_global = np.asarray([x.family == "isometric_global" for x in specs])
        self.is_cubic_compensation = np.asarray([x.family == "cubic_compensation" for x in specs])
        self.is_quintic_compensation = np.asarray([x.family == "quintic_compensation" for x in specs])
        self.is_septic_compensation = np.asarray([x.family == "septic_compensation" for x in specs])
        self.is_query_transport = np.asarray([x.family == "orthogonal_query_transport" for x in specs])
        self.is_kkfwp_residual = np.asarray([x.family == "orthogonal_kkfwp_residual" for x in specs])
        self.is_kernel_block = np.asarray([x.family == "kernel_block_delta" for x in specs])
        self.is_pair_replay_block = np.asarray([x.family == "pair_replay_block" for x in specs])
        self.is_lag_orthogonal_erase = np.asarray([
            x.family == "lag_orthogonal_erase" for x in specs
        ])
        self.is_exact_pair = np.asarray([x.family == "exact_pair" for x in specs])
        self.is_energy_blend = np.asarray([x.family == "energy_blend" for x in specs])
        self.is_coherence_blend = np.asarray([x.family == "coherence_blend" for x in specs])
        self.is_band = np.asarray([x.family == "band_residual" for x in specs])
        self.active = np.ones(n, dtype=bool)

    def advance(self, dt):
        gamma = self.row_decay ** max(0.0, float(dt))
        self.state *= gamma[:, :, None]
        if self.has_previous:
            self.previous *= gamma

    def read(self, key):
        output = np.einsum("mkd,k->md", self.state, key, optimize=True)
        output[~self.active] = np.inf
        return output

    def observe(self, key, value):
        current = np.broadcast_to(key, self.previous.shape)
        lag = current.copy() if not self.has_previous else 0.95 * self.previous + 0.05 * current
        q = np.einsum("mkd,mk->md", self.state, current, optimize=True)
        error = value[None, :] - q
        update = np.zeros_like(self.state)

        mask = self.is_delta | self.is_wave
        update[mask] = self.eta_rows[mask, :, None] * current[mask, :, None] * error[mask, None, :]

        if np.any(self.is_query):
            mask = self.is_query
            address = current[mask].copy()
            if self.has_previous:
                overlap = np.sum(lag[mask] * current[mask], axis=1)
                energy = np.maximum(np.sum(lag[mask] * lag[mask], axis=1), 1e-12)
                address -= (0.75 * overlap / energy)[:, None] * lag[mask]
            update[mask] = self.eta_rows[mask, :, None] * address[:, :, None] * error[mask, None, :]

        if np.any(self.is_spectral | self.is_hybrid):
            mask = self.is_spectral | self.is_hybrid
            current_pairs = current[mask].reshape((-1, self.frequencies, 2))
            lag_pairs = lag[mask].reshape((-1, self.frequencies, 2))
            address = current_pairs.copy()
            if self.has_previous:
                overlap = np.sum(lag_pairs * current_pairs, axis=2)
                energy = np.maximum(np.sum(lag_pairs * lag_pairs, axis=2), 1e-12)
                address -= (
                    self.protect_rows[mask] * overlap / energy
                )[:, :, None] * lag_pairs
            address = address.reshape((-1, self.frequencies * 2))
            update[mask] = self.eta_rows[mask, :, None] * address[:, :, None] * error[mask, None, :]

        if np.any(self.is_combined):
            mask = self.is_combined
            address = current[mask].copy()
            if self.has_previous:
                # Whole-key projection.
                overlap = np.sum(lag[mask] * current[mask], axis=1)
                energy = np.maximum(np.sum(lag[mask] * lag[mask], axis=1), 1e-12)
                global_strength = np.asarray([
                    self.specs[index].rate_ratio for index in np.flatnonzero(mask)
                ])
                address -= (global_strength * overlap / energy)[:, None] * lag[mask]
                # Additional pairwise protection concentrated at short waves.
                current_pairs = current[mask].reshape((-1, self.frequencies, 2))
                lag_pairs = lag[mask].reshape((-1, self.frequencies, 2))
                pair_overlap = np.sum(lag_pairs * current_pairs, axis=2)
                pair_energy = np.maximum(np.sum(lag_pairs * lag_pairs, axis=2), 1e-12)
                pair_projection = (
                    self.protect_rows[mask] * pair_overlap / pair_energy
                )[:, :, None] * lag_pairs
                address -= pair_projection.reshape((-1, self.frequencies * 2))
            update[mask] = self.eta_rows[mask, :, None] * address[:, :, None] * error[mask, None, :]

        if np.any(self.is_query_transport | self.is_kkfwp_residual):
            mask = self.is_query_transport | self.is_kkfwp_residual
            # Vanilla Delta plus a parameter-free transport of the discrepancy
            # between current and one-step-lagged queries. The transport address
            # is orthogonal to the current key, so current-query learning is
            # exactly unchanged.
            update[mask] = (
                self.eta_rows[mask, :, None]
                * current[mask, :, None]
                * error[mask, None, :]
            )
            if self.has_previous:
                previous = self.previous[mask]
                active_current = current[mask]
                overlap = np.sum(previous * active_current, axis=1)
                previous_energy = np.maximum(np.sum(previous * previous, axis=1), 1e-12)
                current_energy = np.maximum(np.sum(active_current * active_current, axis=1), 1e-12)
                previous_null = previous - (overlap / current_energy)[:, None] * active_current
                coherence_energy = np.clip(
                    overlap ** 2 / (previous_energy * current_energy), 0.0, 1.0
                )
                lagged_query = np.einsum(
                    "mkd,mk->md", self.state[mask], previous, optimize=True
                )
                query_difference = q[mask] - lagged_query
                auxiliary_residual = coherence_energy[:, None] * query_difference
                combined_rows = self.is_kkfwp_residual[mask]
                if np.any(combined_rows):
                    coherence = overlap / np.sqrt(previous_energy * current_energy)
                    norm_ratio = np.sqrt(current_energy / previous_energy)
                    auxiliary_residual[combined_rows] -= (
                        coherence[combined_rows] * norm_ratio[combined_rows]
                    )[:, None] * error[mask][combined_rows]
                update[mask] += (
                    self.eta_rows[mask, :, None]
                    * previous_null[:, :, None]
                    * auxiliary_residual[:, None, :]
                )

        if np.any(self.is_kernel_block):
            mask = self.is_kernel_block
            if not self.has_previous:
                update[mask] = (
                    self.eta_rows[mask, :, None]
                    * current[mask, :, None]
                    * error[mask, None, :]
                )
            else:
                active_current = current[mask]
                previous = self.previous[mask]
                current_energy = np.sum(active_current * active_current, axis=1)
                previous_energy = np.sum(previous * previous, axis=1)
                overlap = np.sum(active_current * previous, axis=1)
                gram = np.empty((len(active_current), 2, 2), dtype=np.float64)
                gram[:, 0, 0] = current_energy
                gram[:, 0, 1] = overlap
                gram[:, 1, 0] = overlap
                gram[:, 1, 1] = previous_energy
                coherence_energy = np.clip(
                    overlap ** 2 / np.maximum(current_energy * previous_energy, 1e-12),
                    0.0, 1.0,
                )
                lagged_query = np.einsum(
                    "mkd,mk->md", self.state[mask], previous, optimize=True
                )
                rhs = np.stack((
                    error[mask],
                    coherence_energy[:, None] * (value[None, :] - lagged_query),
                ), axis=1)
                coefficients = np.einsum(
                    "mij,mjd->mid", np.linalg.pinv(gram, hermitian=True), rhs,
                    optimize=True,
                )
                block_address = (
                    active_current[:, :, None] * coefficients[:, 0, None, :]
                    + previous[:, :, None] * coefficients[:, 1, None, :]
                )
                update[mask] = self.eta_rows[mask, :, None] * block_address

        if np.any(self.is_pair_replay_block):
            mask = self.is_pair_replay_block
            if not self.has_previous or self.previous_value is None:
                update[mask] = (
                    self.eta_rows[mask, :, None]
                    * current[mask, :, None]
                    * error[mask, None, :]
                )
            else:
                active_current = current[mask]
                previous = self.previous[mask]
                current_energy = np.sum(active_current * active_current, axis=1)
                previous_energy = np.sum(previous * previous, axis=1)
                overlap = np.sum(active_current * previous, axis=1)
                gram = np.empty((len(active_current), 2, 2), dtype=np.float64)
                gram[:, 0, 0] = current_energy
                gram[:, 0, 1] = overlap
                gram[:, 1, 0] = overlap
                gram[:, 1, 1] = previous_energy
                lagged_query = np.einsum(
                    "mkd,mk->md", self.state[mask], previous, optimize=True
                )
                rhs = np.stack((
                    error[mask],
                    self.previous_value[None, :] - lagged_query,
                ), axis=1)
                coefficients = np.einsum(
                    "mij,mjd->mid", np.linalg.pinv(gram, hermitian=True), rhs,
                    optimize=True,
                )
                block_address = (
                    active_current[:, :, None] * coefficients[:, 0, None, :]
                    + previous[:, :, None] * coefficients[:, 1, None, :]
                )
                update[mask] = self.eta_rows[mask, :, None] * block_address

        if np.any(self.is_lag_orthogonal_erase):
            mask = self.is_lag_orthogonal_erase
            # Spatial QED: use the component of the previous address that the
            # current key cannot represent as a second erase probe, while the
            # actual write remains a single rank-one edit along the current
            # key.  Squared coherence is structural: it makes the correction
            # vanish for unrelated jumps and for identical consecutive keys.
            effective_error = error[mask].copy()
            if self.has_previous:
                active_current = current[mask]
                previous = self.previous[mask]
                current_energy = np.maximum(
                    np.sum(active_current * active_current, axis=1), 1e-12
                )
                previous_energy = np.maximum(
                    np.sum(previous * previous, axis=1), 1e-12
                )
                overlap = np.sum(active_current * previous, axis=1)
                previous_null = previous - (
                    overlap / current_energy
                )[:, None] * active_current
                coherence_energy = np.clip(
                    overlap ** 2 / (current_energy * previous_energy), 0.0, 1.0
                )
                erase_address = coherence_energy[:, None] * previous_null
                stale_read = np.einsum(
                    "mkd,mk->md", self.state[mask], erase_address, optimize=True
                )
                effective_error -= stale_read
            update[mask] = (
                self.eta_rows[mask, :, None]
                * current[mask, :, None]
                * effective_error[:, None, :]
            )

        structural = self.is_structural_global | self.is_structural_spectral
        if np.any(structural):
            mask = structural
            address = current[mask].copy()
            if self.has_previous:
                previous = self.previous[mask]
                overlap = np.sum(previous * current[mask], axis=1)
                previous_energy = np.maximum(np.sum(previous * previous, axis=1), 1e-12)
                current_energy = np.maximum(np.sum(current[mask] * current[mask], axis=1), 1e-12)
                rho2 = np.clip(overlap * overlap / (previous_energy * current_energy), 0.0, 1.0)
                address -= (rho2 * overlap / previous_energy)[:, None] * previous
                spectral_mask = self.is_structural_spectral[mask]
                if np.any(spectral_mask):
                    current_pairs = current[mask][spectral_mask].reshape((-1, self.frequencies, 2))
                    previous_pairs = previous[spectral_mask].reshape((-1, self.frequencies, 2))
                    pair_overlap = np.sum(previous_pairs * current_pairs, axis=2)
                    pair_previous_energy = np.maximum(np.sum(previous_pairs * previous_pairs, axis=2), 1e-12)
                    pair_current_energy = np.maximum(np.sum(current_pairs * current_pairs, axis=2), 1e-12)
                    pair_rho2 = np.clip(
                        pair_overlap * pair_overlap / (pair_previous_energy * pair_current_energy),
                        0.0, 1.0,
                    )
                    strength = (
                        (1.0 - rho2[spectral_mask])[:, None]
                        * self.scale[None, :] * pair_rho2
                    )
                    pair_projection = (
                        strength * pair_overlap / pair_previous_energy
                    )[:, :, None] * previous_pairs
                    structural_rows = np.flatnonzero(spectral_mask)
                    address[structural_rows] -= pair_projection.reshape((-1, self.frequencies * 2))
            update[mask] = self.eta_rows[mask, :, None] * address[:, :, None] * error[mask, None, :]

        if np.any(self.is_band_fraction):
            mask = self.is_band_fraction
            address = current[mask].copy()
            if self.has_previous:
                previous = self.previous[mask]
                overlap = np.sum(previous * current[mask], axis=1)
                previous_energy = np.maximum(np.sum(previous * previous, axis=1), 1e-12)
                address -= ((self.bands - 1.0) / self.bands * overlap / previous_energy)[:, None] * previous
                current_pairs = current[mask].reshape((-1, self.frequencies, 2))
                previous_pairs = previous.reshape((-1, self.frequencies, 2))
                pair_overlap = np.sum(previous_pairs * current_pairs, axis=2)
                pair_energy = np.maximum(np.sum(previous_pairs * previous_pairs, axis=2), 1e-12)
                pair_projection = (
                    (self.scale[None, :] / self.bands) * pair_overlap / pair_energy
                )[:, :, None] * previous_pairs
                address -= pair_projection.reshape((-1, self.frequencies * 2))
            update[mask] = self.eta_rows[mask, :, None] * address[:, :, None] * error[mask, None, :]

        no_band = (
            self.is_exact_global | self.is_dual_global | self.is_isometric_global | self.is_cubic_compensation
            | self.is_quintic_compensation | self.is_septic_compensation
            | self.is_exact_pair
            | self.is_energy_blend | self.is_coherence_blend
        )
        if np.any(no_band):
            mask = no_band
            address = current[mask].copy()
            if self.has_previous:
                previous = self.previous[mask]
                overlap = np.sum(previous * current[mask], axis=1)
                previous_energy = np.maximum(np.sum(previous * previous, axis=1), 1e-12)
                global_projection = (overlap / previous_energy)[:, None] * previous

                current_pairs = current[mask].reshape((-1, self.frequencies, 2))
                previous_pairs = previous.reshape((-1, self.frequencies, 2))
                pair_overlap = np.sum(previous_pairs * current_pairs, axis=2)
                pair_energy = np.maximum(np.sum(previous_pairs * previous_pairs, axis=2), 1e-12)
                pair_projection = (
                    pair_overlap / pair_energy
                )[:, :, None] * previous_pairs
                local_projection = pair_projection.reshape((-1, self.frequencies * 2))

                selected_families = np.asarray([
                    self.specs[index].family for index in np.flatnonzero(mask)
                ])
                exact_global = selected_families == "exact_global"
                dual_global = selected_families == "dual_biorthogonal"
                isometric_global = selected_families == "isometric_global"
                cubic_compensation = selected_families == "cubic_compensation"
                quintic_compensation = selected_families == "quintic_compensation"
                septic_compensation = selected_families == "septic_compensation"
                exact_pair = selected_families == "exact_pair"
                energy_blend = selected_families == "energy_blend"
                coherence_blend = selected_families == "coherence_blend"
                address[exact_global] -= global_projection[exact_global]
                if np.any(dual_global):
                    projected = current[mask][dual_global] - global_projection[dual_global]
                    coupling = np.sum(projected * current[mask][dual_global], axis=1)
                    current_energy = np.maximum(
                        np.sum(current[mask][dual_global] ** 2, axis=1), 1e-12
                    )
                    dual_address = np.empty_like(projected)
                    regular = coupling > 1e-12
                    dual_address[regular] = projected[regular] / coupling[regular, None]
                    # Moore-Penrose minimum-norm compromise when the two
                    # constraints collapse onto the same key.
                    dual_address[~regular] = (
                        0.5 * current[mask][dual_global][~regular]
                        / current_energy[~regular, None]
                    )
                    address[dual_global] = dual_address
                if np.any(isometric_global):
                    # Maximum-progress direction subject to exact protection of
                    # the previous key and the same write norm as vanilla Delta.
                    projected = current[mask][isometric_global] - global_projection[isometric_global]
                    projected_norm = np.linalg.norm(projected, axis=1)
                    current_norm = np.linalg.norm(current[mask][isometric_global], axis=1)
                    scale = np.divide(
                        current_norm,
                        projected_norm,
                        out=np.zeros_like(current_norm),
                        where=projected_norm > 1e-12,
                    )
                    address[isometric_global] = projected * scale[:, None]
                compensation = (
                    cubic_compensation | quintic_compensation | septic_compensation
                )
                if np.any(compensation):
                    # Repeated bounded compensation in the null space of the
                    # current key. Orders 1/2/3 map old overlap c to c^3/c^5/c^7
                    # without changing the current Delta response.
                    active_current = current[mask][compensation]
                    active_previous = previous[compensation]
                    active_overlap = overlap[compensation]
                    active_previous_energy = previous_energy[compensation]
                    active_current_energy = np.maximum(
                        np.sum(active_current * active_current, axis=1), 1e-12
                    )
                    coherence = active_overlap / np.sqrt(
                        active_previous_energy * active_current_energy
                    )
                    orders = (
                        cubic_compensation[compensation].astype(np.int64)
                        + 2 * quintic_compensation[compensation].astype(np.int64)
                        + 3 * septic_compensation[compensation].astype(np.int64)
                    )
                    coherence2 = coherence ** 2
                    series = np.ones_like(coherence)
                    series += (orders >= 2) * coherence2
                    series += (orders >= 3) * coherence2 ** 2
                    alpha = coherence * series
                    current_norm = np.sqrt(active_current_energy)
                    current_unit = active_current / current_norm[:, None]
                    previous_unit = active_previous / np.sqrt(active_previous_energy)[:, None]
                    previous_null = previous_unit - coherence[:, None] * current_unit
                    address[compensation] = current_norm[:, None] * (
                        current_unit - alpha[:, None] * previous_null
                    )
                address[exact_pair] -= local_projection[exact_pair]
                if np.any(energy_blend):
                    global_energy = np.sum(global_projection[energy_blend] ** 2, axis=1)
                    local_energy = np.maximum(np.sum(local_projection[energy_blend] ** 2, axis=1), 1e-12)
                    alpha = np.clip(global_energy / local_energy, 0.0, 1.0)
                    address[energy_blend] -= (
                        alpha[:, None] * global_projection[energy_blend]
                        + (1.0 - alpha)[:, None] * local_projection[energy_blend]
                    )
                if np.any(coherence_blend):
                    active_overlap = pair_overlap[coherence_blend]
                    alpha = np.clip(
                        np.mean(active_overlap, axis=1) ** 2
                        / np.maximum(np.mean(active_overlap ** 2, axis=1), 1e-12),
                        0.0, 1.0,
                    )
                    address[coherence_blend] -= (
                        alpha[:, None] * global_projection[coherence_blend]
                        + (1.0 - alpha)[:, None] * local_projection[coherence_blend]
                    )
            update[mask] = self.eta_rows[mask, :, None] * address[:, :, None] * error[mask, None, :]

        if np.any(self.is_band):
            indices = np.flatnonzero(self.is_band)
            residual = np.broadcast_to(value, (len(indices), len(value))).copy()
            for band in range(self.bands):
                start = band * self.band_width
                stop = start + self.band_width
                band_key = current[indices, start:stop]
                prediction = np.einsum(
                    "mkd,mk->md", self.state[indices, start:stop], band_key, optimize=True
                )
                band_error = residual - prediction
                update[indices, start:stop] = (
                    self.eta_rows[indices, start:stop, None]
                    * band_key[:, :, None] * band_error[:, None, :]
                )
                residual -= prediction

        self.state[self.active] += update[self.active]
        self.previous[:] = key
        self.previous_value = np.asarray(value, dtype=np.float64).copy()
        self.has_previous = True
        norms = np.max(np.abs(self.state), axis=(1, 2))
        bad = (~np.isfinite(norms)) | (norms > 1e12)
        self.active[bad] = False
        self.state[bad] = 0.0


def run_case(environment, seed, length, specs):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(cfg, environment, seed, length)
    intervals = external.variable_intervals(length, interval_seed)
    scale = external.frequency_scale(case, cfg)
    bank = SpectralBank(specs, case.keys.shape[1], case.observations.shape[1], scale)
    total = np.zeros(len(specs), dtype=np.float64)
    count = 0
    for step, index_value in enumerate(case.path):
        key = case.keys[int(index_value)]
        bank.advance(float(intervals[step]))
        if step >= length // 2 and case.eval_mask[step] and int(case.kinds[step]) in (1, 2):
            total += np.sum((bank.read(key) - case.targets[step][None, :]) ** 2, axis=1)
            count += 1
        bank.observe(key, case.observations[step])
    return [{
        "environment": environment, "seed": seed, "horizon": length,
        "family": spec.family, "config": spec.name,
        "mse": float(score / count), "stable": bool(active),
    } for spec, score, active in zip(specs, total, bank.active)]


def parallel(tasks, workers=6):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["family"], row["config"]), []).append(row)
    selected = {}
    for (family, config), items in grouped.items():
        stable = all(x["stable"] and np.isfinite(x["mse"]) for x in items)
        score = float(np.mean([x["mse"] for x in items])) if stable else math.inf
        if family not in selected or score < selected[family]["validation_mse"]:
            selected[family] = {"config": config, "validation_mse": score}
    return selected


def summarize(rows):
    groups = {}
    lookup = {(x["environment"], x["seed"], x["family"]): x["mse"] for x in rows}
    for row in rows:
        groups.setdefault((row["environment"], row["family"]), []).append(row)
    output = []
    for (env, family), items in sorted(groups.items()):
        values = np.asarray([x["mse"] for x in items])
        wins = "" if family == "delta" else sum(
            lookup[(env, seed, family)] < lookup[(env, seed, "delta")] for seed in TEST_SEEDS[:3]
        )
        output.append({
            "environment": env, "family": family, "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)), "wins_vs_delta": wins,
            "stable_seeds": int(sum(x["stable"] for x in items)),
        })
    return output


def make_report(selected, summary):
    lines = ["# Spectral prefix-compatible combination search", "", "## Selected", ""]
    for family, info in sorted(selected.items()):
        lines.append(f"- {family}: `{info['config']}` ({info['validation_mse']:.6f})")
    lines.extend(["", "## Frozen 65K test", "", "| Environment | Delta | Query protect | Wavelength Delta | Spectral protect | Hybrid protect | Combined protect | Band residual | Best |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    table = {(x["environment"], x["family"]): x for x in summary}
    families = ("query_protect", "wavelength_delta", "spectral_protect", "hybrid_protect", "combined_protect", "band_residual")
    for env in ENVS:
        delta = table[(env, "delta")]["mse_mean"]
        values = {f: table[(env, f)]["mse_mean"] for f in families}
        best = min(values, key=values.get)
        gain = 100.0 * (delta - values[best]) / delta
        lines.append(f"| {env} | {delta:.6f} | {values['query_protect']:.6f} | {values['wavelength_delta']:.6f} | {values['spectral_protect']:.6f} | {values['hybrid_protect']:.6f} | {values['combined_protect']:.6f} | {values['band_residual']:.6f} | {best} {gain:+.2f}% |")
    lines.extend(["", "## Family means", "", "| Family | Mean MSE | Mean gain | Conditions won |", "|---|---:|---:|---:|"])
    delta_mean = float(np.mean([x["mse_mean"] for x in summary if x["family"] == "delta"]))
    for family in sorted({x["family"] for x in summary}):
        items = [x for x in summary if x["family"] == family]
        mean = float(np.mean([x["mse_mean"] for x in items]))
        gain = 100.0 * (delta_mean - mean) / delta_mean
        won = sum(x["mse_mean"] < table[(x["environment"], "delta")]["mse_mean"] for x in items)
        lines.append(f"| {family} | {mean:.6f} | {gain:+.2f}% | {won}/6 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = candidates()
    val_rows = parallel([(env, seed, 16384, specs) for env in ENVS for seed in VAL_SEEDS])
    write_csv(OUT / "validation.csv", val_rows)
    selected = select(val_rows)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    by_name = {x.name: x for x in specs}
    frozen = tuple(by_name[selected[family]["config"]] for family in sorted(selected))
    test_rows = parallel([(env, seed, 65536, frozen) for env in ENVS for seed in TEST_SEEDS[:3]])
    write_csv(OUT / "per_seed.csv", test_rows)
    summary = summarize(test_rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(make_report(selected, summary), encoding="utf-8")


if __name__ == "__main__":
    main()
