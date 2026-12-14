"""State estimation for simulated Cartesian position observations."""

from dataclasses import dataclass
from math import ceil

import numpy as np

MU = 398600.4418  # km³/s²
METHODS = ("cv", "ekf", "gated")
IDENTITY = np.eye(6)
I3 = np.eye(3)
# Chi-square quantiles for a 3-dimensional position measurement.
GATE = 16.26623619623813  # 99.9%
COVERAGE_LIMIT = 7.814727903251179  # 95%


@dataclass
class Estimate:
    state: np.ndarray
    covariance: np.ndarray
    status: np.ndarray
    nis: np.ndarray
    alert: np.ndarray


def derivative(state: np.ndarray) -> np.ndarray:
    position = state[:3]
    radius = np.linalg.norm(position)
    if radius < 1000:
        raise ValueError("Estimated state is outside the supported simulation domain")
    return np.r_[state[3:], -MU * position / radius**3]


def _variational_derivative(state, transition):
    position = state[:3]
    radius = np.linalg.norm(position)
    rate = derivative(state)
    jacobian = MU * (3 * np.outer(position, position) / radius**5 - I3 / radius**3)
    return rate, np.vstack((transition[3:], jacobian @ transition[:3]))


def propagate(state, dt, method):
    if method == "cv":
        transition = IDENTITY.copy()
        transition[:3, 3:] = dt * I3
        return transition @ state, transition

    steps = ceil(dt / 30)
    step = dt / steps
    transition = IDENTITY.copy()
    for _ in range(steps):
        k1, p1 = _variational_derivative(state, transition)
        k2, p2 = _variational_derivative(state + step / 2 * k1, transition + step / 2 * p1)
        k3, p3 = _variational_derivative(state + step / 2 * k2, transition + step / 2 * p2)
        k4, p4 = _variational_derivative(state + step * k3, transition + step * p3)
        state = state + (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        transition = transition + (step / 6) * (p1 + 2 * p2 + 2 * p3 + p4)
    return state, transition


def process_covariance(dt, spectral_density):
    return spectral_density * np.kron(
        [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], I3
    )


def estimate(times, observations, sigma, method, spectral_density):
    """Estimate a sequence in km and km/s, retaining a row for missing observations."""
    times = np.asarray(times, dtype=float)
    observations = np.asarray(observations, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if times.ndim != 1 or observations.shape != (len(times), 3) or sigma.shape != times.shape:
        raise ValueError("Expected time, position and sigma arrays with matching row counts")
    if len(times) < 2 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("At least two finite and strictly increasing times are required")
    if np.any(np.diff(times) > 600):
        raise ValueError("Sample intervals above 600 s require explicit missing rows")
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("Position standard deviations must be finite and positive")
    observed = np.isfinite(observations).all(axis=1)
    if not np.all(observed | np.isnan(observations).all(axis=1)):
        raise ValueError("Each position must contain three finite coordinates or three missing values")
    if method not in METHODS or not np.isfinite(spectral_density) or spectral_density < 0:
        raise ValueError("Invalid estimator or process-noise setting")
    valid = np.flatnonzero(observed)
    if len(valid) < 2:
        raise ValueError("Two complete position measurements are required to initialize")

    first, second = valid[:2]
    dt = times[second] - times[first]
    state = np.r_[observations[second], (observations[second] - observations[first]) / dt]
    # Position/velocity covariance from the shared second measurement.
    position_variance = sigma[second] ** 2
    velocity_variance = (sigma[first] ** 2 + position_variance) / dt**2 + 0.35**2
    covariance = np.kron(
        [[position_variance, position_variance / dt], [position_variance / dt, velocity_variance]],
        I3,
    )
    states = np.full((len(times), 6), np.nan)
    covariances = np.full((len(times), 6, 6), np.nan)
    statuses = np.full(len(times), "initializing", dtype="U24")
    nis = np.full(len(times), np.nan)
    alerts = np.zeros(len(times), dtype=bool)
    states[second] = state
    covariances[second] = covariance
    statuses[second] = "initialized"

    noise_by_dt = {}
    high_count = 0
    for index in range(second + 1, len(times)):
        dt = times[index] - times[index - 1]
        if dt not in noise_by_dt:
            noise_by_dt[dt] = process_covariance(dt, spectral_density)
        state, transition = propagate(state, dt, method)
        covariance = transition @ covariance @ transition.T + noise_by_dt[dt]
        status = "predicted_gap"
        if observed[index]:
            residual = observations[index] - state[:3]
            noise = sigma[index] ** 2
            innovation = covariance[:3, :3] + noise * I3
            nis[index] = residual @ np.linalg.solve(innovation, residual)
            high_count = high_count + 1 if nis[index] > GATE else 0
            alerts[index] = high_count >= 3
            status = "rejected_measurement"
            if method != "gated" or nis[index] <= GATE:
                gain = np.linalg.solve(innovation, covariance[:3, :]).T
                state = state + gain @ residual
                joseph = IDENTITY.copy()
                joseph[:, :3] -= gain
                covariance = joseph @ covariance @ joseph.T + noise * gain @ gain.T
                status = "updated"
        else:
            high_count = 0
        covariance = (covariance + covariance.T) / 2
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError(f"Estimator produced a non-finite result at row {index + 1}")
        states[index], covariances[index], statuses[index] = state, covariance, status

    return Estimate(states, covariances, statuses, nis, alerts)
