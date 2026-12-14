"""Generate group-disjoint simulated orbit classification datasets."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from orbit import MU, estimate

FAMILIES = {
    "low_inclination": ((0.025, 0.115), (8, 29)),
    "high_inclination": ((0.020, 0.110), (53, 76)),
    "eccentric": ((0.22, 0.41), (13, 73)),
}
UNFAMILIAR = {
    "middle_inclination": ((0.025, 0.115), (31, 51)),
    "near_polar": ((0.025, 0.115), (82, 100)),
    "intermediate_eccentricity": ((0.130, 0.200), (13, 73)),
    "larger_orbit_overlap": ((0.025, 0.105), (55, 73)),
}
SPLITS = {"train": 80, "select": 18, "calibrate": 18, "policy": 18, "test": 48, "unknown": 40}
CONDITIONS = ("nominal", "gaps", "corrupted")
WINDOW = 20
STARTS = (8, 28, 48, 68)
TIME = np.arange(96) * 60.0
ESTIMATOR_Q = 0.0


def _rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def positions(family, rng):
    """Adapt Project 2's Kepler simulator to overlapping orbital sizes."""
    (emin, emax), (imin, imax) = (FAMILIES | UNFAMILIAR)[family]
    a_range = (28500, 36000) if family == "larger_orbit_overlap" else (12200, 25200)
    a = rng.uniform(*a_range)
    e = rng.uniform(emin, emax)
    i = np.deg2rad(rng.uniform(imin, imax))
    node, argument, mean0 = rng.uniform(0, 2 * np.pi, size=3)
    mean = (mean0 + np.sqrt(MU / a**3) * TIME) % (2 * np.pi)
    eccentric = mean.copy()
    for _ in range(10):
        eccentric -= (eccentric - e * np.sin(eccentric) - mean) / (1 - e * np.cos(eccentric))
    c, s = np.cos(i), np.sin(i)
    rotation = _rotation_z(node) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ _rotation_z(argument)
    return a * np.column_stack((
        np.cos(eccentric) - e,
        np.sqrt(1 - e**2) * np.sin(eccentric),
        np.zeros(len(TIME)),
    )) @ rotation.T


def observed_sequence(truth, condition, seed):
    rng = np.random.default_rng(seed)
    sigma = np.full(len(TIME), rng.uniform(0.08, 0.32))
    noise = rng.standard_normal(truth.shape)
    if condition == "corrupted":
        sigma *= rng.uniform(4, 9)
    observations = truth + sigma[:, None] * noise
    if condition != "nominal":
        for start, length in ((rng.integers(12, 22), rng.integers(8, 15)),
                              (rng.integers(51, 61), rng.integers(14, 23))):
            observations[start:start + length] = np.nan
    if condition == "corrupted":
        valid = np.flatnonzero(np.isfinite(observations[:, 0]) & (np.arange(len(TIME)) >= 8))
        spikes = rng.choice(valid, size=8, replace=False)
        offsets = rng.standard_normal((8, 3))
        observations[spikes] += sigma[spikes, None] * 18 * offsets / np.linalg.norm(offsets, axis=1)[:, None]
    return observations, sigma


def channels(state, covariance, status):
    state, covariance, status = map(np.asarray, (state, covariance, status))
    rows = len(state)
    if state.shape != (rows, 6) or covariance.shape != (rows, 6, 6) or status.shape != (rows,):
        raise ValueError("Invalid state, covariance, or status shape")
    if not np.isin(status, ("initialized", "updated", "predicted_gap", "rejected_measurement")).all():
        raise ValueError("Window must follow estimator initialization")
    position_variance = np.trace(covariance[:, :3, :3], axis1=1, axis2=2)
    if not np.isfinite(state).all() or not np.isfinite(position_variance).all() or np.any(position_variance < 0):
        raise ValueError("Invalid state or position covariance")
    raw = np.column_stack((
        state,
        np.log1p(np.sqrt(position_variance)),
        status == "predicted_gap",
        status == "rejected_measurement",
    ))
    position, velocity = state[:, :3], state[:, 3:]
    radius = np.linalg.norm(position, axis=1)
    angular_momentum = np.cross(position, velocity)
    if np.any(radius <= 0) or np.any(np.linalg.norm(angular_momentum, axis=1) == 0):
        raise ValueError("Orbital feature calculation needs a nondegenerate state")
    eccentricity = np.linalg.norm(np.cross(velocity, angular_momentum) / MU - position / radius[:, None], axis=1)
    inclination = np.arctan2(np.linalg.norm(angular_momentum[:, :2], axis=1), angular_momentum[:, 2])
    specific_energy = np.sum(velocity**2, axis=1) / 2 - MU / radius
    features = np.column_stack((eccentricity, inclination, specific_energy))
    return np.column_stack((raw, features)).astype(np.float32)


def _simulate(item):
    split, family, base, seed = item
    truth = positions(family, np.random.default_rng([*seed, 0]))
    windows, scenarios, starts = [], [], []
    for condition in CONDITIONS:
        observations, sigma = observed_sequence(truth, condition, [*seed, 1])
        fit = estimate(TIME, observations, sigma, "gated", ESTIMATOR_Q)
        for start in STARTS:
            take = slice(start, start + WINDOW)
            windows.append(channels(fit.state[take], fit.covariance[take], fit.status[take]))
            scenarios.append(condition)
            starts.append(start)
    return split, family, base, np.stack(windows), scenarios, starts


def make_data(output, seed, workers, smoke):
    counts = {split: 3 for split in SPLITS} if smoke else SPLITS
    tasks = []
    for split_idx, (split, size) in enumerate(counts.items()):
        families = UNFAMILIAR if split == "unknown" else FAMILIES
        for family_idx, family in enumerate(families):
            for index in range(size):
                base = f"{split}-{family}-{index:03d}"
                tasks.append((split, family, base, [seed, split_idx, family_idx, index]))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".dataset-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        with (stage / "manifest.csv").open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("split", "family", "trajectory", "seed_key"))
            writer.writerows((*task[:3], ".".join(map(str, task[3]))) for task in tasks)
        grouped = {split: [] for split in counts}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_simulate, tasks, chunksize=4):
                grouped[result[0]].append(result)
        for split, entries in grouped.items():
            np.savez_compressed(
                stage / f"{split}.npz",
                windows=np.concatenate([row[3] for row in entries]),
                family=np.repeat([row[1] for row in entries], len(CONDITIONS) * len(STARTS)),
                trajectory=np.repeat([row[2] for row in entries], len(CONDITIONS) * len(STARTS)),
                condition=np.concatenate([row[4] for row in entries]),
                start=np.concatenate([row[5] for row in entries]),
            )
        stage.rename(output)
    print(f"Generated {len(tasks)} independent trajectories and {len(tasks)*len(CONDITIONS)*len(STARTS)} windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=32026)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1:
        parser.error("Seed must be non-negative and workers must be positive")
    make_data(args.out, args.seed, args.workers, args.smoke)
