"""Pure pilot selection and capacity/time decision rules for frozen configuration."""
from __future__ import annotations

from collections import defaultdict, deque
from math import floor

import numpy as np

from src.data.golden_production import quota_order


def select_pilot_cells(rows: list[dict], count: int = 30, *, spread: bool = False) -> list[dict]:
    """Round-robin seed-sorted density/mode partitions within one family."""
    partitions = defaultdict(list)
    for row in rows:
        if row['geometry']['geometry_pass'] and row['geometry']['separated']:
            recipe = row['recipe']
            partitions[(recipe['density_bin'], recipe.get('mode', 'random_field'))].append(row)
    keys = sorted(partitions)
    if spread and 0 < count < len(keys):
        keys = [keys[i] for i in np.linspace(0, len(keys) - 1, count, dtype=int)]
    queues = [deque(sorted(partitions[key], key=lambda row: row['seed'])) for key in keys]
    chosen = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue:
                chosen.append(queue.popleft())
            if len(chosen) == count:
                break
    return chosen


def included_family(*, regenerated: bool, geometry_unique: int, solved: int,
                    converged: int, cubic: int, capacity: int) -> bool:
    return (regenerated and geometry_unique >= 400 and solved == 30
            and converged >= 27 and 2 * cubic >= converged and capacity >= 150)


def supported_bins(pilot_counts: dict[int, int], capacity_counts: dict[int, int]) -> list[int]:
    return [b for b in range(10) if pilot_counts.get(b, 0) >= 15 and capacity_counts.get(b, 0) >= 5]


def nu_span(values: list[float], seed: int, replicates: int = 2000,
            *, strata: list[tuple[str, int]] | None = None) -> dict:
    data = np.asarray(values, dtype=float)
    if not len(data) or not np.isfinite(data).all() or replicates <= 0:
        raise ValueError('finite pilot nu observations and positive replicates required')
    if strata is not None and len(strata) != len(data):
        raise ValueError('strata must match observations')
    rng = np.random.default_rng(seed + 5)
    groups = [data] if strata is None else [data[[key == group for key in strata]]
                                            for group in sorted(set(strata))]
    minima = np.full(replicates, np.inf)
    maxima = np.full(replicates, -np.inf)
    for group in groups:
        draws = rng.choice(group, (replicates, len(group)), replace=True)
        minima = np.minimum(minima, draws.min(axis=1))
        maxima = np.maximum(maxima, draws.max(axis=1))
    low, high = np.quantile(maxima - minima, [0.025, 0.975])
    return {'span': float(np.ptp(data)), 'ci_low': float(low), 'ci_high': float(high),
            'include_nu': bool(high >= 0.05), 'observations': len(data),
            'singleton_strata': sum(len(group) == 1 for group in groups)}


def runtime_projection(rows: list[dict], elapsed: float, capacity: dict[str, int],
                       seed: int, *, replicates: int = 10000) -> dict:
    """Bootstrap wall time at capacity-constrained family quotas.

    Per-attempt costs are scaled to measured wall time (including concurrent
    workers and overhead); resampling preserves each family's sample size.
    Replicates with no successes in an active family have infinite required
    time, so sparse evidence cannot justify an optimistic freeze.
    """
    if not rows or not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('positive observed wall time and attempts required')
    families = sorted(capacity)
    rng = np.random.default_rng(seed + 1)
    costs = np.full((replicates, len(families)), np.inf)
    attempts_per_cell = np.full_like(costs, np.inf)
    total_cost = sum(row['elapsed_seconds'] for row in rows)
    if total_cost <= 0:
        raise ValueError('positive recorded attempt costs required')
    scale = elapsed / total_cost
    for column, family in enumerate(families):
        observations = [row for row in rows if row['family'] == family]
        if not observations:
            continue
        seconds = np.array([row['elapsed_seconds'] for row in observations])
        successes = np.array([row['outcome'] == 'accepted' for row in observations])
        indices = rng.integers(len(observations), size=(replicates, len(observations)))
        wins = successes[indices].sum(axis=1)
        duration = seconds[indices].sum(axis=1) * scale
        np.divide(duration, wins, out=costs[:, column], where=wins > 0)
        np.divide(len(observations), wins, out=attempts_per_cell[:, column], where=wins > 0)
    cap = min(10000, floor(0.9 * sum(min(v, 2000) for v in capacity.values())))
    # Wall time is monotone over the seeded quota prefixes. Joint feasibility
    # need not be: the allowed attempts also increase with the target, and
    # family yields differ. Evaluate every prefix up to the wall-time limit.
    columns = {family: index for index, family in enumerate(families)}
    seconds = np.zeros(replicates)
    attempts = np.zeros(replicates)
    time_limited_target = 0
    qualified_target = 0
    success_probability = 0.0
    for target, family in enumerate(quota_order(capacity, seed), start=1):
        if target > cap:
            break
        column = columns[family]
        seconds += costs[:, column]
        attempts += attempts_per_cell[:, column]
        within_time = seconds <= 120 * 3600
        if np.mean(within_time) < 0.975:
            break
        time_limited_target = target
        probability = float(np.mean(within_time & (attempts <= 10 * target)))
        if probability >= 0.975:
            qualified_target = target
            success_probability = probability
    return {'replicates': replicates, 'capacity_ceiling': cap,
            'target_at_97_5_percent_within_120h': qualified_target,
            'time_limited_target': time_limited_target, 'success_probability': success_probability,
            'family_capacity': capacity,
            'limitations': 'Family-pooled empirical yield and cost; extrapolation assumes stationary acceptance, slot availability and wall-time scaling.'}
