"""Deterministic v1.2 pilot/production attempt stream and durable journal."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.fea.golden_properties import GoldenProperties, golden_properties
from src.geometry.golden_families import GOLDEN_FAMILIES, sample_and_rasterize
from src.geometry.golden_random_field import rasterize_random_field, sample_random_field
from src.validation.golden_acceptance import GeometryRecord, check_geometry
from src.validation.golden_labels import LabelLimits, PropertyRecord, validate_labels


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_digest() -> str:
    """Bind campaign evidence to the actual changed source tree, including untracked files."""
    root = Path(__file__).resolve().parents[1]
    paths = [*root.glob("*/golden_*.py"), *root.glob("*/run_golden_*.py"),
             *root.glob("*/prepare_golden_*.py"), *root.glob("*/select_golden_*.py"),
             *root.glob("*/finalize_golden_*.py"), *root.glob("*/qualify_golden*.py"),
             *root.glob("*/generate_golden*.py"), *root.glob("*/audit_golden*.py"),
             *root.glob("*/package_golden*.py"),
             root / "geometry/voxelize.py", root / "fea/property_extraction.py", root / "voigt.py",
             root / "data/probe_golden_capacity.py", root / "evaluation_golden.py", root / "evaluate_golden.py"]
    result = hashlib.sha256()
    for path in sorted(paths):
        result.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return result.hexdigest()


def quota_order(capacity: dict[str, int], seed: int):
    """Yield the capacity-capped allocation sequence in seeded family passes."""
    rng = np.random.default_rng(seed + 6)
    result = dict.fromkeys(sorted(capacity), 0)
    while True:
        advanced = False
        for family in rng.permutation(sorted(result)):
            if result[family] < min(capacity[family], 2000):
                result[family] += 1
                advanced = True
                yield str(family)
        if not advanced:
            return


def quotas(target: int, capacity: dict[str, int], seed: int) -> dict[str, int]:
    """Allocate one cell per eligible family in seeded passes."""
    if not 0 <= target <= sum(min(value, 2000) for value in capacity.values()):
        raise ValueError('target exceeds capped capacity')
    result = dict.fromkeys(sorted(capacity), 0)
    order = quota_order(capacity, seed)
    for _ in range(target):
        result[next(order)] += 1
    return result


def validate_config(config: dict, *, pilot: bool, allow_pre_release: bool = False) -> None:
    families = config['families']
    if not families or len(set(families)) != len(families):
        raise ValueError('invalid family set')
    if not set(families) <= set(GOLDEN_FAMILIES) | {'sym_random_field'}:
        raise ValueError('unsupported production family')
    if config['resolution'] != 64 or config['tau_nd'] != 0.02:
        raise ValueError('resolution and separation threshold are locked')
    if not 0 <= config['eps_open'] <= 0.04 or not 0.01 <= config['hs_slack'] <= 0.05:
        raise ValueError('unresolved or invalid filter calibration')
    if type(config['include_nu']) is not bool:
        raise ValueError('conditioning decision must be resolved')
    solver = config['solver']
    if (solver['relative_tolerance'] != 1e-8 or solver['reduction_order'] != 'fixed'
            or min(solver['workers'], solver['threads_per_worker']) < 1):
        raise ValueError('invalid solver settings')
    if config['base_material'] != {'E': 1.0, 'nu': 0.3}:
        raise ValueError('base material is locked')
    for family in families:
        bins = config['supported_bins'][family]
        if not bins or len(set(bins)) != len(bins) or not set(bins) <= set(range(10)):
            raise ValueError(f'invalid supported bins for {family}')
    if not pilot:
        provisional = config.get('pre_release', False)
        if provisional and not allow_pre_release:
            raise ValueError('provisional evidence cannot authorize golden production')
        target = config['target_cells']
        capacity = config['observed_capacity'] if provisional else config['capacity']
        if set(capacity) != set(families) or any(v < 1 for v in capacity.values()):
            raise ValueError('invalid capacity evidence')
        if not provisional:
            if (config.get('phase0_evidence', {}).get('converged') is not True
                    or config.get('cross_check', {}).get('method') != 'solid_hex8'
                    or config['cross_check'].get('same_discretisation_error') != 1e-4):
                raise ValueError('qualified generation requires converged capacity and approved reference protocol')
            by_bin = config.get('capacity_by_bin') or {}
            if set(by_bin) != set(families) or any(
                    set(map(int, by_bin[f])) != set(config['supported_bins'][f])
                    or sum(by_bin[f].values()) != capacity[f] for f in families):
                raise ValueError('supported-bin capacity does not reconcile')
            converged = config.get('converged_capacity', capacity)
            if set(converged) != set(families) or any(
                    converged[f] < 150 or capacity[f] > converged[f] for f in families):
                raise ValueError('invalid family inclusion capacity evidence')
        if not (1 if provisional else 2000) <= target <= min(10000, int(0.9 * sum(min(value, 2000) for value in capacity.values()))):
            raise ValueError('target violates converged capacity limits')
        quotas(target, capacity, config['master_seed'])


def generate(config: dict, family: str, slot: int, attempt: int):
    if family == 'sym_random_field':
        settings = config['random_field']
        recipe = sample_random_field(slot, attempt, master_seed=config['master_seed'],
            five_family_converged_capacity=config['five_family_converged_capacity'],
            release_floor=2000, max_frequency=settings['max_frequency'],
            mode_count=settings['mode_count'], translations=tuple(map(tuple, settings['translations'])))
        grid, metadata = rasterize_random_field(recipe, config['resolution'])
    else:
        recipe, grid, metadata = sample_and_rasterize(
            family, slot, attempt, config['resolution'], config['master_seed'])
    return recipe, grid, metadata


def solve(grid: np.ndarray, config: dict) -> dict:
    from src.fea.golden_hex8 import homogenize_hex8

    solver = config['solver']
    result = homogenize_hex8(grid, **config['base_material'],
        relative_tolerance=solver['relative_tolerance'], max_iterations=solver['max_iterations'],
        near_tolerance_factor=solver['near_tolerance_factor'])
    payload = asdict(result)
    payload['stiffness'] = None if result.stiffness is None else result.stiffness.tolist()
    return payload


def pack(grid: np.ndarray) -> bytes:
    return np.packbits(grid.ravel(), bitorder='little').tobytes()


def unpack(blob: bytes, resolution: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(blob, dtype=np.uint8), bitorder='little',
                         count=resolution**3).reshape((resolution,) * 3)


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def open_journal(path: Path, identity: str, resume: bool) -> sqlite3.Connection:
    if path.exists() != resume:
        raise ValueError('journal exists: use --resume' if path.exists() else 'journal missing')
    db = sqlite3.connect(path)
    db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (identity TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, payload TEXT NOT NULL, grid BLOB)')
    if resume:
        if db.execute('SELECT identity FROM metadata').fetchone() != (identity,):
            raise ValueError('resume identity mismatch')
    else:
        db.execute('INSERT INTO metadata VALUES (?)', (identity,))
        db.commit()
    return db


class SlotSchedule:
    """Fixed-order attempt cursor with incremental accepted/attempt indices.

    The cursor is reconstructed from the durable prefix on reopen. A peeked
    candidate is retained across a batch boundary and reevaluated after labels
    commit, preserving the order regardless of worker completion order.
    """

    def __init__(self, config: dict, rows: list[dict], desired: dict[str, int], pilot: bool):
        self.desired = desired
        self.counts = Counter(row['family'] for row in rows if row['outcome'] == 'accepted')
        self.attempts = {(row['family'], row['slot'], row['attempt']) for row in rows}
        self.accepted_slots = {(row['family'], row['slot']) for row in rows if row['outcome'] == 'accepted'}
        self.candidates = self._candidates(config, rows, pilot)
        self.pending = None

    def _candidates(self, config, rows, pilot):
        rng = np.random.default_rng(config['master_seed'] + 6)
        if pilot:
            order = rng.permutation(config['families'])
            for slot in range(1000):
                for family in order:
                    yield str(family), slot, 0, 0
            return
        bins = {family: sorted(config['supported_bins'][family]) for family in self.desired}
        first_pass = rows[-1]['pass'] if rows else 0
        for _ in range(first_pass):
            rng.permutation(sorted(self.desired))
        for pass_id in range(first_pass, 100 * config['target_cells']):
            epoch, retry = divmod(pass_id, 10)
            order = rng.permutation(sorted(self.desired))
            for rank in range(max(self.desired.values())):
                for f in order:
                    family = str(f)
                    if rank >= self.desired[family]:
                        continue
                    index = epoch * self.desired[family] + rank
                    cycle, within = divmod(index, len(bins[family]))
                    slot = 10 * cycle + bins[family][within]
                    if slot < 100 * self.desired[family] + 100:
                        yield family, slot, retry, pass_id

    def peek(self):
        if all(self.counts[f] >= n for f, n in self.desired.items()):
            return None
        while True:
            if self.pending is None:
                self.pending = next(self.candidates, None)
            if self.pending is None:
                return None
            family, slot, retry, _ = self.pending
            if ((family, slot, retry) not in self.attempts and (family, slot) not in self.accepted_slots
                    and self.counts[family] < self.desired[family]):
                return self.pending
            self.pending = None

    def consume(self):
        family, slot, retry, _ = self.pending
        self.attempts.add((family, slot, retry))
        self.pending = None

    def commit(self, row):
        if row['outcome'] == 'accepted':
            self.counts[row['family']] += 1
            self.accepted_slots.add((row['family'], row['slot']))


def next_slots(config: dict, rows: list[dict], desired: dict[str, int], pilot: bool):
    """Compatibility helper for retrieving the next scheduled attempt."""
    if pilot:
        rng = np.random.default_rng(config['master_seed'] + 6)
        order = rng.permutation(config['families'])
        schedule = [(str(f), slot, 0, 0) for slot in range(1000) for f in order]
        yield from schedule[len(rows):]
        return
    item = SlotSchedule(config, rows, desired, pilot).peek()
    if item is not None:
        yield item


def run(config: dict, db: sqlite3.Connection, *, pilot: bool, attempt_limit: int | None = None) -> None:
    """Persist decisions in fixed order; independent worker processes solve cells."""
    resolution = config['resolution']
    entries = [(json.loads(row), blob) for row, blob in db.execute('SELECT payload, grid FROM attempts ORDER BY id')]
    rows = [row for row, _ in entries]
    accepted = []
    properties = []
    blockers = []
    current_pass = rows[-1]['pass'] if rows else -1
    for row, blob in entries:
        if blob is None:
            continue
        record = GeometryRecord(row['sample_id'], row['geometry']['canonical_hash'],
                                unpack(blob, resolution), row['rho'])
        if row['outcome'] == 'accepted':
            accepted.append(record)
            properties.append(PropertyRecord(record.sample_id, record.rho, GoldenProperties(**row['properties'])))
            blockers.append(record)
        elif row['pass'] == current_pass and row['geometry']['geometry_pass']:
            blockers.append(record)
    desired = (dict.fromkeys(config['families'], 1000) if pilot else
               quotas(config['target_cells'], config['observed_capacity'] if config.get('pre_release') else config['capacity'],
                      config['master_seed']))
    cap = 1000 * len(desired) if pilot else 10 * config['target_cells']
    if attempt_limit is not None:
        cap = min(cap, attempt_limit)
    threads = str(config['solver']['threads_per_worker'])
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = threads
    schedule = SlotSchedule(config, rows, desired, pilot)
    with ProcessPoolExecutor(max_workers=config['solver']['workers'], mp_context=get_context('spawn')) as pool:
        while len(rows) < cap:
            batch = []
            reserved = Counter()
            totals = schedule.counts
            while len(rows) + len(batch) < cap and len(batch) < 50:
                item = schedule.peek()
                if item is None:
                    break
                family, slot, attempt, pass_id = item
                if batch and (pass_id != current_pass or reserved[family] >= desired[family] - totals[family]):
                    break
                schedule.consume()
                if pass_id != current_pass:
                    blockers = accepted.copy()
                    current_pass = pass_id
                start = time.monotonic()
                recipe, grid, metadata = generate(config, family, slot, attempt)
                record, gates = check_geometry(grid, family, requested_density=recipe.target_density,
                    eps_open=config['eps_open'], tau=config['tau_nd'], blockers=blockers)
                row = {'family': family, 'slot': slot, 'attempt': attempt, 'pass': pass_id,
                       'sample_id': record.sample_id, 'rho': record.rho, 'density_bin': recipe.density_bin,
                       'parameter_json': recipe.canonical_json(), 'rasterization': metadata, 'geometry': gates,
                       'seed': int(hashlib.sha256(f"v1|{family}|{recipe.slot_id}|{attempt}|{config['master_seed']}".encode()).hexdigest()[:16], 16)}
                blob = None
                future = None
                if not gates['geometry_pass']:
                    outcome = 'rejected_duplicate' if not gates['v5'] else 'rejected_geometry'
                    if not gates['v1']:
                        outcome = 'rejected_unreachable'
                elif not gates['separated']:
                    outcome = 'rejected_near_duplicate'
                    blob = pack(grid)
                    blockers.append(record)
                else:
                    blob = pack(grid)
                    future = pool.submit(solve, grid, config)
                    blockers.append(record)
                    reserved[family] += 1
                    outcome = 'rejected_solver'
                row['outcome'] = outcome
                row['geometry_seconds'] = time.monotonic() - start
                batch.append((row, blob, record, future))
                if sum(reserved.values()) >= config['solver']['workers']:
                    break
            if not batch:
                break
            for row, blob, record, future in batch:
                if future is not None:
                    result = future.result()
                    row['solver'] = result
                    if result['stiffness'] is not None:
                        C = np.asarray(result['stiffness'])
                        try:
                            stored = asdict(golden_properties(C)) | {'rho': record.rho}
                        except (ValueError, ZeroDivisionError):
                            stored = {}
                        label = validate_labels(C, record.rho, stored, properties,
                            **config['base_material'], hs_slack=config['hs_slack'], limits=LabelLimits(**config['labels']))
                        row['labels'] = label.checks
                        row['label_diagnostics'] = label.diagnostics
                        row['outcome'] = 'rejected_label'
                        if label.accepted:
                            row['outcome'] = 'accepted'
                            row['properties'] = asdict(label.properties)
                            row['stiffness'] = label.stiffness.tolist()
                            accepted.append(record)
                            properties.append(PropertyRecord(record.sample_id, record.rho, label.properties))
                row['elapsed_seconds'] = row['geometry_seconds'] + (row.get('solver', {}).get('elapsed_seconds', 0))
                with db:
                    db.execute('INSERT INTO attempts VALUES (?, ?, ?)', (len(rows), canonical_json(row), blob))
                rows.append(row)
                schedule.commit(row)
