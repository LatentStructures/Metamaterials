"""Durable, exact ascending-family sensitivity replay for the capacity report."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import zlib
from collections.abc import Callable
from pathlib import Path


def replay(records: list[dict], resolution: int, master_seed: int, checkpoint: Path,
           identity: str, progress_every: int, checkpoint_every: int, *, generate: Callable | None = None):
    from src.data.probe_golden_capacity import (
        Anchor,
        SeparationIndex,
        sample_and_rasterize,
    )
    from src.geometry.golden_similarity import canonicalize

    # A row per completed decision. Packed grids avoid expensive regeneration
    # of previously processed anchors after interruption. SQLite commits are
    # atomic and the original candidate checkpoint is never modified here.
    db = sqlite3.connect(checkpoint)
    try:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS metadata (identity TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE IF NOT EXISTS decisions (position INTEGER PRIMARY KEY, accepted INTEGER NOT NULL, packed BLOB NOT NULL, seconds REAL NOT NULL)')
        binding = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        identity += '|' + binding
        saved = db.execute('SELECT identity FROM metadata').fetchone()
        if saved is None:
            with db:
                db.execute('INSERT INTO metadata VALUES (?)', (identity,))
        elif saved != (identity,):
            raise ValueError('replay checkpoint does not match the candidate checkpoint or implementation')
        index = SeparationIndex(resolution, 0.02)
        pass_index = SeparationIndex(resolution, 0.02, index.pair_distance_cache,
                                     index.pair_separated_bounds, index.hamming_cache)
        completed, elapsed = db.execute('SELECT count(*), coalesce(sum(seconds), 0) FROM decisions').fetchone()
        if completed > len(records):
            raise ValueError('replay checkpoint is longer than the candidate stream')
        current_pass = None
        if completed:
            last = records[completed - 1]
            current_pass = (int(last['round_index']), int(last['attempt_index']))
            for position, accepted, blob in db.execute('SELECT position, accepted, packed FROM decisions ORDER BY position'):
                record = records[position]
                pass_key = (int(record['round_index']), int(record['attempt_index']))
                if not accepted and pass_key != current_pass:
                    continue
                packed = zlib.decompress(blob)
                expected = hashlib.sha256(f'v1|R={resolution}|'.encode() + packed).hexdigest()
                if expected != record['canonical_hash']:
                    raise ValueError('replay checkpoint grid hash mismatch')
                family = str(record['family'])
                anchor = Anchor(family, int(record['density_bin']), float(record['rho']), expected, packed)
                if accepted:
                    index.add(anchor, family)
                if pass_key == current_pass:
                    pass_index.add(anchor, family)
            print(f'[probe] resuming ascending-order replay at {completed}/{len(records)}', flush=True)
        interval = max(1, checkpoint_every or 100)
        for position in range(completed, len(records)):
            start = time.perf_counter()
            record = records[position]
            index.pair_distance_cache.clear()
            index.pair_separated_bounds.clear()
            index.hamming_cache.clear()
            family = str(record['family'])
            slot = int(record['slot_index'])
            attempt = int(record['attempt_index'])
            pass_key = (int(record['round_index']), attempt)
            if pass_key != current_pass:
                pass_index.by_density_bin.clear()
                current_pass = pass_key
            _, grid, _ = (generate or sample_and_rasterize)(family, slot, attempt, resolution, master_seed)
            canonical, _, canonical_hash = canonicalize(grid)
            if canonical_hash != record['canonical_hash']:
                raise RuntimeError(f'ascending replay regeneration mismatch for {family} slot {slot}')
            prepared = SeparationIndex.prepare(canonical, exact_only=True)
            anchor = Anchor(family, int(record['density_bin']), float(record['rho']), canonical_hash, prepared.packed)
            separated, _ = index.separated(prepared, anchor.density_bin, anchor.rho, canonical_hash)
            # A globally rejected candidate still blocks the current pass.
            # Its own pass comparison cannot change either membership decision.
            if separated:
                separated, _ = pass_index.separated(prepared, anchor.density_bin, anchor.rho, canonical_hash)
            pass_index.add(anchor, family)
            if separated:
                index.add(anchor, family)
            duration = time.perf_counter() - start
            db.execute('INSERT INTO decisions VALUES (?, ?, ?, ?)', (position, int(separated), zlib.compress(prepared.packed, 1), duration))
            elapsed += duration
            if (position + 1) % interval == 0:
                db.commit()
            if progress_every and (position + 1) % progress_every == 0:
                print(f'[probe] ascending-order replay {position + 1}/{len(records)} geometry and V4 passers', flush=True)
        db.commit()
        return index, elapsed
    finally:
        # An incomplete transaction is rolled back by close. The committed
        # prefix is safe even when interruption occurs during a comparison.
        db.close()
