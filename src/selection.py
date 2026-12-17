"""Difficulty-stratified selection.

The draw uses dataset metadata and a fixed seed. It does not look at model
outputs. Reusing an existing split file freezes that draw.
"""

from __future__ import annotations

import random
from collections import defaultdict


def take_shard(items: list, shard_index: int, num_shards: int) -> list:
    """Keep a stable slice of an ordered list.

    Item i goes to shard i % num_shards. The same frozen order therefore
    assigns every item to exactly one shard.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index {shard_index} is outside 0..{num_shards - 1}")
    if num_shards == 1:
        return list(items)
    return [item for index, item in enumerate(items) if index % num_shards == shard_index]


def spread_keys(keys: list, n: int) -> list:
    """Pick n keys spread across an ordered list, preserving order."""
    if n >= len(keys):
        return list(keys)
    if n <= 0:
        return []
    if n == 1:
        return [keys[len(keys) // 2]]
    chosen = []
    for i in range(n):
        index = round(i * (len(keys) - 1) / (n - 1))
        key = keys[index]
        if key not in chosen:
            chosen.append(key)
    if len(chosen) < n:
        for key in keys:
            if key not in chosen:
                chosen.append(key)
            if len(chosen) == n:
                break
    return chosen


def stratified_select(items: list[dict], n: int, seed: int, group_order: list | None = None) -> list[dict]:
    """Select n items spread across `group` values.

    Each item needs `problem_id` and `group`. Within a group the order is a
    shuffle of the id-sorted list under `seed`.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0 or not items:
        return []
    groups: dict = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    if group_order is None:
        keys = sorted(groups, key=lambda value: (str(type(value).__name__), str(value)))
    else:
        keys = [key for key in group_order if key in groups]
        keys.extend(key for key in sorted(groups, key=str) if key not in keys)
    rng = random.Random(seed)
    for key in keys:
        groups[key].sort(key=lambda row: str(row["problem_id"]))
        rng.shuffle(groups[key])

    chosen_keys = spread_keys(keys, min(n, len(keys)))
    alloc = {key: 0 for key in chosen_keys}
    if n <= len(chosen_keys):
        for key in chosen_keys:
            alloc[key] = 1
    else:
        base, remainder = divmod(n, len(chosen_keys))
        for index, key in enumerate(chosen_keys):
            alloc[key] = base + (1 if index < remainder else 0)

    selected: list[dict] = []
    unused: list[dict] = []
    shortfall = 0
    for key in chosen_keys:
        pool = groups[key]
        want = alloc[key]
        selected.extend(pool[:want])
        unused.extend(pool[want:])
        shortfall += max(0, want - len(pool))
    if shortfall:
        for key in keys:
            if key not in chosen_keys:
                unused.extend(groups[key])
        unused.sort(key=lambda row: str(row["problem_id"]))
        random.Random(seed + 1).shuffle(unused)
        selected.extend(unused[:shortfall])
    if len(selected) < n:
        raise RuntimeError(f"only {len(selected)} items available, needed {n}")
    selected = selected[:n]
    selected.sort(key=lambda row: (str(row.get("difficulty")), str(row["problem_id"])))
    return selected
