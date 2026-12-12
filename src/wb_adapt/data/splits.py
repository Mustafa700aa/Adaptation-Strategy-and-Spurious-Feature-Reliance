# One-time stratified validation partition (Phase 3 Section 6.1).
# Algorithm (recorded in the manifest): within each of the four groups, sort
# image IDs ascending, then use a fresh NumPy Generator with PCG64 seeded
# 20261211 to permute them. The selection quota is taken first; the
# remainder forms the DFR half. No image may appear in both halves.

from __future__ import annotations

import numpy as np

from ..storage.atomic import atomic_write_json

GROUP_ORDER = ('0,0', '0,1', '1,0', '1,1')


def _permuted(ids, seed):
    arr = np.array(sorted(ids))
    rng = np.random.Generator(np.random.PCG64(seed))
    return [str(x) for x in rng.permutation(arr)]


def create_validation_partition(rows, expected_partition, out_path):
    # Create and persist the fixed 601/598 validation partition.
    seed = int(expected_partition['seed'])
    by_group = {g: [] for g in GROUP_ORDER}
    for row in rows:
        by_group[row['group']].append(str(row['id']))
    selection_ids, dfr_ids = [], []
    counts = {'selection_half': {}, 'dfr_half': {}}
    for group in GROUP_ORDER:
        group_ids = by_group[group]
        if not group_ids:
            raise ValueError(f'no validation images found for group {group}')
        shuffled = _permuted(group_ids, seed)
        quota = int(expected_partition['selection_half'][group])
        if quota >= len(group_ids):
            raise ValueError(f'quota {quota} exceeds group {group} size')
        sel, rest = shuffled[:quota], shuffled[quota:]
        dfr_quota = int(expected_partition['dfr_half'][group])
        if len(rest) != dfr_quota:
            raise ValueError(f'DFR-half size mismatch for {group}')
        selection_ids.extend(sel)
        dfr_ids.extend(rest)
        counts['selection_half'][group] = len(sel)
        counts['dfr_half'][group] = len(rest)
    if set(selection_ids) & set(dfr_ids):
        raise ValueError('validation halves overlap')
    if len(selection_ids) != 601 or len(dfr_ids) != 598:
        raise ValueError('partition totals are not 601/598')
    all_ids = [str(r['id']) for r in rows]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError('duplicate validation image IDs in source data')
    if set(selection_ids) | set(dfr_ids) != set(all_ids):
        raise ValueError('partition does not cover every validation image once')
    manifest = {
        'schema_version': '1.0',
        'kind': 'validation_partition',
        'seed': seed,
        'algorithm': ('per group: ids sorted ascending; fresh numpy '
                      'Generator(PCG64(seed)); rng.permutation; selection '
                      'quota first, remainder to DFR half'),
        'group_order': list(GROUP_ORDER),
        'selection_half_ids': sorted(selection_ids),
        'dfr_half_ids': sorted(dfr_ids),
        'counts': counts,
    }
    atomic_write_json(out_path, manifest)
    return manifest
