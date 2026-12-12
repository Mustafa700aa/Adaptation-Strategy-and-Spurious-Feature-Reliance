# Nested minority-group subsets for the five paired replicates (Phase 3).
# The locked rounded quotas are used directly (46/14, 18/6, 9/3) - no new
# rounding convention is introduced. Within each replicate, the two minority
# groups are independently shuffled with the replicate subset seed (fresh
# PCG64 generator per group); nested subsets are prefixes. Majority-group IDs
# are stored once in a shared manifest and are identical at every level and
# for every adaptation arm.

from __future__ import annotations

import numpy as np

from ..storage.atomic import atomic_write_json

MINORITY_GROUPS = ('0,1', '1,0')
MAJORITY_GROUPS = ('0,0', '1,1')
LEVELS = (100, 25, 10, 5)


def _permuted(ids, seed):
    arr = np.array(sorted(ids))
    rng = np.random.Generator(np.random.PCG64(seed))
    return [str(x) for x in rng.permutation(arr)]


def create_majority_manifest(train_rows, out_path):
    # Persist the shared, fixed majority-group training IDs.
    ids = {}
    for g in MAJORITY_GROUPS:
        ids[g] = sorted(str(r['id']) for r in train_rows if r['group'] == g)
    if len(ids['0,0']) != 3498 or len(ids['1,1']) != 1057:
        raise ValueError('majority group sizes do not match locked counts')
    manifest = {'schema_version': '1.0', 'kind': 'majority_train_ids',
                'majority_group_ids': ids}
    atomic_write_json(out_path, manifest)
    return manifest


def create_replicate_subsets(train_rows, replicate, subset_seed,
                             training_seed, levels_quota, out_path):
    # Create one replicate nested-subset manifest (locked quotas).
    minority = {}
    for g in MINORITY_GROUPS:
        minority[g] = [str(r['id']) for r in train_rows if r['group'] == g]
    shuffled = {}
    for g in MINORITY_GROUPS:
        shuffled[g] = _permuted(minority[g], subset_seed)
    levels = {}
    for level in LEVELS:
        quota = levels_quota[level]
        levels[str(level)] = {}
        for g in MINORITY_GROUPS:
            levels[str(level)][g] = shuffled[g][: int(quota[g])]
    for g in MINORITY_GROUPS:
        full = shuffled[g]
        if len(full) != int(levels_quota[100][g]):
            raise ValueError(f'minority group {g} size mismatch')
        for small, big in ((5, 10), (10, 25), (25, 100)):
            if not set(levels[str(small)][g]).issubset(levels[str(big)][g]):
                raise ValueError('nested containment violated')
        if levels['100'][g] != full:
            raise ValueError('100% level must contain all minority IDs')
    manifest = {
        'schema_version': '1.0',
        'kind': 'nested_minority_subsets',
        'replicate': int(replicate),
        'subset_seed': int(subset_seed),
        'training_seed': int(training_seed),
        'algorithm': ('per minority group: ids sorted ascending; fresh '
                      'numpy Generator(PCG64(subset_seed)); rng.permutation; '
                      'nested prefixes'),
        'minority_shuffled_ids': shuffled,
        'levels': levels,
        'majority_manifest': 'majority_train_ids.json',
        'notes': ('Training subset = shared majority IDs + level minority '
                  'IDs; identical for every adaptation arm.'),
    }
    atomic_write_json(out_path, manifest)
    return manifest


def subset_total_count(manifest, level, majority_counts=(3498, 1057)):
    ids = manifest['levels'][str(level)]
    return sum(majority_counts) + sum(len(v) for v in ids.values())
