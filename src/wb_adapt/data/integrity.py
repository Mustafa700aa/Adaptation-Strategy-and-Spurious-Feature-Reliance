# Dataset integrity verification against the locked expected manifest.
from __future__ import annotations


def group_counts(rows):
    counts = {}
    for row in rows:
        counts[row['group']] = counts.get(row['group'], 0) + 1
    return counts


def verify_split_counts(rows, split, expected):
    # Verify per-group and total counts; raise on any mismatch.
    expected_groups = expected['groups'][split]
    expected_total = expected_groups['total']
    actual = group_counts(rows)
    problems = []
    for group, want in expected_groups.items():
        if group == 'total':
            continue
        got = actual.get(group, 0)
        if got != want:
            problems.append(f'{split} group {group}: {got} != {want}')
    if len(rows) != expected_total:
        problems.append(f'{split} total: {len(rows)} != {expected_total}')
    extra = set(actual) - set(expected_groups) - {'total'}
    if extra:
        problems.append(f'{split}: unexpected groups {sorted(extra)}')
    if problems:
        raise ValueError('dataset integrity failure: ' + '; '.join(problems))
    return actual
