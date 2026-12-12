# Tests for classification metrics (Phase 3 Section 7).

import pytest

from wb_adapt.metrics.classification import (accuracy_gap,
                                   classification_report, group_label,
                                   per_group_accuracy, pooled_accuracy,
                                   tdwa, worst_group_accuracy)


def test_group_label():
    assert group_label(0, 1) == '0,1'
    assert group_label(1, 0) == '1,0'


def test_per_group_accuracy_known_case():
    y = [0, 0, 0, 1, 1, 1]
    p = [0, 0, 1, 1, 1, 0]
    g = ['0,0', '0,0', '0,1', '1,0', '1,1', '1,1']
    acc = per_group_accuracy(y, p, g)
    assert acc == {'0,0': 1.0, '0,1': 0.0, '1,0': 1.0, '1,1': 0.5}


def test_worst_group_and_gap():
    y = [0, 0, 0, 1, 1, 1]
    p = [0, 0, 1, 1, 1, 0]
    g = ['0,0', '0,0', '0,1', '1,0', '1,1', '1,1']
    assert worst_group_accuracy(y, p, g) == 0.0
    assert accuracy_gap(y, p, g) == pytest.approx(1.0)


def test_tdwa_uses_locked_weights():
    y = [0, 0, 0, 1, 1, 1]
    p = [0, 0, 1, 1, 1, 0]
    g = ['0,0', '0,0', '0,1', '1,0', '1,1', '1,1']
    # 1.0*0.72950991 + 0.0*0.03837331 + 1.0*0.01167883 + 0.5*0.22043796
    assert tdwa(y, p, g) == pytest.approx(0.85140772)


def test_pooled_accuracy():
    assert pooled_accuracy([0, 1, 1, 0], [0, 1, 1, 1]) == 0.75


def test_classification_report_shape():
    y = [0, 1]
    p = [0, 1]
    g = ['0,0', '1,1']
    rep = classification_report(y, p, g)
    assert set(rep) == {'per_group', 'wga', 'tdwa', 'pooled', 'gap'}


def test_missing_group_is_none_not_counted():
    y = [1, 1]
    p = [1, 0]
    g = ['1,1', '1,1']
    acc = per_group_accuracy(y, p, g)
    assert acc['0,0'] is None
    assert worst_group_accuracy(y, p, g) == 0.5
