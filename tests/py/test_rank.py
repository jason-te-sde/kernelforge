import pytest

from kernelforge.model.rank import spearman, topk_overlap


def test_spearman_perfect_and_reversed():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_undefined_cases_are_nan():
    assert spearman([1.0], [2.0]) != spearman([1.0], [2.0])
    assert spearman([1, 1, 1], [1, 2, 3]) != spearman([1, 1, 1], [1, 2, 3])


def test_spearman_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="same length"):
        spearman([1, 2], [1, 2, 3])


def test_topk_overlap_counts_shared_fastest():
    pred = [5, 1, 4, 2, 3, 9, 8]
    meas = [5, 2, 4, 1, 3, 7, 6]
    assert topk_overlap(pred, meas, k=3) == 3
    assert topk_overlap([1, 2, 3, 4], [4, 3, 2, 1], k=2) == 0
    assert topk_overlap([1, 2], [2, 1], k=10) == 2
