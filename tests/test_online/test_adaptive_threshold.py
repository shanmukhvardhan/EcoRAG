
import pytest

from ecorag.online.adaptive_threshold import (
    ThresholdConfig,
    ThresholdPolicy,
    calculate_adaptive_threshold,
    select_candidates,
)


def test_empty_candidates():

    result = select_candidates([])

    assert result.threshold == 0.0
    assert result.selected_indices == ()
    assert result.pruned_indices == ()


def test_single_candidate():

    result = select_candidates([0.5])

    assert result.selected_indices == (0,)


def test_reference_combined_query():

    result = select_candidates([0.8, 0.6, 0.0])

    assert result.selected_indices == (0, 1)
    assert result.pruned_indices == (2,)


def test_reference_focused_query():

    result = select_candidates([1.0, 0.0, 0.0])

    assert result.selected_indices == (0,)
    assert result.pruned_indices == (1, 2)


def test_bounded_maximum():

    config = ThresholdConfig(
        k_max=1,
        policy=ThresholdPolicy.ECORAG_BOUNDED,
    )

    result = select_candidates(
        [0.8, 0.6, 0.0],
        config,
    )

    assert result.selected_indices == (0,)
    assert result.pruned_indices == (1, 2)


def test_reference_preserves_ties():

    config = ThresholdConfig(k_max=1)

    result = select_candidates(
        [0.8, 0.8, 0.8],
        config,
    )

    assert result.selected_indices == (0, 1, 2)


def test_bounded_limits_ties():

    config = ThresholdConfig(
        k_max=1,
        policy=ThresholdPolicy.ECORAG_BOUNDED,
    )

    result = select_candidates(
        [0.8, 0.8, 0.8],
        config,
    )

    assert result.selected_indices == (0,)
    assert result.pruned_indices == (1, 2)


def test_minimum_selection():

    config = ThresholdConfig(
        k_min=2,
        k_max=3,
    )

    result = select_candidates(
        [1.0, 0.1, 0.0],
        config,
    )

    assert len(result.selected_indices) >= 2


def test_bounded_fewer_candidates_than_minimum():

    config = ThresholdConfig(
        k_min=3,
        k_max=5,
        policy=ThresholdPolicy.ECORAG_BOUNDED,
    )

    result = select_candidates(
        [0.8, 0.2],
        config,
    )

    assert result.selected_indices == (0, 1)


def test_zero_mean_scores():

    threshold = calculate_adaptive_threshold(
        [-0.5, 0.5]
    )

    assert isinstance(threshold, float)


def test_bounded_near_zero_mean():

    config = ThresholdConfig(
        policy=ThresholdPolicy.ECORAG_BOUNDED,
    )

    result = select_candidates(
        [-0.5, 0.5000000000001],
        config,
    )

    assert result.selected_indices == (1,)


@pytest.mark.parametrize(
    "scores",
    [
        [1.1],
        [-1.1],
        [float("nan")],
        [float("inf")],
    ],
)
def test_invalid_scores(scores):

    with pytest.raises(ValueError):

        select_candidates(scores)


@pytest.mark.parametrize(
    "parameters",
    [
        {"k_min": 0},
        {"k_min": 4, "k_max": 2},
        {"beta": 2.0},
        {"gamma": -1.0},
        {"epsilon": 0.0},
        {"theta_min": 1.5},
    ],
)
def test_invalid_configuration(parameters):

    with pytest.raises(ValueError):

        ThresholdConfig(**parameters)
