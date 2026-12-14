import numpy as np
import pytest

from pageturn.comparison import estimate


def test_pairing_is_preserved_and_fastest_reselected():
    fixed, boot = estimate(
        {"bf16-core": [4, 8], "bf16-tc": [2, 4], "pageturn-int8": [1, 2]}, 100, np.random.default_rng(0)
    )
    assert fixed["fastest"] == "bf16-tc"
    assert fixed["ci"] == [0.5, 0.5]
    np.testing.assert_array_equal(boot, 0.5)
    mixed, boot = estimate(
        {"bf16-core": [1, 3], "bf16-tc": [3, 1], "pageturn-int8": [1, 1]}, 100, np.random.default_rng(0)
    )
    assert mixed["ratio"] == 0.5
    assert set(boot) == {0.5, 1.0}


@pytest.mark.parametrize("bad", [[], [0], [float("nan")], [float("inf")]])
def test_invalid_timing_is_rejected(bad):
    with pytest.raises(ValueError):
        estimate({"bf16-core": [1], "pageturn-int8": bad}, 100, np.random.default_rng(0))


def test_additional_control_cannot_improve_candidate_ratio():
    samples = {"bf16-core": [10, 12], "bf16-tc": [9, 9], "pageturn-int8": [8, 7]}
    default, first = estimate(samples, 100, np.random.default_rng(9))
    samples["bf16-tc-16"] = [6, 5]
    extended, second = estimate(samples, 100, np.random.default_rng(9))
    assert default["ratio"] < 1 < extended["ratio"]
    assert extended["fastest"] == "bf16-tc-16"
    assert (first <= second).all()
