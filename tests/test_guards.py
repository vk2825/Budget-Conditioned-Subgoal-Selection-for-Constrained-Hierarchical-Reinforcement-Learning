import numpy as np
import pytest

from chrl.guards import require_finite


def test_finite_values_pass_including_tuples_and_arrays():
    require_finite("Schritt 3", reward=1.0, obs=np.zeros(4), pose=(0.0, 1.0, 2.0))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.array([0.0, np.nan]), (0.0, float("inf"))])
def test_nonfinite_values_raise_with_place_and_name(bad):
    with pytest.raises(FloatingPointError, match="Schritt 3.*cost"):
        require_finite("Schritt 3", cost=bad)
