import pytest

from chrl.launch.benchmark import aggregate_throughput


def test_aggregate():
    out = aggregate_throughput([{"steps_per_s": 100}, {"steps_per_s": 90}])
    assert out == {"procs": 2, "per_proc_mean": 95.0, "aggregate": 190.0}


def test_aggregate_empty_raises():
    with pytest.raises(ValueError):
        aggregate_throughput([])
