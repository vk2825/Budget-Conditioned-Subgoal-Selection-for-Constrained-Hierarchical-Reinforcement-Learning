import sys

import gymnasium
import torch


def test_python_and_pins():
    assert sys.version_info[:2] == (3, 10)
    assert gymnasium.__version__ == "0.28.1"
    assert torch.__version__.split("+")[0].startswith("2.")
    import safety_gymnasium  # noqa: F401
