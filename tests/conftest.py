import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def dataset():
    import generate_data
    factors = generate_data.generate_factors()
    return generate_data.generate_returns(factors), factors
