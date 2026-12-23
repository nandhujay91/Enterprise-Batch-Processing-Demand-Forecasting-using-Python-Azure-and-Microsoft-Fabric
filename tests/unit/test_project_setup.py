import pytest

import enterprise_batch_processing


@pytest.mark.unit
def test_package_is_importable() -> None:
    """Verify that the application package can be imported."""

    assert enterprise_batch_processing is not None
