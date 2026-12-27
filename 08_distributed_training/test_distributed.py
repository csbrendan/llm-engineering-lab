import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

from distributed import global_mean

def test_local_fallback():
    assert global_mean(15., 5) == 3.
    with pytest.raises(ValueError):
        global_mean(0., 0)
