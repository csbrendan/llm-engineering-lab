import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

from evaluation import evaluate_predictions

def test_accuracy_and_slices():
    r = evaluate_predictions([1,0,1,0], [1,1,1,0], ["a","a","b","b"])
    assert r["accuracy"] == .75
    assert r["slice_accuracy"] == {"a":.5,"b":1.}
    with pytest.raises(ValueError):
        evaluate_predictions([1], [], ["a"])
