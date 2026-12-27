import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

from inference import summarize_latency

def test_metrics():
    m = summarize_latency([.01,.02,.03,.04], 40, .2)
    assert m["p50_ms"] == pytest.approx(20)
    assert m["p95_ms"] == pytest.approx(40)
    assert m["tokens_per_second"] == pytest.approx(200)
