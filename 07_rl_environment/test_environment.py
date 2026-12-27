import pytest

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="Starter TODO: remove this marker after implementation")

from environment import score_episode

def test_rewards_and_costs():
    assert score_episode(["commit:1"], 1) == 1
    assert score_episode(["commit:0"], 1) == -1
    assert score_episode(["ask","commit:1"], 1) == pytest.approx(.95)
    assert score_episode(["ask"], 1) == pytest.approx(-1.05)
    assert score_episode(["ask","invalid"], 1) == pytest.approx(-1.05)
    assert score_episode(["commit:1","ask"], 1) == 1
