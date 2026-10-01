"""uv run --with mlx-lm==0.31.3 --with pytest --with pyyaml python -m pytest train/test_grpo_v22.py -q"""
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

from grpo_math import group_advantages  # noqa: E402
from grpo_v22 import load_config, surrogate  # noqa: E402


def test_the_clip_is_asymmetric_and_says_which_tokens_it_bound():
    ratio = mx.array([0.5, 1.0, 1.25, 1.5])
    gain, bound = surrogate(ratio, 1.0, 0.2, 0.28)
    assert [round(x, 3) for x in gain.tolist()] == [0.5, 1.0, 1.25, 1.28]
    assert bound.tolist() == [True, False, False, True]


def test_equal_rewards_carry_no_advantage():
    assert group_advantages([0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0]


def test_the_second_step_on_a_batch_has_a_ratio_away_from_one():
    model = nn.Linear(2, 2)
    optimizer = optim.SGD(learning_rate=0.5)
    x = mx.array([[1.0, 2.0]])
    old = mx.stop_gradient(nn.log_softmax(model(x))[0, 0])

    def loss(m):
        return -mx.exp(nn.log_softmax(m(x))[0, 0] - old)

    _, grads = nn.value_and_grad(model, loss)(model)
    optimizer.update(model, grads)
    ratio = mx.exp(nn.log_softmax(model(x))[0, 0] - old).item()
    assert abs(ratio - 1.0) > 1e-3


def test_a_config_must_name_its_paths(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("n_iters: 10\n")
    try:
        load_config(str(path))
    except KeyError as error:
        assert "model_path" in str(error)
    else:
        raise AssertionError("a config without paths was accepted")
