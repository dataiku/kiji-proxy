"""num_cycles belongs only to cosine_with_restarts."""

from __future__ import annotations

import pytest
import torch
from torch.optim import SGD
from transformers import get_scheduler

from model.src.trainer import scheduler_specific_kwargs


def _scheduler(name: str, kwargs: dict, num_training_steps: int):
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([parameter], lr=1e-3)
    return get_scheduler(
        name,
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=num_training_steps,
        scheduler_specific_kwargs=kwargs,
    )


def test_num_cycles_only_for_cosine_with_restarts():
    assert scheduler_specific_kwargs("cosine_with_restarts", 3) == {"num_cycles": 3}
    for scheduler_type in ("cosine", "linear", "polynomial"):
        assert scheduler_specific_kwargs(scheduler_type, 3) == {}


@pytest.mark.parametrize("name", ["linear", "polynomial"])
def test_linear_and_polynomial_reject_num_cycles(name):
    with pytest.raises(TypeError):
        _scheduler(name, {"num_cycles": 3}, num_training_steps=4)
    _scheduler(name, scheduler_specific_kwargs(name, 3), num_training_steps=4)


def test_cosine_keeps_transformers_half_wave():
    scheduler = _scheduler(
        "cosine", scheduler_specific_kwargs("cosine", 3), num_training_steps=4
    )
    for _ in range(4):
        scheduler.step()
    assert scheduler.last_epoch == 4
    assert scheduler.get_last_lr()[0] == pytest.approx(0.0)

    three_waves = _scheduler("cosine", {"num_cycles": 3}, num_training_steps=4)
    for _ in range(4):
        three_waves.step()
    assert three_waves.get_last_lr()[0] == pytest.approx(1e-3)


def test_cosine_with_restarts_keeps_three_cycles():
    scheduler = _scheduler(
        "cosine_with_restarts",
        scheduler_specific_kwargs("cosine_with_restarts", 3),
        num_training_steps=3,
    )
    scheduler.step()
    assert scheduler.last_epoch == 1
    assert scheduler.get_last_lr()[0] == pytest.approx(1e-3)

    one_cycle = _scheduler("cosine_with_restarts", {}, num_training_steps=3)
    one_cycle.step()
    assert one_cycle.get_last_lr()[0] == pytest.approx(7.5e-4)
