"""Tests for CosineScheduleWithWarmup in example/bm_generation/trainer.py."""

import importlib.util
from pathlib import Path

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

TRAINER_PATH = (
    Path(__file__).resolve().parent.parent / "example" / "bm_generation" / "trainer.py"
)


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("bm_generation_trainer", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_scheduler(num_warmup_steps, num_training_steps, num_cycles=0.5, lr=0.1):
    trainer = _load_trainer_module()
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=lr)
    scheduler = trainer.CosineScheduleWithWarmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
    )
    return optimizer, scheduler


def test_cosine_schedule_clamps_to_zero_past_training_steps():
    """LR multiplier must stay 0.0 instead of rebounding past num_training_steps."""
    _, scheduler = _make_scheduler(num_warmup_steps=2, num_training_steps=10)

    # Warmup and normal cosine decay remain intact.
    assert scheduler.lr_lambda(0) == pytest.approx(0.0)
    assert scheduler.lr_lambda(1) == pytest.approx(0.5)
    assert scheduler.lr_lambda(2) == pytest.approx(1.0)
    assert scheduler.lr_lambda(6) == pytest.approx(0.5)
    assert scheduler.lr_lambda(10) == pytest.approx(0.0)

    # Steps past num_training_steps must stay clamped at 0.0 (no cosine rebound).
    for extra_step in (11, 14, 18, 25):
        assert scheduler.lr_lambda(extra_step) == 0.0


def test_cosine_schedule_stepping_past_max_steps_keeps_zero_lr():
    """Calling optimizer/scheduler.step() past num_training_steps keeps lr at 0.0."""
    optimizer, scheduler = _make_scheduler(
        num_warmup_steps=2, num_training_steps=6, lr=0.2
    )
    lrs = []
    for _ in range(12):
        optimizer.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])

    # After reaching step 6, all subsequent steps must remain at 0.0.
    assert lrs[5] == pytest.approx(0.0)
    assert all(lr == 0.0 for lr in lrs[5:])


def test_cosine_schedule_warmup_ge_training_steps_terminates_at_zero():
    """When num_warmup_steps >= num_training_steps, step >= num_training_steps is 0.0."""
    _, scheduler_eq = _make_scheduler(num_warmup_steps=5, num_training_steps=5)
    assert scheduler_eq.lr_lambda(0) == pytest.approx(0.0)
    assert scheduler_eq.lr_lambda(4) == pytest.approx(0.8)
    assert scheduler_eq.lr_lambda(5) == 0.0
    assert scheduler_eq.lr_lambda(8) == 0.0

    _, scheduler_gt = _make_scheduler(num_warmup_steps=8, num_training_steps=5)
    assert scheduler_gt.lr_lambda(4) == pytest.approx(0.5)
    assert scheduler_gt.lr_lambda(5) == 0.0
    assert scheduler_gt.lr_lambda(7) == 0.0
