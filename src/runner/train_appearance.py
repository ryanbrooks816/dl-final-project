"""Train NaturalTransRecon scene appearance on the original learning-rate schedule."""

import sys
from pathlib import Path


def train_with_budget(runner, stop_at):
    """Stop training early without changing how the upstream runner computes learning rates."""
    schedule_end = runner.end_iter
    if not 0 < stop_at <= schedule_end:
        raise ValueError("Stop iteration must be positive and within the configured schedule")
    original_update = runner.update_learning_rate

    def scheduled_update():
        # The loop stops early; learning rates match a checkpoint from the longer run.
        runner.end_iter = schedule_end
        try:
            return original_update()
        finally:
            runner.end_iter = stop_at

    runner.end_iter = stop_at
    runner.update_learning_rate = scheduled_update
    runner.train()


if __name__ == "__main__":
    config, case, steps = sys.argv[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reconstruction/NaturalTransRecon"))
    import torch
    from exp_runner import Runner

    torch.set_default_tensor_type("torch.cuda.FloatTensor")
    torch.cuda.set_device(0)
    train_with_budget(Runner(config, case), int(steps))
