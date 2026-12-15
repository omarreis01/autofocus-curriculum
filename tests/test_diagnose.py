import numpy as np
import torch

from src.data import fake_cifar10
from src.degrade import arm_grid
from src.diagnose_rewards import METRICS, diagnose_checkpoint, discover_checkpoints, summarize_realized
from src.schedule import make_schedule
from src.train import load_config, train


def test_diagnose_rewards_evaluates_all_16_arms_and_preserves_weights(tmp_path):
    cfg = load_config(None) | {"epochs": 2, "batch_size": 8, "lr": 0.05, "condition": "teacher", "signal": "pg"}
    data = fake_cifar10(16, 16, torch.device("cpu"))
    arms = arm_grid(cfg["sigmas"], cfg["contrasts"])
    sched = make_schedule(cfg, arms, 4)
    model = train(cfg, data, sched, tmp_path, save_epochs=[0, 1, 2])

    ckpts = discover_checkpoints(tmp_path)
    assert [ep for ep, _ in ckpts] == [0, 1, 2]

    orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    res = diagnose_checkpoint(model, orig, cfg, data, epoch=1, n_batches=2, seed=0)
    assert len(res["arms"]) == 16
    for a in range(16):
        entry = res["arms"][str(a)]
        for m in METRICS:
            mean, std = entry[m]
            assert np.isfinite(mean) and np.isfinite(std)
    for k, v in orig.items():
        torch.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)

    realized = summarize_realized(tmp_path)
    assert realized is not None and len(realized) == 5
