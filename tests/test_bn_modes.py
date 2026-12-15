import torch
import torch.nn as nn

from src.bn_contrast import bn_contrast
from src.data import fake_cifar10
from src.eval import adapt_bn, evaluate, recalibrate_bn
from src.smoke import write_fake_cifar10c
from src.train import build_model, prepare


def test_test_mode_bn_stats_are_the_stats_of_the_evaluated_set():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4))
    x = torch.randint(0, 256, (40, 3, 32, 32), dtype=torch.uint8)
    adapt_bn(model, x, batch=10)
    h = model[0](prepare(x, 0.0, 1.0))
    torch.testing.assert_close(model[1].running_mean, h.mean(dim=(0, 2, 3)), rtol=1e-4, atol=1e-5)


def test_every_bn_mode_evaluates_on_fake_data(tmp_path):
    data = fake_cifar10(64, 32, torch.device("cpu"))
    write_fake_cifar10c(tmp_path / "c", 4)
    model = build_model(torch.device("cpu"))
    for mode in ("clean", "none", "test"):
        res = evaluate(model, data, tmp_path / "c", limit=4, batch=32, bn_mode=mode)
        assert res["bn_mode"] == mode and 0 <= res["unseen_mean"] <= 1


def test_batch_statistics_divide_out_a_batch_wide_contrast_change():
    data = fake_cifar10(64, 64, torch.device("cpu"))
    model = build_model(torch.device("cpu"))
    recalibrate_bn(model, data, n_batches=2, batch=32)
    res = bn_contrast(model, data["x_test"])
    assert res["train"]["c0.35"]["rel_l2"] < 0.1 and abs(res["train"]["c0.35"]["norm_ratio"] - 1) < 0.1
    assert res["eval"]["c0.35"]["norm_ratio"] < 0.8
