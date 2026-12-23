"""G (plan `docs/plans/adaptation_green.md`) : avant apprentissage, G est le dépistage servi."""

import sys

import pytest
import timm
import torch

import scripts.green_adapte as ga
from src.models.classifier_head import MultiLabelHead
from src.models.retfound_green import RETFoundGreenBackbone


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    folder = tmp_path_factory.mktemp("green")
    torch.manual_seed(0)
    net = timm.create_model(RETFoundGreenBackbone.model_name, img_size=(392, 392), num_classes=0)
    torch.save(net.state_dict(), folder / "green.pth")
    head = MultiLabelHead(384, 1)
    torch.save({"state_dict": head.state_dict()}, folder / "head.pt")
    return folder / "green.pth", folder / "head.pt", head


def test_untrained_g_gives_the_served_scores(weights):
    green, head_path, head = weights
    g = ga.GreenAdapted(green, head_path).eval()
    frozen = RETFoundGreenBackbone(green)
    x = torch.rand(2, 3, 392, 392)
    with torch.no_grad():
        served = head(frozen((x - frozen.input_mean) / frozen.input_std))
        assert torch.allclose(g(x), served, atol=1e-5)
    assert all(p.requires_grad for p in g.parameters())


def test_refuses_a_used_output_folder(tmp_path, monkeypatch):
    (tmp_path / "ancien.txt").write_text("x", encoding="utf-8")
    argv = ["green_adapte.py", "--rfmid-root", "r", "--eyepacs-root", "e", "--green", "g", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="pas vide"):
        ga.main()
