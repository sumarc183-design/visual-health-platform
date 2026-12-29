"""Vérifie la prédiction sur image nouvelle (src/pipeline/inference.py, predict.py)
avec un checkpoint RETFound à poids aléatoires."""

import gc
import json
import sys

import numpy as np
import pytest
import timm
import torch
from PIL import Image

from run_baseline import build_random_checkpoint, collect_embeddings
from src.data.fundus_preprocess import PREPROCESS_VERSION, load_fundus_image
from src.models.classifier_head import MultiLabelHead, head_contract, head_probe, head_sha256, probes_match
from src.models.embedding_cache import file_fingerprint
from src.models.retfound_green import GREEN_EMBEDDING_DIM, RETFoundGreenBackbone
from src.pipeline.inference import Predictor, load_thresholds

CLASSES = ["DR", "MYA", "RARE"]
GREEN_SIZE = 98

# Bout en bout avec un ViT-L (~1,2 Go) : étape « lente » de la CI, dans un
# processus séparé de la suite rapide.
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("inference")
    checkpoint = root / "random.pth"
    build_random_checkpoint(checkpoint)

    torch.manual_seed(0)
    head = MultiLabelHead(1024, len(CLASSES))
    head_path = root / "head.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "class_names": CLASSES,
            "dataset": "rfmid",
            "image_size": 224,
            "preprocess": "crop-mask",
            "preprocess_version": PREPROCESS_VERSION,
            "checkpoint_sha256": file_fingerprint(checkpoint),
        },
        head_path,
    )

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:600, :600]
    disc = (yy - 300) ** 2 + (xx - 300) ** 2 <= 270**2
    image = np.zeros((600, 600, 3), np.uint8)
    image[disc] = rng.integers(40, 240, (disc.sum(), 3))
    image_path = root / "fundus.png"
    Image.fromarray(image).save(image_path)
    small_path = root / "small.png"
    Image.fromarray(image[::4, ::4]).save(small_path)

    thresholds_path = root / "decision.json"
    thresholds_path.write_text(
        json.dumps(
            {
                "head_probe": head_probe(head.state_dict()),
                "head_sha256": head_sha256(head.state_dict()),
                "head_contract": head_contract(torch.load(head_path, weights_only=True)),
                "classes": {
                    "DR": {"insufficient_evidence": False, "threshold_f1": {"threshold": 0.0}},
                    "MYA": {"insufficient_evidence": False, "threshold_f1": {"threshold": 1.0}},
                    "RARE": {"insufficient_evidence": True, "threshold_f1": {"threshold": 0.5}},
                },
            }
        ),
        encoding="utf-8",
    )
    predictor = Predictor(head_path, checkpoint, thresholds_path, policy="f1")
    yield dict(
        root=root,
        checkpoint=checkpoint,
        head=head,
        head_path=head_path,
        image=image_path,
        small=small_path,
        thresholds=thresholds_path,
        predictor=predictor,
    )
    del predictor  # libère le ViT-L avant les modules suivants
    gc.collect()


def test_prediction_matches_the_training_pipeline(setup):
    """Mêmes probabilités que la chaîne de run_baseline.py (collect_embeddings
    puis tête) : l'inférence ne réimplémente rien de différent."""

    class OneImage(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return load_fundus_image(setup["image"], 224, "crop-mask"), torch.zeros(len(CLASSES))

    # Même backbone (un seul ViT-L en mémoire : le runner de CI a ~7 Go), mais
    # chemin d'entraînement : collect_embeddings normalise et extrait comme run_baseline.py.
    X, _ = collect_embeddings(setup["predictor"].backbone, OneImage())
    with torch.no_grad():
        expected = torch.sigmoid(setup["head"](torch.from_numpy(X)))[0]
    assert torch.allclose(setup["predictor"].probabilities(setup["image"]), expected, atol=1e-5)


def test_decisions_follow_thresholds_and_rare_classes_get_none(setup):
    prediction = setup["predictor"].predict(setup["image"]).to_dict()
    findings = prediction["findings"]
    assert findings["DR"]["decision"] == "positif"  # seuil 0 : toujours positif
    assert findings["MYA"]["decision"] == "négatif"  # seuil 1 : toujours négatif
    assert findings["RARE"]["decision"] is None and findings["RARE"]["threshold"] is None
    assert prediction["quality"]["usable"] and "diagnostic" in prediction["disclaimer"]


def test_inconsistent_artifacts_are_refused(setup, tmp_path):
    head_ckpt = torch.load(setup["head_path"], weights_only=True)
    for change, message in (
        ({"checkpoint_sha256": "0" * 16}, "checkpoint"),
        ({"preprocess_version": PREPROCESS_VERSION + 1}, "prétraitement"),
    ):
        bad = tmp_path / "bad.pt"
        torch.save({**head_ckpt, **change}, bad)
        with pytest.raises(ValueError, match=message):
            Predictor(bad, setup["checkpoint"])
    with pytest.raises(ValueError, match="mêmes classes"):
        load_thresholds(setup["thresholds"], ["autre", "MYA", "RARE"], "f1")


def test_thresholds_are_bound_to_the_exact_head(setup, tmp_path):
    """Seuils d'une autre tête de mêmes classes, seuil hors [0, 1], fichier
    historique sans identité : refusés (sauf accord explicite pour le dernier)."""
    report = json.loads(setup["thresholds"].read_text(encoding="utf-8"))
    head = torch.load(setup["head_path"], weights_only=True)
    assert load_thresholds(setup["thresholds"], CLASSES, "f1", head)[1] is True

    other = {**head, "state_dict": {k: v + 1.0 for k, v in head["state_dict"].items()}}
    with pytest.raises(ValueError, match="autre tête"):
        load_thresholds(setup["thresholds"], CLASSES, "f1", other)

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                **report,
                "classes": {
                    **report["classes"],
                    "DR": {"insufficient_evidence": False, "threshold_f1": {"threshold": 1.5}},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalide"):
        load_thresholds(bad, CLASSES, "f1", head)

    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"classes": report["classes"], "head_probe": report["head_probe"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="head_sha256"):
        load_thresholds(legacy, CLASSES, "f1", head)
    assert load_thresholds(legacy, CLASSES, "f1", head, allow_unverified=True)[1] is False


def test_head_with_the_same_probe_but_other_weights_is_refused(setup):
    """Modification orthogonale au vecteur de référence : même sonde, autre tête."""
    head = torch.load(setup["head_path"], weights_only=True)
    weight = head["state_dict"]["fc.weight"].clone()
    reference = torch.from_numpy(np.random.default_rng(0).standard_normal(weight.shape[1])).float()
    change = torch.randn(weight.shape[1])
    change -= (change @ reference) / (reference @ reference) * reference
    other = {**head, "state_dict": {**head["state_dict"], "fc.weight": weight + change}}
    assert probes_match(head_probe(head["state_dict"]), head_probe(other["state_dict"]))
    with pytest.raises(ValueError, match="autre tête"):
        load_thresholds(setup["thresholds"], CLASSES, "f1", other)


def test_thresholds_of_another_preprocessing_are_refused(setup):
    head = torch.load(setup["head_path"], weights_only=True)
    with pytest.raises(ValueError, match="autre chaîne"):
        load_thresholds(setup["thresholds"], CLASSES, "f1", {**head, "preprocess": "none"})


def test_rejected_images_never_reach_the_model(setup, monkeypatch):
    predictor = setup["predictor"]

    def forbidden(*args, **kwargs):
        raise AssertionError("une image refusée ne doit pas passer dans le modèle")

    monkeypatch.setattr(predictor, "probabilities", forbidden)
    prediction = predictor.predict(setup["small"], reject_unusable=True)
    assert prediction.rejected and prediction.findings == {}


def test_cli_rejects_unusable_images_on_request(setup, monkeypatch, capsys):
    import predict

    # Le prédicteur déjà chargé : la CLI n'en recharge pas un second (mémoire de la CI).
    monkeypatch.setattr(predict, "Predictor", lambda *args, **kwargs: setup["predictor"])
    out = setup["root"] / "predictions.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            str(setup["image"]),
            str(setup["small"]),
            "--head",
            str(setup["head_path"]),
            "--checkpoint",
            str(setup["checkpoint"]),
            "--thresholds",
            str(setup["thresholds"]),
            "--reject-unusable",
            "--no-modality-check",
            "--device",
            "cpu",
            "--out",
            str(out),
        ],
    )
    predict.main()
    export = json.loads(out.read_text(encoding="utf-8"))
    results = export["predictions"]
    assert "findings" in results[0] and results[1]["rejected"]
    assert "résolution" in " ".join(results[1]["quality"]["reasons"])
    # Constat N3 (audit du 23 nov.) : l'export seul identifie la chaîne et le contenu des images.
    from src.models.embedding_cache import file_fingerprint

    assert export["schema"] == predict.OUTPUT_SCHEMA
    prov = export["provenance"]
    assert prov["head_file_sha256"] == file_fingerprint(setup["head_path"])
    state = torch.load(setup["head_path"], map_location="cpu", weights_only=True)["state_dict"]
    assert prov["head_sha256"] == head_sha256(state)  # même empreinte que celle des seuils
    assert prov["checkpoint_sha256"] == file_fingerprint(setup["checkpoint"])
    assert prov["thresholds_sha256"] == file_fingerprint(setup["thresholds"]) and prov["policy"] == "f1"
    assert prov["reject_unusable"] and "git_commit" in prov["run"]
    assert prov["router_checkpoint_check"] == "non demandé" and prov["router_checkpoint_sha256"] is None
    assert results[0]["image_sha256"] == file_fingerprint(setup["image"])
    assert results[0]["image_sha256"] != results[1]["image_sha256"]


@pytest.fixture
def green_head(tmp_path):
    """Tête RETFound-Green, sur un checkpoint aléatoire et une petite taille d'image (multiple de 14)."""
    torch.manual_seed(0)
    model = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(GREEN_SIZE, GREEN_SIZE), num_classes=0)
    checkpoint = tmp_path / "green.pth"
    torch.save(model.state_dict(), checkpoint)
    head = MultiLabelHead(GREEN_EMBEDDING_DIM, len(CLASSES))
    path = tmp_path / "green_head.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "class_names": CLASSES,
            "backbone": "green",
            "dataset": "rfmid",
            "image_size": GREEN_SIZE,
            "preprocess": "crop-mask",
            "preprocess_version": PREPROCESS_VERSION,
            "checkpoint_sha256": file_fingerprint(checkpoint),
        },
        path,
    )
    return path, checkpoint, head


def test_green_head_selects_its_model_and_matches_the_training_pipeline(setup, green_head):
    path, checkpoint, head = green_head
    predictor = Predictor(path, checkpoint)
    assert predictor.backbone_name == "green" and isinstance(predictor.backbone, RETFoundGreenBackbone)

    class OneImage(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            return load_fundus_image(setup["image"], GREEN_SIZE, "crop-mask"), torch.zeros(len(CLASSES))

    X, _ = collect_embeddings(predictor.backbone, OneImage())
    with torch.no_grad():
        expected = torch.sigmoid(head(torch.from_numpy(X)))[0]
    assert torch.allclose(predictor.probabilities(setup["image"]), expected, atol=1e-5)


def test_head_of_one_model_refuses_the_checkpoint_of_another(setup, green_head):
    path, _, _ = green_head
    with pytest.raises(ValueError, match="checkpoint"):
        Predictor(path, setup["checkpoint"])


def test_explain_maps_the_served_model_and_starts_from_its_score(setup, green_head):
    """Carte d'occlusion sur le modèle servi : même logit que la prédiction, carte finie
    de la taille de l'image, carré de 1/7 et pas de 1/14 (méthode IDRiD)."""
    path, checkpoint, _ = green_head
    predictor = Predictor(path, checkpoint)
    result = predictor.explain(setup["image"], "DR")
    assert result["heat"].shape == (GREEN_SIZE, GREEN_SIZE) and np.isfinite(result["heat"]).all()
    assert (result["patch"], result["stride"]) == (GREEN_SIZE // 7, GREEN_SIZE // 14)
    probability = predictor.probabilities(setup["image"])[CLASSES.index("DR")]
    assert abs(torch.sigmoid(torch.tensor(result["logit"])) - probability) < 1e-5
    assert result["outside_retina_share"] is None or 0.0 <= result["outside_retina_share"] <= 1.0
    with pytest.raises(ValueError, match="absente"):
        predictor.explain(setup["image"], "AUTRE")


def test_cli_explain_writes_one_map_per_positive_finding(setup, green_head, monkeypatch, tmp_path):
    import predict

    path, checkpoint, _ = green_head
    predictor = Predictor(path, checkpoint)
    predictor.thresholds = {"DR": 0.0, "MYA": 0.0, "RARE": None}  # DR et MYA positifs
    monkeypatch.setattr(predict, "Predictor", lambda *args, **kwargs: predictor)
    out, maps = tmp_path / "predictions.json", tmp_path / "cartes"
    argv = ["predict.py", str(setup["image"]), "--head", str(path), "--checkpoint", str(checkpoint)]
    argv += ["--no-modality-check", "--device", "cpu", "--out", str(out), "--explain", str(maps), "--explain-max", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    explanations = json.loads(out.read_text(encoding="utf-8"))["predictions"][0]["explanations"]
    assert len(explanations) == 1 and explanations[0]["why"] == "positif"
    image = Image.open(explanations[0]["file"])
    assert image.size == (2 * GREEN_SIZE + 4, GREEN_SIZE)  # image | zones fortes


def _lesion_model(path, checkpoint, rng):
    """Seconde planche pour le modèle de test : grille et dimension de ses tokens."""
    from types import SimpleNamespace

    from src.explainability.lesion_cells import save_lesion_model

    grid = GREEN_SIZE // 14
    scaler = SimpleNamespace(mean_=rng.normal(size=GREEN_EMBEDDING_DIM), scale_=np.ones(GREEN_EMBEDDING_DIM))
    clf = SimpleNamespace(coef_=rng.normal(size=(1, GREEN_EMBEDDING_DIM)), intercept_=np.array([0.1]))
    save_lesion_model(path, scaler, clf, grid, GREEN_SIZE, {"checkpoint_sha256": file_fingerprint(checkpoint)})


def test_cli_explain_adds_the_lesion_panel_for_its_own_model_only(setup, green_head, monkeypatch, tmp_path):
    import predict

    path, checkpoint, _ = green_head
    model = tmp_path / "lesions.pt"
    _lesion_model(model, checkpoint, np.random.default_rng(0))
    monkeypatch.setattr(predict, "LESION_MODEL", model)

    # Ce test porte sur la planche des lésions : l'occlusion réelle (169 passages du modèle, plus de
    # 1 000 s avec un seul fil) est couverte par les deux tests précédents (audit du 24 déc., P2-5).
    def quick_occlusion(self, image_path, class_name, batch_size=16):
        image = self.image_tensor(image_path)
        size = image.shape[-1]
        heat = np.zeros(image.shape[-2:], np.float32)
        return {"heat": heat, "image": image, "logit": 0.0, "patch": size // 7, "stride": size // 14}

    monkeypatch.setattr(Predictor, "explain", quick_occlusion)
    out, maps = tmp_path / "predictions.json", tmp_path / "cartes"
    argv = ["predict.py", str(setup["image"]), "--head", str(path), "--checkpoint", str(checkpoint)]
    argv += ["--no-modality-check", "--device", "cpu", "--out", str(out), "--explain", str(maps), "--explain-max", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    panels = [e for e in saved["predictions"][0]["explanations"] if e["kind"] == "segmentation"]
    assert len(panels) == 1 and 0.0 <= panels[0]["max_probability"] <= 1.0
    assert Image.open(panels[0]["file"]).size == (2 * GREEN_SIZE + 4, GREEN_SIZE)
    assert saved["provenance"]["lesion_model_sha256"] == file_fingerprint(model)

    # Une autre tête (RETFound) : pas de seconde planche.
    argv = [
        "predict.py",
        str(setup["image"]),
        "--head",
        str(setup["head_path"]),
        "--checkpoint",
        str(setup["checkpoint"]),
    ]
    argv += ["--no-modality-check", "--device", "cpu", "--out", str(out), "--explain", str(maps), "--explain-max", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert all(e["kind"] == "occlusion" for e in saved["predictions"][0]["explanations"])
    assert saved["provenance"]["lesion_model"] is None


def test_lesion_cells_refuse_other_models_and_wrong_tokens(green_head, tmp_path):
    from src.explainability.lesion_cells import LesionCells

    _, checkpoint, _ = green_head
    model = tmp_path / "lesions.pt"
    _lesion_model(model, checkpoint, np.random.default_rng(1))
    cells = LesionCells(model)
    ok = {
        "backbone": "green",
        "modality": "fundus",
        "image_size": GREEN_SIZE,
        "checkpoint_sha256": file_fingerprint(checkpoint),
    }
    assert cells.incompatibility(ok) is None
    assert "RETFound-Green" in cells.incompatibility({**ok, "backbone": "retfound"})
    assert "checkpoint" in cells.incompatibility({**ok, "checkpoint_sha256": "autre"})
    probs = cells.probabilities(np.zeros(((GREEN_SIZE // 14) ** 2, GREEN_EMBEDDING_DIM), np.float32))
    assert probs.shape == (GREEN_SIZE // 14,) * 2 and ((probs > 0) & (probs < 1)).all()
    with pytest.raises(ValueError, match="tokens"):
        cells.probabilities(np.zeros((3, GREEN_EMBEDDING_DIM), np.float32))


def test_lesion_overlay_with_floor_colours_only_retina_cells_above_it_when_shown():
    import torch

    from src.explainability.lesion_cells import coloured_cells, lesion_overlay

    image = torch.zeros(3, 8, 8)
    image[:, :, :4] = 0.5  # rétine à gauche seulement
    probs = np.array([[0.9, 0.1], [0.5, 0.9]])
    cells = coloured_cells(image, probs, 0.5, show=True)
    assert cells.tolist() == [[True, False], [True, False]]  # (1, 1) hors rétine
    assert not coloured_cells(image, probs, 0.5, show=False).any()
    board = lesion_overlay(image, probs, floor=0.5, show=True)
    right = board[:, 12:]
    assert right[0, 0, 1] > right[0, 0, 0] and (right[:4, 4:] == 0).all()
    assert (lesion_overlay(image, probs, floor=0.5, show=False)[:, 12:, 1] < 50).all()


def test_cli_quality_warning_only_warns(setup, monkeypatch):
    """--quality-warning ajoute un avertissement et le score, sans bloquer ni changer les résultats."""
    import predict
    import src.pipeline.quality_warning as qw

    class Flagging:
        provenance = {"detector_sha256": "test"}

        def __init__(self, checkpoint, backbone=None):
            pass

        def __call__(self, image):
            return qw.QualityOpinion(0.999, True)

    monkeypatch.setattr(qw, "QualityWarning", Flagging)
    monkeypatch.setattr(predict, "Predictor", lambda *args, **kwargs: setup["predictor"])
    out = setup["root"] / "predictions_quality.json"
    argv = ["predict.py", str(setup["image"]), "--head", str(setup["head_path"]), "--checkpoint"]
    argv += [str(setup["checkpoint"]), "--thresholds", str(setup["thresholds"]), "--no-modality-check"]
    argv += ["--device", "cpu", "--quality-warning", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    predict.main()
    export = json.loads(out.read_text(encoding="utf-8"))
    result = export["predictions"][0]
    assert not result["rejected"] and result["findings"]
    assert result["quality"]["learned_warning"]["flagged"]
    assert predict.QUALITY_MESSAGE in result["warnings"]
    assert export["provenance"]["quality_warning"] == {"detector_sha256": "test"}


def test_cli_site_calibration_changes_the_probability_not_the_decision(setup, monkeypatch, tmp_path):
    import predict
    from src.pipeline.site_calibration import SCHEMA

    monkeypatch.setattr(predict, "Predictor", lambda *args, **kwargs: setup["predictor"])
    state = torch.load(setup["head_path"], map_location="cpu", weights_only=True)["state_dict"]
    calibration = {"schema": SCHEMA, "finding": "DR", "head_sha256": head_sha256(state), "a": 1.0, "b": -2.0}
    site = tmp_path / "recalage.json"
    site.write_text(json.dumps({**calibration, "patients": 120, "site": "Site test"}), encoding="utf-8")
    out = tmp_path / "pred.json"
    base = [
        "predict.py",
        str(setup["image"]),
        "--head",
        str(setup["head_path"]),
        "--checkpoint",
        str(setup["checkpoint"]),
    ]
    base += ["--thresholds", str(setup["thresholds"]), "--no-modality-check", "--device", "cpu", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*base, "--site-calibration", str(site)])
    predict.main()
    export = json.loads(out.read_text(encoding="utf-8"))
    dr = export["predictions"][0]["findings"]["DR"]
    expected = 1 / (1 + np.exp(-(np.log(dr["probability"] / (1 - dr["probability"])) - 2.0)))
    assert dr["site_probability"] == pytest.approx(expected)
    assert export["provenance"]["site"] == "Site test" and export["provenance"]["site_calibration_sha256"]
    monkeypatch.setattr(sys, "argv", base)
    predict.main()
    plain = json.loads(out.read_text(encoding="utf-8"))["predictions"][0]["findings"]["DR"]
    assert plain["decision"] == dr["decision"] and "site_probability" not in plain
    site.write_text(json.dumps({**calibration, "head_sha256": "0" * 64, "patients": 120}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*base, "--site-calibration", str(site)])
    with pytest.raises(SystemExit):
        predict.main()


def test_cli_site_threshold_changes_the_decision(setup, monkeypatch, tmp_path, capsys):
    import predict
    from src.pipeline.site_calibration import SCHEMA

    monkeypatch.setattr(predict, "Predictor", lambda *args, **kwargs: setup["predictor"])
    state = torch.load(setup["head_path"], map_location="cpu", weights_only=True)["state_dict"]
    out = tmp_path / "pred.json"
    base = ["predict.py", str(setup["image"]), "--head", str(setup["head_path"]), "--checkpoint"]
    base += [str(setup["checkpoint"]), "--thresholds", str(setup["thresholds"]), "--no-modality-check"]
    base += ["--device", "cpu", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", base)
    predict.main()
    plain = json.loads(out.read_text(encoding="utf-8"))["predictions"][0]["findings"]["DR"]
    flipped = 1.0 if plain["decision"] == "positif" else 0.0  # seuil du site qui renverse la décision servie
    site = tmp_path / "recalage.json"
    calibration = {"schema": SCHEMA, "finding": "DR", "head_sha256": head_sha256(state), "a": 1.0, "b": 0.0}
    from tests.test_site_calibration import verified

    site.write_text(
        json.dumps(verified({**calibration, "patients": 120, "site": "S", "threshold": flipped})), encoding="utf-8"
    )
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [*base, "--site-calibration", str(site)])
    predict.main()
    export = json.loads(out.read_text(encoding="utf-8"))
    dr = export["predictions"][0]["findings"]["DR"]
    assert dr["decision"] != plain["decision"] and dr["threshold"] == flipped and dr["threshold_source"] == "site"
    assert dr["served_threshold"] == plain["threshold"] and export["provenance"]["site_threshold"] == flipped
    assert "décision au seuil du site" in capsys.readouterr().out


def test_cli_gives_no_recaled_probability_when_the_router_disagrees(setup, monkeypatch, tmp_path, capsys):
    # audit du 24 déc. (soir) : image signalée par le routeur, exclue de l'apprentissage du recalage
    from types import SimpleNamespace

    import predict
    from src.pipeline.inference import STATUSES
    from src.pipeline.site_calibration import SCHEMA

    monkeypatch.setattr(predict, "Predictor", lambda *args, **kwargs: setup["predictor"])
    opinion = SimpleNamespace(to_dict=lambda: {"agrees": False}, warning="Type d'image à vérifier")
    monkeypatch.setattr(predict, "modality_router", lambda *args: lambda image, declared: opinion)
    state = torch.load(setup["head_path"], map_location="cpu", weights_only=True)["state_dict"]
    site = tmp_path / "recalage.json"
    calibration = {"schema": SCHEMA, "finding": "DR", "head_sha256": head_sha256(state), "a": 1.0, "b": -2.0}
    site.write_text(json.dumps({**calibration, "patients": 120, "site": "Site test"}), encoding="utf-8")
    out = tmp_path / "pred.json"
    argv = ["predict.py", str(setup["image"]), "--head", str(setup["head_path"]), "--checkpoint"]
    argv += [str(setup["checkpoint"]), "--thresholds", str(setup["thresholds"]), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), "--site-calibration", str(site)])
    predict.main()
    result = json.loads(out.read_text(encoding="utf-8"))["predictions"][0]
    assert result["status"] == STATUSES["modality"]
    assert "site_probability" not in result["findings"]["DR"]
    assert "non donnée : type d'image à vérifier" in capsys.readouterr().out


@pytest.mark.parametrize("threshold", [True, "0.1", None, float("nan")], ids=["booléen", "texte", "absent-null", "nan"])
def test_thresholds_of_wrong_type_are_refused(setup, tmp_path, threshold):
    """Un seuil booléen (True vaudrait 1), textuel ou non fini est refusé avec un message clair
    (liste J90, point 28)."""
    report = json.loads(setup["thresholds"].read_text(encoding="utf-8"))
    head = torch.load(setup["head_path"], weights_only=True)
    entry = {"insufficient_evidence": False, "threshold_f1": {"threshold": threshold}}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**report, "classes": {**report["classes"], "DR": entry}}), encoding="utf-8")
    if threshold is None:
        assert load_thresholds(bad, CLASSES, "f1", head)[0]["DR"] is None
        return
    with pytest.raises(ValueError, match="invalide"):
        load_thresholds(bad, CLASSES, "f1", head)


def test_incomplete_or_unreadable_threshold_files_are_refused(setup, tmp_path):
    """Fichier tronqué, sans « classes », ou classe sans « insufficient_evidence » : message clair."""
    report = json.loads(setup["thresholds"].read_text(encoding="utf-8"))
    head = torch.load(setup["head_path"], weights_only=True)
    cases = {
        "lisible": setup["thresholds"].read_text(encoding="utf-8")[:40],
        "classes": json.dumps({k: v for k, v in report.items() if k != "classes"}),
        "insufficient_evidence": json.dumps({**report, "classes": {**report["classes"], "DR": {}}}),
    }
    for message, text in cases.items():
        bad = tmp_path / f"{message}.json"
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_thresholds(bad, CLASSES, "f1", head)
