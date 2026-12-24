"""`predict.py --help` et une option fausse répondent sans charger torch (audit du 24 déc., P2-4)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = """
import runpy, sys
sys.argv = ["predict.py", *sys.argv[1:]]
try:
    runpy.run_path("predict.py", run_name="__main__")
except SystemExit:
    pass
print("torch" in sys.modules)
"""


def _torch_loaded(*options: str) -> bool:
    out = subprocess.run([sys.executable, "-c", CHECK, *options], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1] == "True"


def test_help_and_a_wrong_option_do_not_load_torch():
    assert not _torch_loaded("--help")
    assert not _torch_loaded("image.png", "--option-inconnue")


def test_heavy_names_are_loaded_on_demand_and_match_their_source():
    import predict
    from src.pipeline.inference import THRESHOLD_POLICIES
    from src.pipeline.patient_decision import EYES

    assert predict.SKIN["head"] is not None
    assert tuple(THRESHOLD_POLICIES) == predict.POLICY_CHOICES
    assert tuple(sorted(EYES)) == predict.EYE_CHOICES
    for name in predict._HEAVY:
        assert getattr(predict, name) is not None
