import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_aggregate_inference_declares_non_independence():
    script = (ROOT / "experiments" / "future_validation_inference.py").read_text()
    assert "descriptive_only_non_independent_cells" in script
    assert "n=2" in script


def test_aggregate_inference_does_not_modify_model_specification():
    script = (ROOT / "experiments" / "future_validation_inference.py").read_text()
    assert "retuning" not in script.lower()
    assert "model specification" in script.lower()
    assert "preregistered" in script.lower()


def test_future_validation_result_schema_is_expected():
    design = json.loads(
        (ROOT / "data" / "future_validation_design.json").read_text()
    )
    assert design["model_specification"]["retuning_allowed"] is False
    assert design["temporal_rule"]["minimum_post_transformation_periods"] == 20
