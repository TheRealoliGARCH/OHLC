import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments" / "data_audit.py"
SPEC = importlib.util.spec_from_file_location("data_audit", MODULE_PATH)
data_audit = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(data_audit)


def load_json(name):
    with (ROOT / "data" / name).open(encoding="utf-8") as handle:
        return json.load(handle)


def test_empirical_design_datasets_match_registry_roles():
    registry = load_json("data_registry.json")
    design = load_json("empirical_design.json")
    registry_datasets = registry["datasets"]

    for design_name, specification in design["designs"].items():
        role = specification["role"]
        expected = {
            name for name, record in registry_datasets.items()
            if record["model_role"] == role
        }
        assert set(specification["datasets"]) == expected, design_name


def test_empirical_design_has_no_dataset_in_multiple_designs():
    design = load_json("empirical_design.json")
    seen = []
    for specification in design["designs"].values():
        seen.extend(specification["datasets"])
    assert len(seen) == len(set(seen))


def test_development_design_is_unchanged():
    design = load_json("empirical_design.json")
    assert design["designs"]["development"]["datasets"] == [
        "SENSEX", "DAX", "FTSE100", "SP500", "SMI"
    ]
    assert design["designs"]["held_out_market_validation"]["datasets"] == [
        "RUSSELL2000"
    ]
