import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "experiments" / "data_audit.py"
SPEC = importlib.util.spec_from_file_location("data_audit", MODULE_PATH)
data_audit = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(data_audit)


def test_registry_covers_all_datasets():
    registry = data_audit.load_registry()
    assert set(registry["datasets"]) == set(data_audit.DATASETS)


def test_registry_has_all_dimensions():
    registry = data_audit.load_registry()
    required = {
        "provenance_status",
        "representation_status",
        "numerical_integrity_status",
        "temporal_status",
        "model_role",
    }
    for record in registry["datasets"].values():
        assert required <= set(record)
