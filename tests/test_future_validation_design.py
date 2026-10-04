import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_design():
    with (ROOT / "data" / "future_validation_design.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def test_declared_candidates_match_future_validation_pool():
    registry = json.loads(
        (ROOT / "data" / "data_registry.json").read_text(encoding="utf-8")
    )
    empirical = json.loads(
        (ROOT / "data" / "empirical_design.json").read_text(encoding="utf-8")
    )
    design = load_design()

    pool = empirical["designs"]["future_validation_pool"]["datasets"]
    assert design["declared_validation_candidates"] == pool

    eligible = {
        name for name, record in registry["datasets"].items()
        if record["model_role"] == "FUTURE_VALIDATION_ELIGIBLE"
    }
    assert set(design["declared_validation_candidates"]) == eligible


def test_development_factor_set_is_fixed_and_unchanged():
    design = load_design()
    assert design["development_factor_markets"] == [
        "SENSEX", "DAX", "FTSE100", "SP500", "SMI"
    ]


def test_temporal_rule_is_predeclared():
    design = load_design()
    rule = design["temporal_rule"]

    assert rule["calendar_alignment"] == "exact_date_intersection"
    assert rule["forward_fill"] is False
    assert rule["backward_fill"] is False
    assert rule["global_all_market_intersection"] is False
    assert rule["candidate_enters_development_factor"] is False
    assert rule["minimum_post_transformation_periods"] == 20
    assert rule["required_configuration_cells"].startswith("all three existing")
    assert "predictive performance" in design["validation_principles"][2]


def test_no_model_retuning_is_declared():
    design = load_design()
    assert design["model_specification"]["retuning_allowed"] is False
    assert design["non_goals"] == [
        "No change to B, W, H, k, rho, ridge penalties, or permutation settings.",
        "No addition of future-validation candidates to the development factor.",
        "No imputation or interpolation of non-overlapping dates.",
        "No performance-based exclusion or inclusion after results are observed.",
        "No causal interpretation from temporal admissibility.",
    ]
