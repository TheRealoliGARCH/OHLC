import pytest

from experiments.future_validation_inference import summarize


def make_rows():
    rows = []
    values = {
        ("CAC40", 20, "low"): 0.02,
        ("CAC40", 20, "full"): 0.01,
        ("CAC40", 40, "low"): 0.004,
        ("CAC40", 40, "full"): 0.006,
        ("CAC40", 60, "low"): 0.005,
        ("CAC40", 60, "full"): 0.022,
        ("FTSEMIB", 20, "low"): -0.02,
        ("FTSEMIB", 20, "full"): 0.001,
        ("FTSEMIB", 40, "low"): 0.006,
        ("FTSEMIB", 40, "full"): 0.013,
        ("FTSEMIB", 60, "low"): 0.051,
        ("FTSEMIB", 60, "full"): 0.015,
    }
    for key, delta in values.items():
        rows.append(
            {
                "status": "ok",
                "market": key[0],
                "B": key[1],
                "state": key[2],
                "delta_rmse": delta,
                "perm_p_improve": 0.02 if key == ("FTSEMIB", 40, "full") else 0.2,
            }
        )
    return rows


def test_requires_complete_predeclared_12_cell_design():
    rows = make_rows()[:-1]
    with pytest.raises(ValueError, match="12 successful"):
        summarize(rows)


def test_aggregate_does_not_treat_cells_as_independent_markets():
    out = summarize(make_rows())
    assert out["design"]["n_cells"] == 12
    assert out["market_level"]["summary"]["CAC40"]["n_cells"] == 6
    assert out["market_level"]["summary"]["FTSEMIB"]["n_cells"] == 6
    assert out["market_level"]["two_sided_exact_sign_test_p"] == 0.5


def test_reports_multiple_comparison_threshold_without_claiming_confirmation():
    out = summarize(make_rows())
    assert out["cell_permutation_summary"]["bonferroni_alpha"] == pytest.approx(0.05 / 12)
    assert out["design"]["aggregate_statistic_predeclared"] is False
    assert "exploratory" in out["interpretation"]
