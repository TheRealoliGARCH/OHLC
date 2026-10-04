import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_validation_markets_are_exactly_predeclared_admissible_set():
    design = json.loads((ROOT / "data" / "future_validation_design.json").read_text())
    script = (ROOT / "experiments" / "future_market_validation.py").read_text()
    for market in ("CAC40", "FTSEMIB"):
        assert f'"{market}": ("local", "data/{market}.csv")' in script
    for market in ("NIKKEI225", "ASX200", "SHANGHAI_COMPOSITE", "TAIWAN_WEIGHTED", "IBEX35", "BOVESPA", "BMV_IPC"):
        assert f'"{market}": ("local", "data/{market}.csv")' not in script
    assert design["temporal_rule"]["minimum_post_transformation_periods"] == 20

def test_development_factor_set_is_unchanged():
    script = (ROOT / "experiments" / "future_market_validation.py").read_text()
    expected = ["SENSEX", "DAX", "FTSE100", "SP500", "SMI"]
    for market in expected:
        assert f'"{market}": ("local", "data/{market}.csv")' in script

def test_validation_markets_are_excluded_from_factor():
    script = (ROOT / "experiments" / "future_market_validation.py").read_text()
    assert '"validation_market_excluded_from_factor":True' in script
    assert "development_factor(dev_z" in script
