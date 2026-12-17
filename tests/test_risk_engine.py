import math
from fastapi.testclient import TestClient

from api_server import app
from risk_engine import RiskEngineNLP
from stress_tester import get_wholesale_portfolio, run_portfolio_stress_test

client = TestClient(app)


def test_negative_credit_headline_triggers_stress_test():
    nlp = RiskEngineNLP(use_hf=False)
    sig = nlp.process_text(
        source="Reuters",
        text="Silicon Valley Bank faces emergency liquidity shortfall and deposit run as credit default swaps surge.",
    )
    assert sig.sentiment_score < 0
    assert sig.event_classification == "Credit Event"
    assert sig.impact_score >= 7
    assert sig.trigger_stress_test is True
    assert sig.entity_mentioned == "Silicon Valley Bank"
    assert sig.scoring_engine == "financial_lexicon"


def test_positive_product_headline_does_not_trigger_stress():
    nlp = RiskEngineNLP(use_hf=False)
    sig = nlp.process_text(
        source="Nikkei",
        text="Taiwan TSMC unveils breakthrough 2nm semiconductor innovation with record profit growth.",
    )
    assert sig.sentiment_score > 0
    assert sig.event_classification == "Product Launch"
    assert sig.impact_score < 7
    assert sig.trigger_stress_test is False
    assert sig.geolocation.country == "Taiwan"


def test_geolocation_prefers_longer_phrase_over_substring():
    nlp = RiskEngineNLP(use_hf=False)
    sig = nlp.process_text(
        source="ET",
        text="Reserve Bank of India tightens unsecured credit risk weights across Mumbai lenders.",
    )
    assert sig.geolocation.country == "India"
    assert sig.geolocation.country_code == "IN"


def test_baseline_portfolio_expected_loss_formula():
    df = get_wholesale_portfolio()
    assert len(df) == 5
    assert math.isclose(float(df["Current_Value_USD"].sum()), 278_500_000.0, rel_tol=1e-6)
    for _, row in df.iterrows():
        expected_el = row["EAD_USD"] * row["Baseline_PD"] * row["Baseline_LGD"]
        assert math.isclose(row["Baseline_EL_USD"], expected_el, rel_tol=1e-9)


def test_credit_event_stress_increases_expected_loss_and_clamps_pd():
    df = get_wholesale_portfolio()
    stressed = run_portfolio_stress_test(df, "Credit Event", impact_score=10)
    assert float(stressed["Stressed_Value_USD"].sum()) < float(df["Current_Value_USD"].sum())
    assert float(stressed["Stressed_EL_USD"].sum()) > float(df["Baseline_EL_USD"].sum())
    assert (stressed["Stressed_PD"] <= 1.0).all()


def test_geopolitical_shock_models_sovereign_safe_haven_flight():
    df = get_wholesale_portfolio()
    stressed = run_portfolio_stress_test(df, "Geopolitical", impact_score=10)
    sov = stressed[stressed["Asset_Class"] == "Sovereign Bond"].iloc[0]
    assert sov["Valuation_Shock_%"] > 0
    assert sov["Stressed_Value_USD"] > sov["Current_Value_USD"]


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["portfolio_assets"] == 5
    assert body["baseline_ead_usd"] == 278_500_000.0


def test_signals_endpoint_returns_validated_list():
    res = client.get("/api/signals?mode=preset")
    assert res.status_code == 200
    items = res.json()
    assert isinstance(items, list)
    assert len(items) >= 5
    first = items[0]
    assert "sentiment_score" in first
    assert "scoring_engine" in first
    assert "geolocation" in first


def test_portfolio_endpoint():
    res = client.get("/api/portfolio")
    assert res.status_code == 200
    body = res.json()
    assert body["total_ead_usd"] == 278_500_000.0
    assert len(body["assets"]) == 5


def test_analyze_endpoint_triggers_stress_on_severe_headline():
    res = client.post(
        "/api/analyze",
        json={
            "source": "Bloomberg",
            "text": "Credit Suisse emergency bond wipeout triggers banking default crisis across Zurich.",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["signal"]["trigger_stress_test"] is True
    assert body["stress_test"]["triggered"] is True
    assert body["stress_test"]["valuation_loss_usd"] > 0
    assert body["stress_test"]["expected_loss_delta_usd"] > 0


def test_analyze_endpoint_rejects_short_or_blank_text():
    res = client.post("/api/analyze", json={"source": "Test", "text": "   "})
    assert res.status_code == 422
