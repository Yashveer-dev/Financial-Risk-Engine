import asyncio
import os
import time
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from risk_engine import DataIngestionPipe, RiskEngineNLP, RiskSignal
from stress_tester import get_wholesale_portfolio, run_portfolio_stress_test

USE_LOCAL_HF = os.getenv("USE_LOCAL_FINBERT", "false").lower() == "true"
CACHE_TTL_SECONDS = int(os.getenv("SIGNAL_CACHE_TTL_SECONDS", "300"))

_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173,https://portfolio-yvs.vercel.app",
)
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]
WILDCARD_CORS = ALLOWED_ORIGINS == ["*"]

app = FastAPI(
    title="Financial News NLP & Portfolio Stress-Test API",
    description=(
        "Ingests financial news headlines, scores sentiment (ProsusAI/FinBERT or financial lexicon), "
        "classifies event categories, and simulates portfolio valuation and Expected Loss shocks."
    ),
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if WILDCARD_CORS else ALLOWED_ORIGINS,
    allow_credentials=not WILDCARD_CORS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

engine = RiskEngineNLP(use_hf=USE_LOCAL_HF)

_signal_cache: Dict[str, Dict[str, Any]] = {}


class AnalyzeHeadlineRequest(BaseModel):
    source: str = Field(default="Custom Wire", min_length=1, max_length=120)
    text: str = Field(..., min_length=5, max_length=2000)
    force_stress_test: bool = Field(
        default=False,
        description="Run portfolio stress simulation even if impact_score < 7",
    )


class PortfolioStressSummary(BaseModel):
    triggered: bool
    baseline_ead_usd: float
    stressed_valuation_usd: float
    valuation_loss_usd: float
    valuation_loss_pct: float
    baseline_expected_loss_usd: float
    stressed_expected_loss_usd: float
    expected_loss_delta_usd: float
    assets: List[Dict[str, Any]]


class AnalyzeHeadlineResponse(BaseModel):
    signal: RiskSignal
    stress_test: PortfolioStressSummary


def _compute_stress_summary(signal: RiskSignal, force: bool = False) -> PortfolioStressSummary:
    portfolio_df = get_wholesale_portfolio()
    baseline_val = float(portfolio_df["Current_Value_USD"].sum())
    baseline_el = float(portfolio_df["Baseline_EL_USD"].sum())

    if not (signal.trigger_stress_test or force):
        return PortfolioStressSummary(
            triggered=False,
            baseline_ead_usd=round(baseline_val, 2),
            stressed_valuation_usd=round(baseline_val, 2),
            valuation_loss_usd=0.0,
            valuation_loss_pct=0.0,
            baseline_expected_loss_usd=round(baseline_el, 2),
            stressed_expected_loss_usd=round(baseline_el, 2),
            expected_loss_delta_usd=0.0,
            assets=portfolio_df.to_dict(orient="records"),
        )

    stressed_df = run_portfolio_stress_test(
        portfolio_df, signal.event_classification, signal.impact_score
    )
    stressed_val = float(stressed_df["Stressed_Value_USD"].sum())
    val_loss = float(stressed_df["Valuation_Loss_USD"].sum())
    stressed_el = float(stressed_df["Stressed_EL_USD"].sum())
    el_delta = float(stressed_df["EL_Delta_USD"].sum())
    loss_pct = (val_loss / baseline_val) * 100.0 if baseline_val else 0.0

    return PortfolioStressSummary(
        triggered=True,
        baseline_ead_usd=round(baseline_val, 2),
        stressed_valuation_usd=round(stressed_val, 2),
        valuation_loss_usd=round(val_loss, 2),
        valuation_loss_pct=round(loss_pct, 2),
        baseline_expected_loss_usd=round(baseline_el, 2),
        stressed_expected_loss_usd=round(stressed_el, 2),
        expected_loss_delta_usd=round(el_delta, 2),
        assets=stressed_df.to_dict(orient="records"),
    )


def _build_signals_sync(mode: str, query: str) -> List[Dict[str, Any]]:
    cache_key = f"{mode}:{query}"
    now = time.time()
    cached = _signal_cache.get(cache_key)
    if cached and (now - cached["ts"]) < CACHE_TTL_SECONDS:
        return cached["data"]

    raw_items: List[Dict[str, Any]] = []
    if mode == "live":
        raw_items.extend(DataIngestionPipe.fetch_global_financial_rss(query=query, max_records=5))
        raw_items.extend(DataIngestionPipe.fetch_gdelt_news(query=query, max_records=4))

    if not raw_items:
        raw_items = DataIngestionPipe.fetch_mock_data_feed()

    seen_headlines = set()
    signals: List[Dict[str, Any]] = []
    for item in raw_items:
        headline = str(item.get("text", "")).strip()
        if not headline or headline.lower() in seen_headlines:
            continue
        seen_headlines.add(headline.lower())
        sig = engine.process_text(
            source=item.get("source", "Financial Wire"),
            text=headline,
            forced_geo=item.get("forced_geo"),
        )
        signals.append(sig.model_dump())

    _signal_cache[cache_key] = {"ts": now, "data": signals}
    return signals


@app.get("/health")
async def health_check():
    portfolio_df = get_wholesale_portfolio()
    hf_token_set = bool(os.getenv("HF_API_TOKEN", "").strip())
    active_scorer = (
        "ProsusAI/finbert-hf-api"
        if hf_token_set
        else ("ProsusAI/finbert-local" if USE_LOCAL_HF else "financial_lexicon")
    )
    return {
        "status": "ok",
        "version": app.version,
        "default_scoring_engine": active_scorer,
        "portfolio_assets": len(portfolio_df),
        "baseline_ead_usd": float(portfolio_df["Current_Value_USD"].sum()),
    }


@app.get("/signals", response_model=List[RiskSignal])
@app.get("/api/signals", response_model=List[RiskSignal])
async def list_signals(
    mode: Literal["preset", "live"] = Query(default="preset"),
    query: str = Query(default="central bank OR inflation OR default OR debt", max_length=160),
):
    try:
        return await asyncio.to_thread(_build_signals_sync, mode, query)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to ingest risk signals: {exc}") from exc


@app.get("/api/portfolio")
async def get_portfolio():
    df = get_wholesale_portfolio()
    return {
        "total_ead_usd": float(df["Current_Value_USD"].sum()),
        "baseline_expected_loss_usd": round(float(df["Baseline_EL_USD"].sum()), 2),
        "assets": df.to_dict(orient="records"),
    }


@app.post("/api/analyze", response_model=AnalyzeHeadlineResponse)
async def analyze_headline(payload: AnalyzeHeadlineRequest):
    cleaned = payload.text.strip()
    if len(cleaned) < 5:
        raise HTTPException(status_code=422, detail="Headline text must contain at least 5 non-whitespace characters.")

    def _run():
        sig = engine.process_text(source=payload.source.strip(), text=cleaned)
        stress = _compute_stress_summary(sig, force=payload.force_stress_test)
        return AnalyzeHeadlineResponse(signal=sig, stress_test=stress)

    return await asyncio.to_thread(_run)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, reload=False)
