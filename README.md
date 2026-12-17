# Financial News NLP & Portfolio Stress-Testing Service

[![CI & Deploy Pages](https://github.com/Yashveer-dev/Financial-Risk-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Yashveer-dev/Financial-Risk-Engine/actions/workflows/ci.yml)
**Live 3D Contagion Globe:** [https://yashveer-dev.github.io/Financial-Risk-Engine/](https://yashveer-dev.github.io/Financial-Risk-Engine/)

Built during **S&P Global & CRISIL Code to Connect 2026** *(Phase II / Case Study Round Finalist)*.

An end-to-end Python (`FastAPI` + `Pydantic V2`) and React/TypeScript (`Three.js`) project that ingests financial news headlines, scores sentiment polarity, classifies risk events, geocodes financial hubs, and simulates valuation and Expected Loss (`EL = EAD × PD × LGD`) shocks across a 5-asset sample banking portfolio.

---

## Architecture

1. **Ingestion (`risk_engine.py` → `DataIngestionPipe`):**
   - Pulls live headlines from **Google News Financial RSS** and **GDELT 2.0** (both zero-key), with optional `NEWSAPI_KEY` / `FINNHUB_KEY` connectors and a 6-event historical benchmark set.
2. **Sentiment & Event Scoring (`risk_engine.py` → `RiskEngineNLP`):**
   - Supports **ProsusAI/FinBERT** via HuggingFace Serverless Inference API (`HF_API_TOKEN`) or optional local `transformers` (`USE_LOCAL_FINBERT=true`), with a deterministic financial-lexicon fallback when running without model keys.
   - Every response explicitly reports `scoring_engine` (`ProsusAI/finbert-hf-api`, `ProsusAI/finbert-local`, or `financial_lexicon`).
3. **Portfolio Stress Simulator (`stress_tester.py`):**
   - Evaluates a 5-asset sample portfolio (`Corporate Loan`, `Sovereign Bond`, `Derivatives`, `Commercial Real Estate`, `High-Yield Bond`) under `Credit Event`, `Macroeconomic`, and `Geopolitical` scenarios.
4. **Interfaces:**
   - **FastAPI REST API (`api_server.py`):** `/health`, `GET /api/signals`, `GET /api/portfolio`, and `POST /api/analyze`.
   - **Streamlit Analytics Console (`app.py`):** Interactive headline picker + Plotly stress-test breakdown.
   - **React + Three.js Globe (`frontend/`):** 3D WebGL contagion visualization with standalone benchmark fallback.

---

## Quickstart

### 1. Backend & Streamlit
```bash
python -m venv venv
# Windows: .\venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# Run unit & API test suite
pytest -v

# Start FastAPI server on http://localhost:8000
python api_server.py

# Or launch Streamlit console
streamlit run app.py
```

*(Optional)* Set `HF_API_TOKEN=hf_...` in your environment to score headlines via `ProsusAI/finbert` on the HuggingFace Inference API.

### 2. React 3D Globe Frontend
```bash
cd frontend
npm install
npm run dev
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, active `default_scoring_engine`, and portfolio EAD summary |
| `GET` | `/api/signals?mode=preset\|live` | Scored & geocoded financial risk signals (cached for 5 minutes) |
| `GET` | `/api/portfolio` | Baseline 5-asset portfolio (`EAD`, `PD`, `LGD`, `Baseline_EL_USD`) |
| `POST` | `/api/analyze` | Score a custom headline (`{"source": "...", "text": "..."}`) and run portfolio stress simulation |
