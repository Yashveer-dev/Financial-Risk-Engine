# Real-Time AI/NLP Financial Risk Engine & 3D Geospatial Stress-Tester

> **S&P Global & CRISIL Code to Connect Hackathon 2026 — Case Study Round (Phase II of 2,000+ Registrations)**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-ASGI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![FinBERT](https://img.shields.io/badge/NLP-ProsusAI%2FFinBERT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/ProsusAI/finbert)
[![React](https://img.shields.io/badge/Frontend-React%20%2B%20Three.js-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![Demo Video](https://img.shields.io/badge/Watch-Demo%20Video-FF0000?style=flat-square&logo=youtube&logoColor=white)](https://youtu.be/aleGEZMthD0)

An end-to-end institutional financial risk intelligence platform engineered to ingest unstructured market wires in real time, extract structured risk catalysts via financial NLP (**ProsusAI/FinBERT**), and trigger automated Basel III stress-testing across a **$278.5M USD** wholesale banking portfolio — visualized on an interactive **Three.js 3D WebGL RiskGlobe** and **Streamlit** analytical cockpit.

---

## System Architecture

```text
+-------------------------------------------------------------------+
|                      LIVE DATA INGESTION TIER                     |
|   GDELT 2.0  •  Google News RSS  •  NewsAPI  •  Finnhub Streams   |
+---------------------------------+---------------------------------+
                                  | Unstructured Market Wires
                                  v
+-------------------------------------------------------------------+
|                      AI / NLP RISK ENGINE                         |
|   • Sentiment Polarity: ProsusAI/FinBERT Transformer [-1.0, +1.0] |
|   • Event Taxonomy: Credit / Macro / Geopolitical / M&A           |
|   • Geocoding & Calibrated Impact Severity Matrix (1–10)          |
+---------------------------------+---------------------------------+
                                  | Typed Pydantic V2 JSON Signal
                                  v
+-------------------------------------------------------------------+
|               FASTAPI ASYNC SERVER (api_server.py)                |
+----------------+---------------------------------+----------------+
                 | Impact >= 7/10                  | Live Stream
                 v                                 v
+---------------------------------+ +-------------------------------+
|   PORTFOLIO STRESS-TEST ENGINE  | |   3D WEBGL RISK GEOSPHERE     |
|   • $278.5M Wholesale EAD       | |   • React + Vite + Three.js   |
|   • Corporate Loans, Sovereign, | |   • Animated Contagion Arcs   |
|     CRE, Derivatives, HY Bonds  | |   • Streamlit Control Cockpit |
+---------------------------------+ +-------------------------------+
```

---

## Core Capabilities

- **Multi-Source Live Wire Ingestion:** Connects to GDELT 2.0, Google News RSS, NewsAPI, and Finnhub with deterministic high-impact fallback streams so demos never stall offline.
- **Financial Transformer NLP (`ProsusAI/finbert`):** Computes normalized financial sentiment polarity, classifies events across 5 institutional risk categories, and assigns calibrated `1–10` severity scores validated via **Pydantic V2**.
- **Automated Wholesale Portfolio Stress-Testing:** High-severity catalysts (`impact_score >= 7`) automatically execute mark-to-market haircuts and probability-of-default (PD) shocks across 5 Basel III asset classes (`$278.50M -> $253.52M`, `-8.97% MTM` under severe credit shock).
- **Interactive 3D WebGL RiskGlobe:** Built with **React, TypeScript, Tailwind CSS, and Three.js**, rendering geocoded risk epicenters and animated cross-border contagion arcs into institutional hubs.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend & API** | Python 3.11, FastAPI, Uvicorn, Pydantic V2 |
| **NLP & Quant Modeling** | HuggingFace Transformers (`ProsusAI/finbert`), Pandas, Plotly |
| **3D Geospatial Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Three.js, Lucide |
| **Analytical Cockpit** | Streamlit (`app.py`) |

---

## Quickstart

```bash
# 1. Clone repository
git clone https://github.com/Yashveer-dev/Financial-Risk-Engine.git
cd Financial-Risk-Engine

# 2. Create virtual environment & install dependencies
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate
pip install -r requirement.txt

# 3. Generate base NLP risk signals & start FastAPI server (port 8000)
python risk_engine.py
python api_server.py

# 4. Launch Streamlit analytical cockpit (optional, new terminal)
python -m streamlit run app.py

# 5. Launch 3D WebGL RiskGlobe frontend (new terminal)
cd frontend
npm install
npm run dev
```

Optional environment variables for live NewsAPI / Finnhub feeds (falls back automatically if omitted):

```powershell
$env:NEWSAPI_KEY="your_newsapi_key"
$env:FINNHUB_KEY="your_finnhub_key"
```