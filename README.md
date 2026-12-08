# Cross Sets CMC — CoinMarketCap Cross-Market Intelligence and Analyze Desk and Platform.

## Overview
Cross Sets CMC enables users, traders and researchers to analyze relationships across CoinMarketCap's live cryptocurrency markets, sector categories, DEX liquidity pools, and the CoinMarketCap 20 Index on one simple, single, unified comparable scale.


**Hackathon:** Build with CMC: API Hackathon  
**Selected Track:** Data and Visualisation
**Stack:** `FastAPI` + `Polars` + `httpx` + `TradingView Lightweight Charts`
**Live Web App:** [live website](https://cross-sets-cmc.onrender.com/)
**Unified Full-Screen Desk:** [dashboard](https://cross-sets-cmc.onrender.com/dashboard)
**Live API Call Telemetry:** [api/v1/evidence](https://cross-sets-cmc.onrender.com/api/v1/evidence)
**Demo Video:** [Watch the Demo Walkthrough](https://youtu.be/IDwT9HpEQwM?si=eUosePfCbD8k44Q5)  
**DoraHacks BUIDL:** [DoraHacks Submission](https://dorahacks.io/build/52847)  

---

## 1. What Cross Sets Reveals

Single-asset price charts hide the most actionable signals in crypto: **relative ecosystem leadership, pair valuation dislocations, and market-neutral residual alpha**. **Cross Sets CMC** replaces cluttered multi-tab spreadsheets with a unified, interactive visual research desk powered exclusively by the **CoinMarketCap Pro API** and vectorized in **Polars**.

Instead of comparing tokens manually across separate tabs; users, traders and researchers can pair any two CoinMarketCap-listed markets (`Market A` vs `Market B`) and inspect their relationship on one comparable scale.

### Key Features
* **Embedded Home "Analyze" Workbench and Full-Screen Unified Desk (`/dashboard`):** Pair any two CMC-listed assets across 14d, 30d, 60d, or 90d lookback windows with interactive **TradingView Lightweight Charts** and vectorized **Polars** performance metrics (period return, annualized volatility, return correlation, OLS beta, and rolling ratio Z-score).

* **Four Quantitative Relationship Models:**
  1. **01 Relative Performance (`A vs B`):** Rebased to 100 to expose which market is genuinely leading.
  2. **02 Ratio Model (`A / B`):** Tracks live pair ratios (`SOL/ETH`, `ETH/BTC`) alongside rolling Z-scores to highlight divergence regimes.
  3. **03 Difference Model (`A − B`):** Measures nominal price spread expansion and contraction.
  4. **04 Beta-Adjusted Model (`A − βB`):** Uses Polars OLS covariance/variance against the **CoinMarketCap 20 Index (`/v3/index/cmc20-historical`)** to strip out passive market beta and isolate true idiosyncratic alpha.

* **Live CMC Markets Board:** Ranked spot markets from `/v1/cryptocurrency/listings/latest` with 1h/24h/7d momentum, 24h volume, market cap, and dominance. Clicking any row loads it directly into the Analyze workbench.
  
* **Interactive CMC Market Heatmaps:** Visualizes 24-hour capital rotation with a one-click toggle between **CMC Market Sectors** (`/v1/cryptocurrency/categories`) and **Top CMC Cryptocurrencies**.
  
* **CEX-vs-DEX Liquidity Basis:** Compares aggregate CEX spot quotes against on-chain DEX pool execution prices and pool liquidity depth in basis points (bps).

---

## 2. CoinMarketCap API Endpoints Used

| Endpoint | Purpose in Cross Sets CMC|
| :--- | :--- |
| `GET /v1/cryptocurrency/map` | Canonical numeric `crypto_id` resolution (0 credits) to eliminate ticker collisions. |
| `GET /v1/cryptocurrency/listings/latest` | Live CMC Markets board, 1h/24h/7d percentage changes, volume, and dominance. |
| `GET /v1/cryptocurrency/categories` | Live CMC Market Sector Heatmaps (`Layer 1`, `Smart Contracts`, `DeFi`, `AI & Big Data`, `Memes`, `Layer 2`). |
| `GET /v1/global-metrics/quotes/latest` | Global crypto market cap, 24h volume, and BTC/ETH dominance metrics. |
| `GET /v3/cryptocurrency/quotes/historical` | Aligned daily historical series for Polars multi-model vectorization. |
| `GET /v3/index/cmc20-historical` | CoinMarketCap 20 Index historical benchmark for OLS beta and residual alpha regressions. |
| `GET /v4/dex/spot-pairs/latest` | On-chain DEX pool liquidity and CEX-vs-DEX basis spread calculations (in bps). |

---

## 3. Visible Evidence of a Real CoinMarketCap API Call

Cross Sets CMC also exposes a live, telemetry endpoint at [`/api/v1/evidence`](https://cross-sets-cmc.onrender.com/api/v1/evidence) and inside the Unified Desk UI so judges can inspect live request parameters, `credit_count`, and response payloads in real time.

### Request Code (`app/cmc_client.py`)
```python
resp = await client.get(
    "[https://pro-api.coinmarketcap.com/v1/cryptocurrency/listings/latest](https://pro-api.coinmarketcap.com/v1/cryptocurrency/listings/latest)",
    params={"limit": 16, "convert": "USD", "sort": "market_cap"},
    headers={
        "Accept": "application/json",
        "X-CMC_PRO_API_KEY": os.getenv("CMC_API_KEY"),
    },
)
```

### Live Response Excerpt
```json
{
  "status": {
    "timestamp": "2026-12-07T18:20:00.000Z",
    "error_code": 0,
    "credit_count": 1
  },
  "data": [
    {
      "id": 1,
      "name": "Bitcoin",
      "symbol": "BTC",
      "cmc_rank": 1,
      "quote": {
        "USD": {
          "price": 91420.50,
          "percent_change_24h": 2.18,
          "market_cap_dominance": 56.4
        }
      }
    }
  ]
}
```

---

## 4. API Feedback: What Worked Well and What Got in the Way

* **What the API made possible:** Combining `/v1/cryptocurrency/categories`, `/v3/cryptocurrency/quotes/historical`, and `/v3/index/cmc20-historical` under one unified Pro API key allowed Cross Sets CMC to compute live sector heatmaps, pair ratio Z-scores, and index-neutral beta regressions in a single Polars pipeline with transparent `credit_count` telemetry.

* **What got in the way:** On-chain DEX endpoints (`/v4/dex/spot-pairs/latest`) index liquidity pools by contract address and `network_slug` rather than canonical `crypto_id`, requiring extra symbol-normalization logic when joining DEX pool execution quotes against CEX spot listings. Additionally, `/v3` historical endpoints require `interval=daily` and return `quote` structures that differ slightly from `/v1` spot listings, requiring defensive response parsing.

---

## 5. Local Setup & Security Hygiene

API keys are loaded strictly from environment variables via `python-dotenv` and excluded from Git via `.gitignore`.
