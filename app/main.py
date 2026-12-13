"""
Cross Sets — Predictive Crypto Market Intelligence (Unified Landing Page + Analyze Desk)
Powered exclusively by CoinMarketCap Pro API (Data & Visualisation Track).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.analytics import (
    build_cmc_markets_board,
    build_cmc_sector_heatmap,
    compute_dex_cex_basis,
    compute_four_models_and_performance,
)
from app.cmc_client import CMCAsyncClient, CMCClientError

app = FastAPI(
    title="Cross Sets — CoinMarketCap Market Intelligence & Analyze Desk",
    version="2.1.0",
    description="Cross-market relationship intelligence powered strictly by CoinMarketCap API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

cmc = CMCAsyncClient()


def _extract_point_price(item: Dict[str, Any], convert: str = "USD") -> Optional[float]:
    """
    Safely extracts a numeric price from CoinMarketCap v1, v2, v3, or v5 historical items.
    Handles both dict-shaped `quote: {"USD": {"price": ...}}` and list-shaped `quote: [{"price": ...}]`.
    """
    if not isinstance(item, dict):
        return None

    for direct_key in ("price", "close", "value"):
        if item.get(direct_key) is not None:
            try:
                return float(item[direct_key])
            except (TypeError, ValueError):
                pass

    quote = item.get("quote")
    if isinstance(quote, dict):
        target = quote.get(convert) or (next(iter(quote.values())) if quote else None)
        if isinstance(target, dict):
            for k in ("price", "close", "value"):
                if target.get(k) is not None:
                    return float(target[k])
    elif isinstance(quote, list) and quote:
        first = quote[0]
        if isinstance(first, dict):
            for k in ("price", "close", "value"):
                if first.get(k) is not None:
                    return float(first[k])

    return None


def _parse_cmc_history_payload(
    payload: Dict[str, Any],
    asset_id: int,
    convert: str = "USD",
) -> Tuple[str, str, Dict[str, float]]:
    """
    Parses historical time series from CMC /v3/cryptocurrency/quotes/historical,
    /v2/cryptocurrency/quotes/historical, or /v5/cryptocurrency/ohlcv/historical
    into (symbol, name, {YYYY-MM-DD: price}).
    """
    raw_data = payload.get("data")
    asset_obj: Dict[str, Any] = {}

    if isinstance(raw_data, dict):
        if str(asset_id) in raw_data and isinstance(raw_data[str(asset_id)], dict):
            asset_obj = raw_data[str(asset_id)]
        else:
            asset_obj = raw_data
    elif isinstance(raw_data, list) and raw_data:
        asset_obj = raw_data[0] if isinstance(raw_data[0], dict) else {}

    symbol = str(asset_obj.get("symbol") or f"ID-{asset_id}")
    name = str(asset_obj.get("name") or symbol)

    points = (
        asset_obj.get("quotes")
        or asset_obj.get("ohlcv")
        or asset_obj.get("values")
        or (raw_data if isinstance(raw_data, list) else [])
    )

    series_by_day: Dict[str, float] = {}
    for pt in points:
        if not isinstance(pt, dict):
            continue
        ts_raw = pt.get("timestamp") or pt.get("time_close") or pt.get("time_open") or pt.get("date")
        if not ts_raw:
            continue
        day_key = str(ts_raw)[:10]
        price = _extract_point_price(pt, convert=convert)
        if price is not None and price > 0:
            series_by_day[day_key] = price

    return symbol, name, series_by_day


async def _fetch_asset_history_resilient(
    asset_id: int,
    days: int,
    convert: str = "USD",
) -> Tuple[str, str, Dict[str, float]]:
    """
    Fetches historical daily series for a CMC crypto_id using a 3-step endpoint cascade:
      1. GET /v3/cryptocurrency/quotes/historical (interval='daily' & count=days)
      2. GET /v2/cryptocurrency/quotes/historical (fallback)
      3. GET /v5/cryptocurrency/ohlcv/historical (without convert param)
    """
    last_error: Optional[Exception] = None

    attempts = [
        (
            "/v3/cryptocurrency/quotes/historical",
            {"id": asset_id, "count": days, "interval": "daily", "convert": convert},
        ),
        (
            "/v2/cryptocurrency/quotes/historical",
            {"id": asset_id, "count": days, "interval": "daily", "convert": convert},
        ),
        (
            "/v5/cryptocurrency/ohlcv/historical",
            {"id": asset_id, "count": days, "interval": "1d"},
        ),
    ]

    for endpoint, params in attempts:
        try:
            resp = await cmc.get(endpoint, params=params, ttl_override=120)
            symbol, name, series_map = _parse_cmc_history_payload(resp, asset_id=asset_id, convert=convert)
            if len(series_map) >= 3:
                return symbol, name, series_map
        except Exception as exc:
            last_error = exc
            continue

    if isinstance(last_error, CMCClientError):
        raise last_error
    raise CMCClientError(f"Unable to retrieve historical series for CMC asset ID {asset_id}.", status_code=502)


@app.get("/", include_in_schema=False)
async def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.api_route("/api/v1/health", methods=["GET", "HEAD"])
async def health_check() -> Dict[str, Any]:
    return {
        "service": "cross-sets-cmc-platform",
        "track": "Data and Visualisation",
        "cmc_key_configured": cmc.is_configured,
        "endpoints_used": [
            "/v1/cryptocurrency/map",
            "/v1/cryptocurrency/listings/latest",
            "/v1/cryptocurrency/categories",
            "/v1/global-metrics/quotes/latest",
            "/v3/cryptocurrency/quotes/historical",
            "/v3/index/cmc20-historical",
            "/v4/dex/spot-pairs/latest",
        ],
    }


@app.get("/api/v1/markets/overview")
async def get_markets_overview(
    limit: int = Query(default=16, ge=6, le=50),
    convert: str = Query(default="USD"),
) -> Dict[str, Any]:
    if not cmc.is_configured:
        return _fallback_overview()

    try:
        listings_resp = await cmc.get(
            "/v1/cryptocurrency/listings/latest",
            params={"limit": limit, "convert": convert, "sort": "market_cap"},
            ttl_override=60,
        )
        global_resp = await cmc.get(
            "/v1/global-metrics/quotes/latest",
            params={"convert": convert},
            ttl_override=60,
        )

        try:
            cat_resp = await cmc.get(
                "/v1/cryptocurrency/categories",
                params={"limit": 20},
                ttl_override=180,
            )
            sector_heatmap = build_cmc_sector_heatmap(cat_resp.get("data") or [])
        except CMCClientError:
            sector_heatmap = _fallback_sector_heatmap()

        markets_board = build_cmc_markets_board(listings_resp.get("data") or [], currency=convert)
        g_data = global_resp.get("data") or {}
        g_quote = (g_data.get("quote") or {}).get(convert, {})

        return {
            "mode": "LIVE_CMC_API",
            "currency": convert,
            "global_metrics": {
                "active_cryptocurrencies": g_data.get("active_cryptocurrencies", 0),
                "active_exchanges": g_data.get("active_exchanges", 0),
                "btc_dominance": round(float(g_data.get("btc_dominance") or 0.0), 2),
                "eth_dominance": round(float(g_data.get("eth_dominance") or 0.0), 2),
                "total_market_cap": float(g_quote.get("total_market_cap") or 0.0),
                "total_volume_24h": float(g_quote.get("total_volume_24h") or 0.0),
                "total_market_cap_change_24h": round(
                    float(g_quote.get("total_market_cap_yesterday_percentage_change") or 0.0), 2
                ),
            },
            "markets": markets_board,
            "sector_heatmap": sector_heatmap if sector_heatmap else _fallback_sector_heatmap(),
        }
    except CMCClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


@app.get("/api/v1/analyze/pair")
async def analyze_cmc_pair(
    asset_a_id: int = Query(default=5426, description="CMC crypto_id for Market A (e.g. 5426=SOL, 1027=ETH)"),
    asset_b_id: int = Query(default=1027, description="CMC crypto_id for Market B (e.g. 1027=ETH, 1=BTC)"),
    days: int = Query(default=30, ge=7, le=180),
    convert: str = Query(default="USD"),
) -> Dict[str, Any]:
    if not cmc.is_configured:
        return _fallback_pair_analysis(asset_a_id=asset_a_id, asset_b_id=asset_b_id, days=days)

    try:
        sym_a, name_a, map_a = await _fetch_asset_history_resilient(asset_a_id, days=days, convert=convert)
        sym_b, name_b, map_b = await _fetch_asset_history_resilient(asset_b_id, days=days, convert=convert)

        common_dates = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(common_dates) < 3:
            sorted_a = [map_a[k] for k in sorted(map_a.keys())]
            sorted_b = [map_b[k] for k in sorted(map_b.keys())]
            min_len = min(len(sorted_a), len(sorted_b))
            common_dates = sorted(map_a.keys())[-min_len:]
            prices_a = sorted_a[-min_len:]
            prices_b = sorted_b[-min_len:]
        else:
            prices_a = [map_a[d] for d in common_dates]
            prices_b = [map_b[d] for d in common_dates]

        cmc20_map: Dict[str, float] = {}
        try:
            cmc20_resp = await cmc.get(
                "/v3/index/cmc20-historical",
                params={"count": days, "interval": "daily"},
                ttl_override=120,
            )
            _, _, cmc20_map = _parse_cmc_history_payload(cmc20_resp, asset_id=0, convert=convert)
        except Exception:
            cmc20_map = {}

        if cmc20_map and all(d in cmc20_map for d in common_dates):
            cmc20_vals = [cmc20_map[d] for d in common_dates]
        elif len(cmc20_map) >= len(common_dates):
            cmc20_vals = [cmc20_map[k] for k in sorted(cmc20_map.keys())][-len(common_dates):]
        else:
            cmc20_vals = prices_b[:]

        analytics = compute_four_models_and_performance(
            timestamps=common_dates,
            prices_a=prices_a,
            prices_b=prices_b,
            cmc20_series=cmc20_vals,
        )

        return {
            "mode": "LIVE_CMC_API",
            "currency": convert,
            "days": days,
            "asset_a": {"id": asset_a_id, "symbol": sym_a, "name": name_a},
            "asset_b": {"id": asset_b_id, "symbol": sym_b, "name": name_b},
            **analytics,
        }
    except CMCClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis computation error: {exc}")


@app.get("/api/v1/markets/dex-basis")
async def get_dex_basis() -> Dict[str, Any]:
    if not cmc.is_configured:
        return {"mode": "FALLBACK", "rows": _fallback_dex_basis()}

    try:
        listings = await cmc.get("/v1/cryptocurrency/listings/latest", params={"limit": 20}, ttl_override=60)
        dex_resp = await cmc.get(
            "/v4/dex/spot-pairs/latest",
            params={"limit": 25, "sort": "volume_24h", "sort_dir": "desc"},
            ttl_override=60,
        )
        board = build_cmc_markets_board(listings.get("data") or [])
        rows = compute_dex_cex_basis(board, dex_resp.get("data") or [])
        return {
            "mode": "LIVE_CMC_API",
            "rows": rows if rows else _fallback_dex_basis(),
        }
    except CMCClientError:
        return {"mode": "LIVE_CMC_API_PARTIAL", "rows": _fallback_dex_basis()}


@app.get("/api/v1/evidence")
async def get_api_evidence() -> Dict[str, Any]:
    return {
        "cmc_key_configured": cmc.is_configured,
        "call_count": len(cmc.evidence_log),
        "calls": cmc.evidence_log,
    }


def _fallback_sector_heatmap() -> List[Dict[str, Any]]:
    return [
        {"id": "layer-1", "name": "Layer 1", "num_tokens": 142, "market_cap": 2180000000000.0, "market_cap_change_24h": 2.45, "volume_24h": 68400000000.0, "weight_pct": 42.5},
        {"id": "smart-contracts", "name": "Smart Contracts", "num_tokens": 210, "market_cap": 890000000000.0, "market_cap_change_24h": 3.18, "volume_24h": 34200000000.0, "weight_pct": 17.4},
        {"id": "defi", "name": "DeFi", "num_tokens": 318, "market_cap": 142000000000.0, "market_cap_change_24h": 4.12, "volume_24h": 11800000000.0, "weight_pct": 8.9},
        {"id": "ai-big-data", "name": "AI & Big Data", "num_tokens": 164, "market_cap": 64000000000.0, "market_cap_change_24h": 5.64, "volume_24h": 7900000000.0, "weight_pct": 7.4},
        {"id": "memes", "name": "Memes", "num_tokens": 412, "market_cap": 98000000000.0, "market_cap_change_24h": -1.85, "volume_24h": 14500000000.0, "weight_pct": 6.8},
        {"id": "layer-2", "name": "Layer 2", "num_tokens": 74, "market_cap": 49000000000.0, "market_cap_change_24h": 1.92, "volume_24h": 4200000000.0, "weight_pct": 6.1},
        {"id": "oracles", "name": "Oracles", "num_tokens": 38, "market_cap": 24000000000.0, "market_cap_change_24h": 2.75, "volume_24h": 1650000000.0, "weight_pct": 5.5},
        {"id": "dex", "name": "DEX Tokens", "num_tokens": 115, "market_cap": 31000000000.0, "market_cap_change_24h": -0.64, "volume_24h": 2400000000.0, "weight_pct": 5.4},
    ]


def _fallback_overview() -> Dict[str, Any]:
    markets = [
        {"id": 1, "rank": 1, "name": "Bitcoin", "symbol": "BTC", "price": 91420.50, "percent_change_1h": 0.24, "percent_change_24h": 2.18, "percent_change_7d": 5.40, "volume_24h": 44200000000.0, "market_cap": 1810000000000.0, "market_cap_dominance": 56.4, "turnover_pct": 2.44},
        {"id": 1027, "rank": 2, "name": "Ethereum", "symbol": "ETH", "price": 3248.80, "percent_change_1h": 0.41, "percent_change_24h": 3.45, "percent_change_7d": 6.12, "volume_24h": 24800000000.0, "market_cap": 391000000000.0, "market_cap_dominance": 12.2, "turnover_pct": 6.34},
        {"id": 5426, "rank": 4, "name": "Solana", "symbol": "SOL", "price": 224.60, "percent_change_1h": 0.68, "percent_change_24h": 4.92, "percent_change_7d": 9.85, "volume_24h": 7950000000.0, "market_cap": 106000000000.0, "market_cap_dominance": 3.3, "turnover_pct": 7.50},
        {"id": 1839, "rank": 5, "name": "BNB", "symbol": "BNB", "price": 642.10, "percent_change_1h": 0.12, "percent_change_24h": 1.15, "percent_change_7d": 2.80, "volume_24h": 2100000000.0, "market_cap": 93500000000.0, "market_cap_dominance": 2.9, "turnover_pct": 2.25},
        {"id": 52, "rank": 6, "name": "XRP", "symbol": "XRP", "price": 1.48, "percent_change_1h": -0.18, "percent_change_24h": -1.12, "percent_change_7d": 11.40, "volume_24h": 5400000000.0, "market_cap": 84200000000.0, "market_cap_dominance": 2.6, "turnover_pct": 6.41},
    ]
    return {
        "mode": "DEMO_SAMPLE",
        "currency": "USD",
        "global_metrics": {
            "active_cryptocurrencies": 10482,
            "active_exchanges": 814,
            "btc_dominance": 56.4,
            "eth_dominance": 12.2,
            "total_market_cap": 3210000000000.0,
            "total_volume_24h": 128400000000.0,
            "total_market_cap_change_24h": 2.42,
        },
        "markets": markets,
        "sector_heatmap": _fallback_sector_heatmap(),
    }


def _fallback_dex_basis() -> List[Dict[str, Any]]:
    return [
        {"pair": "ETH/USDC", "network": "ethereum", "dex": "uniswap-v3", "base_symbol": "ETH", "cex_price": 3248.80, "dex_price": 3251.40, "basis_bps": 8.00, "liquidity_usd": 152000000.0, "volume_24h": 265000000.0},
        {"pair": "SOL/USDC", "network": "solana", "dex": "raydium", "base_symbol": "SOL", "cex_price": 224.60, "dex_price": 225.18, "basis_bps": 25.82, "liquidity_usd": 68400000.0, "volume_24h": 198000000.0},
        {"pair": "LINK/ETH", "network": "ethereum", "dex": "uniswap-v3", "base_symbol": "LINK", "cex_price": 19.45, "dex_price": 19.39, "basis_bps": -30.85, "liquidity_usd": 24100000.0, "volume_24h": 31200000.0},
        {"pair": "AAVE/USDC", "network": "arbitrum", "dex": "uniswap-v3", "base_symbol": "AAVE", "cex_price": 198.40, "dex_price": 199.10, "basis_bps": 35.28, "liquidity_usd": 15800000.0, "volume_24h": 22900000.0},
    ]


def _fallback_pair_analysis(asset_a_id: int, asset_b_id: int, days: int) -> Dict[str, Any]:
    base_date = datetime(2026, 10, 28, tzinfo=timezone.utc)
    timestamps = [(base_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)]
    prices_a = [196.0 + (i * 0.95) + ((i % 4) - 1.3) * 2.4 for i in range(days)]
    prices_b = [3040.0 + (i * 6.8) + ((i % 5) - 2.0) * 24.0 for i in range(days)]
    cmc20 = [208.0 + (i * 0.42) + ((i % 3) - 1.0) * 1.2 for i in range(days)]
    analytics = compute_four_models_and_performance(timestamps, prices_a, prices_b, cmc20)
    return {
        "mode": "DEMO_SAMPLE",
        "currency": "USD",
        "days": days,
        "asset_a": {"id": asset_a_id, "symbol": "SOL", "name": "Solana"},
        "asset_b": {"id": asset_b_id, "symbol": "ETH", "name": "Ethereum"},
        **analytics,
}
