#!/usr/bin/env python3
"""
local_signals.py — Lokale Signal-Analyse ohne Claude API
=========================================================
Ersetzt opus_analyze() im PAPER_MODE. Keine API-Kosten.

Implementiert das gleiche 4-Säulen-Modell wie der Live-Modus,
aber rein regelbasiert mit Yahoo-Finance-Daten:

  Säule A — Quant (40%):
    · Volumen-Ratio:   today_vol / 20d_avg_vol   (4× = 100 Punkte)
    · Preis-Momentum:  % Change zum Vortag        (10% = 100 Punkte)

  Säule B — Technisch (30%):
    · RSI(14):  < 30 überverkauft → bullish | > 70 überkauft → bearish
    · EMA20 vs EMA50: Trend-Richtung
    · 52-Wochen-Position: nahe Tief = Erholung, nahe Hoch = vorsichtig

  Säule C — News-Proxy (30%):
    · Fest 50 (neutral) — kein Exa im Paper-Modus
    · Erhöht auf 65 wenn RSI < 30 (starker Erholungs-Kontext)

  Säule D — Market Context (15% Blend):
    · Fest 50 (neutral) im Paper-Modus

Output: identisches dict-Format wie opus_analyze() →
  build_signal() und write_target() können unverändert genutzt werden.
"""

import math
import time
from datetime import datetime

import market_data as md

try:
    from config import (
        CONFIDENCE_THRESH, GAMECHANGER_SCORE, AUTOPILOT_LIMIT_EUR,
        EUR_USD_FALLBACK, PENNYSTOCK_MIN_QTY,
    )
except ImportError:
    CONFIDENCE_THRESH    = 0.70
    GAMECHANGER_SCORE    = 60
    AUTOPILOT_LIMIT_EUR  = 150.0
    EUR_USD_FALLBACK     = 1.08
    PENNYSTOCK_MIN_QTY   = 50


# ── Technische Indikatoren ────────────────────────────────────────────────────
def _rsi(closes: list[float], period: int = 14) -> float:
    """RSI(period) aus Schlusskursen. Gibt 50 zurück bei zu wenig Daten."""
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag = sum(gains[-period:]) / period
    al = sum(losses[-period:]) / period
    if al == 0:
        return 100.0
    return round(100.0 - (100.0 / (1.0 + ag / al)), 1)


def _ema(prices: list[float], period: int) -> float | None:
    """EMA(period). Gibt None zurück bei zu wenig Daten."""
    if len(prices) < period:
        return None
    k   = 2.0 / (period + 1.0)
    ema = sum(prices[:period]) / period
    for p in prices[period:]:
        ema = p * k + ema * (1.0 - k)
    return ema


# ── Kern-Analyse ──────────────────────────────────────────────────────────────
def local_analyze(
    symbol:       str,
    sec_type:     str,
    price_usd:    float | None = None,
    eur_usd:      float        = EUR_USD_FALLBACK,
    weekend_mode: bool         = False,
) -> dict | None:
    """
    Lokale regelbasierte Analyse.
    Gibt dasselbe dict-Format zurück wie opus_analyze().
    Gibt None zurück wenn kein Preis verfügbar.
    """
    price = price_usd or md.get_price(symbol, sec_type)
    if not price or price <= 0:
        return None

    # ── Yahoo-Finance Historik laden ──────────────────────────────────────────
    closes: list[float]  = []
    volumes: list[float] = []

    df = md.get_historical(symbol, sec_type, period="3mo", interval="1d")
    if df is not None and len(df) >= 5:
        try:
            c_col = df["Close"]
            v_col = df["Volume"] if "Volume" in df.columns else None
            # Flatten falls noch MultiIndex
            if hasattr(c_col, "columns"):
                c_col = c_col.iloc[:, 0]
            closes = [float(x) for x in c_col.dropna().tolist()]
            if v_col is not None:
                if hasattr(v_col, "columns"):
                    v_col = v_col.iloc[:, 0]
                volumes = [float(x) for x in v_col.dropna().tolist()]
        except Exception:
            pass

    # ── Quant-Kennzahlen ──────────────────────────────────────────────────────
    vol_ratio        = 1.0
    price_change_pct = 0.0

    if volumes and len(volumes) >= 2:
        avg_vol   = sum(volumes[:-1]) / len(volumes[:-1])
        today_vol = volumes[-1]
        vol_ratio = today_vol / avg_vol if avg_vol > 0 else 1.0

    if closes and len(closes) >= 2:
        prev = closes[-2]
        price_change_pct = (price - prev) / prev * 100.0 if prev else 0.0

    # ── Säule A: Quant-Score ──────────────────────────────────────────────────
    vol_score = min(vol_ratio * 25.0, 100.0)          # 4× Volumen → 100
    mom_score = min(abs(price_change_pct) * 10.0, 100.0)  # 10% Move → 100
    quant_score = vol_score * 0.60 + mom_score * 0.40

    # ── Säule B: Technischer Score ────────────────────────────────────────────
    rsi   = _rsi(closes)
    ema20 = _ema(closes, 20)
    ema50 = _ema(closes, 50)

    # RSI-Beitrag: Überverkauft = bullisher Setup, Überkauft = bärisher Setup
    if rsi < 25:   rsi_score = 90
    elif rsi < 35: rsi_score = 70
    elif rsi < 45: rsi_score = 55
    elif rsi < 55: rsi_score = 50
    elif rsi < 65: rsi_score = 40
    elif rsi < 75: rsi_score = 30
    else:          rsi_score = 15

    # EMA-Trend
    if ema20 and ema50:
        ema_score = 70.0 if ema20 > ema50 else 30.0
    else:
        ema_score = 50.0

    # 52-Wochen-Position (aus verfügbaren Daten)
    pos_score = 50.0
    if closes:
        hi, lo = max(closes), min(closes)
        rng = hi - lo
        if rng > 0:
            pos_in_range = (price - lo) / rng
            # Nahe Tief = Erholungs-Potenzial, nahe Hoch = Vorsicht
            pos_score = 65.0 if pos_in_range < 0.15 else (35.0 if pos_in_range > 0.85 else 50.0)

    tech_score = rsi_score * 0.45 + ema_score * 0.35 + pos_score * 0.20

    # ── Säule C: News-Proxy ────────────────────────────────────────────────────
    # Im Paper-Modus kein Exa → neutral, außer bei klarem technischen Signal
    if rsi < 30:
        news_score = 65  # Stark überverkauft → bullisher Kontext
    elif rsi > 70:
        news_score = 35  # Überkauft → bearisher Kontext
    else:
        news_score = 50
    news_veto = False

    # ── Säule D: Market Context ────────────────────────────────────────────────
    market_score = 50.0  # Neutral im Paper-Modus

    # ── 4-Säulen-Konfidenz berechnen ──────────────────────────────────────────
    a = quant_score  / 100.0
    b = tech_score   / 100.0
    c = news_score   / 100.0
    d = market_score / 100.0
    base_conf  = a * 0.40 + b * 0.30 + c * 0.30
    confidence = round(base_conf * 0.85 + d * 0.15, 4)

    # ── Trade-Richtung ────────────────────────────────────────────────────────
    if rsi < 35 or (price_change_pct > 0.5 and rsi < 65):
        action    = "BUY"
        sentiment = "bullish"
    elif rsi > 65 or (price_change_pct < -0.5 and rsi > 45):
        action    = "SELL"
        sentiment = "bearish"
    else:
        action    = "BUY"   # default
        sentiment = "neutral"

    # ── Opportunity Score ──────────────────────────────────────────────────────
    opportunity_score = min(int(confidence * 100 + quant_score * 0.15), 100)

    # ── Mindest-Qty ────────────────────────────────────────────────────────────
    if sec_type == "CRYPTO":
        rec_qty: float | int = 0.0001 if symbol.upper() == "BTC" else 0.001
    elif price < 5.0:
        rec_qty = PENNYSTOCK_MIN_QTY
    else:
        rec_qty = 1

    position_size_eur = float(rec_qty) * price / eur_usd

    # ── Status bestimmen ───────────────────────────────────────────────────────
    gamechanger = (opportunity_score >= GAMECHANGER_SCORE and vol_ratio >= 3.0)
    if weekend_mode:
        status = "WATCHLIST"
    elif gamechanger and action != "HOLD":
        status = "GAMECHANGER"
    elif confidence >= CONFIDENCE_THRESH:
        status = "EXECUTE" if position_size_eur <= AUTOPILOT_LIMIT_EUR else "PENDING_APPROVAL"
    else:
        status = "WATCHLIST"

    # ── Target-Preis (einfache ATR-Schätzung: 2% vom aktuellen Preis) ─────────
    atr_est      = price * 0.02
    target_price = round(price + atr_est if action == "BUY" else price - atr_est, 6)

    if ema20 and ema50:
        ema_label = "Bullish" if ema20 > ema50 else "Bearish"
    elif ema20:
        ema_label = "EMA20only"
    else:
        ema_label = "N/A"

    reasoning = (
        f"[LOCAL] RSI={rsi:.0f}  VolRatio={vol_ratio:.1f}x  "
        f"Move={price_change_pct:+.1f}%  "
        f"EMA={ema_label}  "
        f"Conf={confidence:.0%}"
    )

    return {
        "symbol":                symbol,
        "sec_type":              sec_type,
        "action":                action,
        "sentiment":             sentiment,
        "volume_spike_expected": vol_ratio >= 2.0,
        "fundamental_quality":   "unknown",
        "gamechanger":           gamechanger,
        "gamechanger_reason":    f"Vol {vol_ratio:.1f}× + Score {opportunity_score}" if gamechanger else "",
        "opportunity_score":     opportunity_score,
        "confidence":            confidence,
        "quant_pillar_score":    round(quant_score, 1),
        "tech_pillar_score":     round(tech_score, 1),
        "news_pillar_score":     float(news_score),
        "news_veto":             news_veto,
        "reasoning":             reasoning,
        "catalysts":             [f"Vol-Spike {vol_ratio:.1f}×"] if vol_ratio >= 2 else [],
        "recommended_qty":       rec_qty,
        "target_price":          target_price,
        "estimated_price_usd":   round(price, 6),
        "position_size_eur":     round(position_size_eur, 2),
        "risk_level":            "HIGH" if quant_score > 70 else ("MEDIUM" if quant_score > 40 else "LOW"),
        "status":                status,
        # Extra-Felder für Dashboard / Logging
        "_vol_ratio":            round(vol_ratio, 2),
        "_rsi":                  rsi,
        "_price_change_pct":     round(price_change_pct, 2),
        "_source":               "LOCAL_SIGNALS",
    }
