#!/usr/bin/env python3
"""
backtest_broker.py  —  Simulierter Broker für Backtesting
==========================================================
Realistische Order-Ausführung ohne Midpoint-Fill-Annahmen.

Kommissions-Modell (IBKR Fixed Pricing):
  · $0.005 pro Aktie, Minimum $1.00 pro Trade
  · Entspricht IBKR Fixed-Tarif für US-Aktien

Slippage-Modell (3 Komponenten):
  · Basis-Slippage:    3 Bps (0.03%) — Market-Impact bei normaler Größe
  · Spread-Kosten:     1 Bps (0.01%) — halber Bid/Ask-Spread
  · Volumen-Impact:    Wenn Order > 0.5% des Tages-Volumens -> +5 Bps/0.5%
    (Große Orders bewegen den Markt stärker — realistisch für Pennystocks)

Maximale Slippage wird auf 50 Bps gedeckelt (außer bei sehr illiquiden Titeln).
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# ── Datenklassen ───────────────────────────────────────────────────────────────

@dataclass
class Position:
    symbol:         str
    sec_type:       str
    qty:            float
    avg_cost:       float       # Durchschnittlicher Einstandspreis
    entry_date:     datetime
    signal_id:      str  = ""
    target_price:   float = 0.0
    stop_loss:      float = 0.0  # 0 = kein Stop-Loss


@dataclass
class Fill:
    fill_id:       str
    symbol:        str
    action:        str           # BUY | SELL
    qty:           float
    fill_price:    float
    commission:    float
    slippage_bps:  float         # Tatsächliche Slippage in Basispunkten
    timestamp:     datetime
    market_price:  float         # Referenz-Preis (Close) vor Slippage


@dataclass
class ClosedTrade:
    symbol:        str
    sec_type:      str
    action:        str           # Einstieg: BUY | SELL
    entry_price:   float
    exit_price:    float
    qty:           float
    pnl_usd:       float
    outcome:       str           # WIN | LOSS | FLAT
    entry_date:    datetime
    exit_date:     datetime
    holding_days:  int
    commission:    float
    slippage_bps:  float
    exit_reason:   str           # SIGNAL | STOP_LOSS | TAKE_PROFIT | MAX_HOLD | MONTH_END
    signal_id:     str
    # Felder für review_intelligence.py
    confidence:      float = 0.0
    opportunity_score: int = 0
    sentiment:       str  = "neutral"
    risk_level:      str  = "MEDIUM"
    gamechanger:     bool = False
    reasoning:       str  = ""
    catalysts:       list = field(default_factory=list)

    def to_review_dict(self) -> dict:
        """
        Konvertiert zu dem Format das review_intelligence.py erwartet.
        Felder: symbol, action, price, result.pnl_delta, result.outcome,
                opportunity_score, confidence, reasoning, catalysts,
                news_context, social_context, sentiment, risk_level,
                gamechanger, momentum_triggered, timestamp, ai_model, reviewed
        """
        return {
            "trade_id":          f"bt_{self.signal_id}",
            "timestamp":         self.entry_date.isoformat(),
            "symbol":            self.symbol,
            "sec_type":          self.sec_type,
            "action":            self.action,
            "price":             round(self.entry_price, 4),
            "qty":               self.qty,
            "result": {
                "pnl_delta":     round(self.pnl_usd, 4),
                "outcome":       self.outcome,
                "exit_price":    round(self.exit_price, 4),
                "holding_days":  self.holding_days,
                "exit_reason":   self.exit_reason,
            },
            "opportunity_score":  self.opportunity_score,
            "confidence":         round(self.confidence, 4),
            "reasoning":          self.reasoning or f"[Backtest] {self.symbol} {self.action}",
            "catalysts":          self.catalysts or [],
            "news_context":       f"[Backtest] Historische Daten — kein Live-News-Kontext",
            "social_context": {
                "hype_score":     50,
                "viral":          False,
                "sources":        [],
                "mentions_preview": "[Backtest]",
            },
            "sentiment":          self.sentiment,
            "risk_level":         self.risk_level,
            "gamechanger":        self.gamechanger,
            "momentum_triggered": False,
            "ai_model":           "local_backtest",
            "reviewed":           False,
        }


# ── Broker ─────────────────────────────────────────────────────────────────────

class BacktestBroker:
    """
    Simuliert IBKR-Orderausführung mit realistischen Kosten.

    Hält Portfolio-State (Cash + Positionen) und einen vollständigen
    Trade-Log für Performance-Analyse und review_intelligence.py.
    """

    # Kommissions-Parameter
    COMMISSION_PER_SHARE = 0.005
    MIN_COMMISSION       = 1.00

    # Slippage-Parameter
    BASE_SLIPPAGE_BPS    = 3.0    # Basis-Market-Impact
    SPREAD_COST_BPS      = 1.0    # Halber Bid/Ask-Spread
    VOLUME_IMPACT_THRESH = 0.005  # 0.5% des Tages-Volumens triggert extra Slippage
    VOLUME_IMPACT_RATE   = 10.0   # Bps pro 1% Volumen-Anteil über Threshold
    MAX_SLIPPAGE_BPS     = 50.0   # Deckel für normale Aktien

    def __init__(self, initial_cash: float = 10_000.0):
        self.cash:           float                      = initial_cash
        self.initial_cash:   float                      = initial_cash
        self.positions:      dict[str, Position]        = {}
        self.fills:          list[Fill]                 = []
        self.closed_trades:  list[ClosedTrade]          = []
        self._pending_meta:  dict[str, dict]            = {}  # signal_id -> metadata

    # ── Öffentliche API ────────────────────────────────────────────────────────

    def register_signal_meta(self, signal_id: str, meta: dict) -> None:
        """
        Speichert Signal-Metadaten für spätere Trade-Aufzeichnung.
        Muss vor place_order aufgerufen werden.
        """
        self._pending_meta[signal_id] = meta

    def place_order(
        self,
        symbol:       str,
        action:       str,         # BUY | SELL
        qty:          float,
        bar_close:    float,       # Referenz-Schlusskurs (vor Slippage)
        daily_volume: float,       # Tages-Volumen (für Volumen-Impact-Berechnung)
        sec_type:     str   = "STK",
        signal_id:    str   = "",
        timestamp:    Optional[datetime] = None,
        target_price: float = 0.0,
        stop_loss:    float = 0.0,
    ) -> Optional[Fill]:
        """
        Führt eine Market-Order aus (simuliert als MOC-Fill mit Slippage).

        Returns:
            Fill-Objekt oder None wenn nicht genug Kapital vorhanden.
        """
        if qty <= 0 or bar_close <= 0:
            return None

        ts         = timestamp or datetime.utcnow()
        slippage   = self._compute_slippage_bps(action, qty, bar_close, daily_volume)
        fill_price = self._apply_slippage(action, bar_close, slippage)
        commission = self._compute_commission(qty, fill_price)

        # Cash-Check bei Kauf
        if action == "BUY":
            total_cost = qty * fill_price + commission
            if total_cost > self.cash:
                # Reduziere Qty auf verfügbares Kapital
                affordable_qty = int((self.cash - commission) / fill_price)
                if affordable_qty <= 0:
                    return None
                qty        = affordable_qty
                fill_price = self._apply_slippage(action, bar_close, slippage)
                commission = self._compute_commission(qty, fill_price)

        fill = Fill(
            fill_id      = str(uuid.uuid4())[:8],
            symbol       = symbol,
            action       = action,
            qty          = qty,
            fill_price   = fill_price,
            commission   = commission,
            slippage_bps = slippage,
            timestamp    = ts,
            market_price = bar_close,
        )
        self._apply_fill(fill, sec_type, signal_id, target_price, stop_loss)
        return fill

    def check_stops_and_targets(
        self,
        current_prices: dict[str, float],
        daily_volumes:  dict[str, float],
        timestamp:      Optional[datetime] = None,
    ) -> list[ClosedTrade]:
        """
        Prüft alle offenen Positionen auf Stop-Loss und Take-Profit.
        Schließt betroffene Positionen sofort.
        """
        closed = []
        for symbol in list(self.positions.keys()):
            pos   = self.positions[symbol]
            price = current_prices.get(symbol, 0.0)
            vol   = daily_volumes.get(symbol, 100_000)
            if price <= 0:
                continue

            reason = None
            if pos.stop_loss > 0 and price <= pos.stop_loss:
                reason = "STOP_LOSS"
            elif pos.target_price > 0 and price >= pos.target_price:
                reason = "TAKE_PROFIT"

            if reason:
                trade = self._close_position_internal(symbol, price, vol, timestamp, reason)
                if trade:
                    closed.append(trade)
        return closed

    def close_position(
        self,
        symbol:       str,
        bar_close:    float,
        daily_volume: float,
        timestamp:    Optional[datetime] = None,
        reason:       str = "SIGNAL",
    ) -> Optional[ClosedTrade]:
        """Schließt eine einzelne Position."""
        return self._close_position_internal(symbol, bar_close, daily_volume, timestamp, reason)

    def close_all_positions(
        self,
        price_lookup:  dict[str, float],
        volume_lookup: dict[str, float],
        timestamp:     Optional[datetime] = None,
        reason:        str = "MONTH_END",
    ) -> list[ClosedTrade]:
        """Schließt alle offenen Positionen (Monatsende-Cleanup)."""
        closed = []
        for symbol in list(self.positions.keys()):
            price = price_lookup.get(symbol, 0.0)
            vol   = volume_lookup.get(symbol, 100_000)
            if price > 0:
                trade = self._close_position_internal(symbol, price, vol, timestamp, reason)
                if trade:
                    closed.append(trade)
        return closed

    def close_old_positions(
        self,
        max_hold_days:  int,
        current_date:   datetime,
        price_lookup:   dict[str, float],
        volume_lookup:  dict[str, float],
    ) -> list[ClosedTrade]:
        """Schließt Positionen die länger als max_hold_days gehalten werden."""
        closed = []
        for symbol in list(self.positions.keys()):
            pos  = self.positions[symbol]
            held = (current_date.date() - pos.entry_date.date()).days
            if held >= max_hold_days:
                price = price_lookup.get(symbol, 0.0)
                vol   = volume_lookup.get(symbol, 100_000)
                if price > 0:
                    trade = self._close_position_internal(
                        symbol, price, vol, current_date, "MAX_HOLD"
                    )
                    if trade:
                        closed.append(trade)
        return closed

    def get_equity(self, current_prices: dict[str, float]) -> float:
        """Gesamtkapital: Cash + Marktwert aller offenen Positionen."""
        pos_value = sum(
            pos.qty * current_prices.get(symbol, pos.avg_cost)
            for symbol, pos in self.positions.items()
        )
        return self.cash + pos_value

    def get_position(self, symbol: str) -> Optional[Position]:
        return self.positions.get(symbol)

    def has_position(self, symbol: str) -> bool:
        return symbol in self.positions

    def get_open_count(self) -> int:
        return len(self.positions)

    def get_trade_log(self) -> list[dict]:
        """Alle abgeschlossenen Trades als list[dict] für review_intelligence.py."""
        return [t.to_review_dict() for t in self.closed_trades]

    # ── Interne Berechnungen ───────────────────────────────────────────────────

    def _compute_slippage_bps(
        self, action: str, qty: float, price: float, daily_volume: float
    ) -> float:
        """Berechnet realistische Slippage in Basispunkten."""
        bps = self.BASE_SLIPPAGE_BPS + self.SPREAD_COST_BPS

        # Volumen-Impact: Große Orders im Verhältnis zum Tagesvolumen
        if daily_volume > 0:
            order_value     = qty * price
            daily_turnover  = daily_volume * price
            order_fraction  = order_value / (daily_turnover + 1e-9)

            if order_fraction > self.VOLUME_IMPACT_THRESH:
                excess = (order_fraction - self.VOLUME_IMPACT_THRESH) * 100
                bps   += excess * self.VOLUME_IMPACT_RATE

        return min(bps, self.MAX_SLIPPAGE_BPS)

    def _apply_slippage(self, action: str, market_price: float, slippage_bps: float) -> float:
        """Berechnet Fill-Preis: Käufer zahlen mehr, Verkäufer bekommen weniger."""
        adjustment = market_price * slippage_bps / 10_000
        if action == "BUY":
            return market_price + adjustment
        else:
            return market_price - adjustment

    def _compute_commission(self, qty: float, fill_price: float) -> float:
        """IBKR Fixed: $0.005/Aktie, mind. $1.00."""
        return max(self.MIN_COMMISSION, qty * self.COMMISSION_PER_SHARE)

    def _apply_fill(
        self,
        fill:        Fill,
        sec_type:    str,
        signal_id:   str,
        target_price: float,
        stop_loss:   float,
    ) -> None:
        """Aktualisiert Cash und Positionen nach Fill-Ausführung."""
        if fill.action == "BUY":
            self.cash -= (fill.qty * fill.fill_price + fill.commission)
            if fill.symbol in self.positions:
                # Position aufstocken -> Durchschnittskurs anpassen
                pos       = self.positions[fill.symbol]
                total_qty = pos.qty + fill.qty
                pos.avg_cost = (
                    pos.avg_cost * pos.qty + fill.fill_price * fill.qty
                ) / total_qty
                pos.qty = total_qty
            else:
                self.positions[fill.symbol] = Position(
                    symbol       = fill.symbol,
                    sec_type     = sec_type,
                    qty          = fill.qty,
                    avg_cost     = fill.fill_price,
                    entry_date   = fill.timestamp,
                    signal_id    = signal_id,
                    target_price = target_price,
                    stop_loss    = stop_loss,
                )
        else:  # SELL
            self.cash += (fill.qty * fill.fill_price - fill.commission)
            if fill.symbol in self.positions:
                pos = self.positions[fill.symbol]
                if fill.qty >= pos.qty:
                    del self.positions[fill.symbol]
                else:
                    pos.qty -= fill.qty

        self.fills.append(fill)

    def _close_position_internal(
        self,
        symbol:    str,
        bar_close: float,
        volume:    float,
        timestamp: Optional[datetime],
        reason:    str,
    ) -> Optional[ClosedTrade]:
        """Interne Methode: Schließt eine Position und erstellt Trade-Record."""
        if symbol not in self.positions:
            return None

        pos  = self.positions[symbol]
        ts   = timestamp or datetime.utcnow()
        meta = self._pending_meta.get(pos.signal_id, {})

        # SELL-Fill ausführen
        slippage   = self._compute_slippage_bps("SELL", pos.qty, bar_close, volume)
        fill_price = self._apply_slippage("SELL", bar_close, slippage)
        commission = self._compute_commission(pos.qty, fill_price)

        # P&L berechnen (inkl. Einstiegs- + Ausstiegs-Kommission)
        gross_pnl = (fill_price - pos.avg_cost) * pos.qty
        # Einstiegs-Kommission ist bereits aus dem Cash abgezogen
        exit_comm = commission
        pnl       = gross_pnl - exit_comm

        outcome = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "FLAT")

        # Cash aktualisieren
        self.cash += (pos.qty * fill_price - commission)

        trade = ClosedTrade(
            symbol         = symbol,
            sec_type       = pos.sec_type,
            action         = "BUY",   # Wir handeln aktuell nur Long
            entry_price    = pos.avg_cost,
            exit_price     = fill_price,
            qty            = pos.qty,
            pnl_usd        = round(pnl, 4),
            outcome        = outcome,
            entry_date     = pos.entry_date,
            exit_date      = ts,
            holding_days   = (ts.date() - pos.entry_date.date()).days,
            commission     = exit_comm,
            slippage_bps   = slippage,
            exit_reason    = reason,
            signal_id      = pos.signal_id,
            confidence     = meta.get("confidence", 0.0),
            opportunity_score = meta.get("opportunity_score", 0),
            sentiment      = meta.get("sentiment", "neutral"),
            risk_level     = meta.get("risk_level", "MEDIUM"),
            gamechanger    = meta.get("gamechanger", False),
            reasoning      = meta.get("reasoning", ""),
            catalysts      = meta.get("catalysts", []),
        )
        self.closed_trades.append(trade)
        del self.positions[symbol]
        return trade
