#!/usr/bin/env python3
"""
backtest_report.py  --  Performance-Report Generator
====================================================
Berechnet institutionelle Performance-Kennzahlen und erstellt
Charts + Export-Dateien für den Backtest.

Kennzahlen:
  · Sharpe Ratio       (annualisiert, Risk-Free = 5% US T-Bill)
  · Sortino Ratio      (nur negative Renditen im Nenner)
  · Max Drawdown       (Höchstes Peak-to-Trough)
  · Calmar Ratio       (Ann. Return / |Max Drawdown|)
  · Win Rate           (% profitable Trades)
  · Profit Factor      (Brutto-Gewinn / Brutto-Verlust)
  · CAGR               (Compound Annual Growth Rate)
  · Total Return       (Absolut in % und USD)
  · Avg Trade P&L      (Durchschnitt pro Trade)
  · Avg Holding Days   (Durchschnittliche Haltedauer)
  · Longest Drawdown   (Tage im Drawdown)

Outputs (in backtest_results/):
  · report.json            Alle Kennzahlen maschinenlesbar
  · report.txt             Lesbare Zusammenfassung
  · equity_curve.png       Equity-Chart mit Drawdown-Overlay
  · monthly_returns.png    Heatmap der monatlichen Returns
  · trades.csv             Alle geschlossenen Trades
  · trades_by_ticker.csv   Aggregiert nach Ticker
"""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

RESULTS_DIR   = Path("backtest_results")
RISK_FREE_PCT = 0.05    # 5% p.a. US T-Bill (annualisiert)
TRADING_DAYS  = 252     # Handelstage pro Jahr


class BacktestReporter:
    """Berechnet Performance-Kennzahlen und erstellt Ausgabe-Dateien."""

    def __init__(
        self,
        equity_log:      list[dict],
        monthly_log:     list[dict],
        closed_trades:   list,        # list[ClosedTrade]
        initial_capital: float,
        tickers:         list[str],
        start_date:      str,
        end_date:        str,
    ):
        self.equity_log      = equity_log
        self.monthly_log     = monthly_log
        self.closed_trades   = closed_trades
        self.initial_capital = initial_capital
        self.tickers         = tickers
        self.start_date      = start_date
        self.end_date        = end_date
        RESULTS_DIR.mkdir(exist_ok=True)

    def generate(self) -> dict:
        """
        Erstellt alle Outputs und gibt Performance-Zusammenfassung zurück.
        """
        if not self.equity_log:
            print("  [REPORT] Keine Equity-Daten vorhanden.")
            return {}

        equity_df  = pd.DataFrame(self.equity_log)
        trades_df  = self._trades_to_df()
        metrics    = self._compute_metrics(equity_df, trades_df)

        self._save_report_json(metrics)
        self._save_report_txt(metrics)
        self._save_trades_csv(trades_df)
        self._plot_equity_curve(equity_df, metrics)
        self._plot_monthly_heatmap()

        print(f"\n  [REPORT] Alle Dateien gespeichert in {RESULTS_DIR}/")
        return metrics

    # -- Kern-Berechnungen ------------------------------------------------------

    def _compute_metrics(
        self, equity_df: pd.DataFrame, trades_df: pd.DataFrame
    ) -> dict:
        """Berechnet alle Performance-Kennzahlen."""
        equity   = equity_df["equity"].values
        n_days   = len(equity)

        if n_days < 2:
            return {}

        # -- Renditen ----------------------------------------------------------
        daily_returns = np.diff(equity) / equity[:-1]   # Tägliche Log-artige Renditen
        n_years       = n_days / TRADING_DAYS

        total_return_pct = (equity[-1] / equity[0] - 1.0) * 100
        total_return_usd = equity[-1] - equity[0]
        cagr             = ((equity[-1] / equity[0]) ** (1.0 / max(n_years, 0.01)) - 1.0) * 100

        # -- Volatilität -------------------------------------------------------
        ann_vol    = float(np.std(daily_returns, ddof=1) * math.sqrt(TRADING_DAYS) * 100)
        rf_daily   = (1 + RISK_FREE_PCT) ** (1 / TRADING_DAYS) - 1

        # -- Sharpe Ratio ------------------------------------------------------
        excess_returns = daily_returns - rf_daily
        if np.std(excess_returns) > 0:
            sharpe = float(np.mean(excess_returns) / np.std(excess_returns) * math.sqrt(TRADING_DAYS))
        else:
            sharpe = 0.0

        # -- Sortino Ratio -----------------------------------------------------
        downside       = daily_returns[daily_returns < rf_daily] - rf_daily
        downside_std   = float(np.std(downside) * math.sqrt(TRADING_DAYS)) if len(downside) > 1 else 1e-9
        ann_ret_daily  = float(np.mean(daily_returns) * TRADING_DAYS)
        sortino        = (ann_ret_daily - RISK_FREE_PCT) / downside_std if downside_std > 1e-10 else 0.0

        # -- Max Drawdown ------------------------------------------------------
        peak         = np.maximum.accumulate(equity)
        drawdown_pct = (equity - peak) / peak * 100
        max_dd       = float(np.min(drawdown_pct))

        # Drawdown-Dauer (längster Zeitraum unter Peak)
        in_dd  = equity < peak
        dd_len = 0
        max_dd_len = 0
        for v in in_dd:
            dd_len = dd_len + 1 if v else 0
            max_dd_len = max(max_dd_len, dd_len)

        # -- Calmar Ratio ------------------------------------------------------
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

        # -- Trade-Statistiken --------------------------------------------------
        if trades_df.empty:
            win_rate    = 0.0
            profit_factor = 0.0
            avg_pnl     = 0.0
            avg_hold    = 0.0
            n_trades    = 0
            gross_profit = 0.0
            gross_loss  = 0.0
            best_trade  = 0.0
            worst_trade = 0.0
            avg_win     = 0.0
            avg_loss    = 0.0
        else:
            wins   = trades_df[trades_df["pnl_usd"] > 0]["pnl_usd"]
            losses = trades_df[trades_df["pnl_usd"] < 0]["pnl_usd"]

            n_trades     = len(trades_df)
            win_rate     = len(wins) / n_trades * 100 if n_trades > 0 else 0.0
            gross_profit = float(wins.sum()) if not wins.empty else 0.0
            gross_loss   = float(abs(losses.sum())) if not losses.empty else 0.0
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
            avg_pnl      = float(trades_df["pnl_usd"].mean())
            avg_hold     = float(trades_df["holding_days"].mean()) if "holding_days" in trades_df.columns else 0.0
            best_trade   = float(trades_df["pnl_usd"].max())
            worst_trade  = float(trades_df["pnl_usd"].min())
            avg_win      = float(wins.mean()) if not wins.empty else 0.0
            avg_loss     = float(losses.mean()) if not losses.empty else 0.0

        # -- Monatliche Statistiken --------------------------------------------
        if self.monthly_log:
            monthly_rets = [m["monthly_return"] for m in self.monthly_log]
            pos_months   = sum(1 for r in monthly_rets if r > 0)
            neg_months   = sum(1 for r in monthly_rets if r < 0)
            best_month   = max(monthly_rets)
            worst_month  = min(monthly_rets)
        else:
            pos_months = neg_months = 0
            best_month = worst_month = 0.0

        return {
            # -- Rendite -------------------------------------------------------
            "total_return_pct":   round(total_return_pct, 2),
            "total_return_usd":   round(total_return_usd, 2),
            "cagr_pct":           round(cagr, 2),
            "initial_capital":    self.initial_capital,
            "final_equity":       round(float(equity[-1]), 2),

            # -- Risiko-Kennzahlen ---------------------------------------------
            "sharpe_ratio":       round(sharpe, 3),
            "sortino_ratio":      round(sortino, 3),
            "max_drawdown_pct":   round(max_dd, 2),
            "calmar_ratio":       round(calmar, 3),
            "ann_volatility_pct": round(ann_vol, 2),
            "max_drawdown_days":  max_dd_len,

            # -- Trade-Statistiken ---------------------------------------------
            "n_trades":           n_trades,
            "win_rate_pct":       round(win_rate, 2),
            "profit_factor":      round(profit_factor, 3),
            "avg_pnl_usd":        round(avg_pnl, 2),
            "avg_hold_days":      round(avg_hold, 1),
            "gross_profit_usd":   round(gross_profit, 2),
            "gross_loss_usd":     round(gross_loss, 2),
            "best_trade_usd":     round(best_trade, 2),
            "worst_trade_usd":    round(worst_trade, 2),
            "avg_win_usd":        round(avg_win, 2),
            "avg_loss_usd":       round(avg_loss, 2),

            # -- Monatlich -----------------------------------------------------
            "positive_months":    pos_months,
            "negative_months":    neg_months,
            "best_month_pct":     round(best_month, 2),
            "worst_month_pct":    round(worst_month, 2),

            # -- Meta ----------------------------------------------------------
            "backtest_start":     self.start_date,
            "backtest_end":       self.end_date,
            "n_tickers":          len(self.tickers),
            "n_trading_days":     n_days,
            "generated_at":       datetime.now().isoformat()[:19],
        }

    # -- Output-Methoden --------------------------------------------------------

    def _save_report_json(self, metrics: dict) -> None:
        out = RESULTS_DIR / "report.json"
        out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> {out}")

    def _save_report_txt(self, metrics: dict) -> None:
        """Lesbare ASCII-Zusammenfassung."""
        lines = [
            "=" * 62,
            "  GAMEBREAKING -- BACKTESTING REPORT",
            f"  Zeitraum:  {metrics.get('backtest_start')} -> {metrics.get('backtest_end')}",
            f"  Ticker:    {metrics.get('n_tickers')} Symbole",
            f"  Kapital:   ${metrics.get('initial_capital'):>10,.0f} -> ${metrics.get('final_equity'):>10,.2f}",
            "=" * 62,
            "",
            "-- RENDITE ----------------------------------------------",
            f"  Total Return          {metrics.get('total_return_pct'):>+10.2f} %",
            f"  Total Return (USD)    ${metrics.get('total_return_usd'):>+10.2f}",
            f"  CAGR                  {metrics.get('cagr_pct'):>+10.2f} %",
            "",
            "-- RISIKO -----------------------------------------------",
            f"  Sharpe Ratio          {metrics.get('sharpe_ratio'):>10.3f}",
            f"  Sortino Ratio         {metrics.get('sortino_ratio'):>10.3f}",
            f"  Calmar Ratio          {metrics.get('calmar_ratio'):>10.3f}",
            f"  Max Drawdown          {metrics.get('max_drawdown_pct'):>10.2f} %",
            f"  Max Drawdown Dauer    {metrics.get('max_drawdown_days'):>10} Tage",
            f"  Ann. Volatilität      {metrics.get('ann_volatility_pct'):>10.2f} %",
            "",
            "-- TRADES -----------------------------------------------",
            f"  Anzahl Trades         {metrics.get('n_trades'):>10}",
            f"  Win Rate              {metrics.get('win_rate_pct'):>10.2f} %",
            f"  Profit Factor         {metrics.get('profit_factor'):>10.3f}",
            f"  Avg P&L/Trade         ${metrics.get('avg_pnl_usd'):>+9.2f}",
            f"  Avg Haltedauer        {metrics.get('avg_hold_days'):>10.1f} Tage",
            f"  Bester Trade          ${metrics.get('best_trade_usd'):>+9.2f}",
            f"  Schlechtester Trade   ${metrics.get('worst_trade_usd'):>+9.2f}",
            f"  Avg Gewinn            ${metrics.get('avg_win_usd'):>+9.2f}",
            f"  Avg Verlust           ${metrics.get('avg_loss_usd'):>+9.2f}",
            f"  Brutto Gewinn         ${metrics.get('gross_profit_usd'):>10.2f}",
            f"  Brutto Verlust        ${metrics.get('gross_loss_usd'):>10.2f}",
            "",
            "-- MONATE -----------------------------------------------",
            f"  Positive Monate       {metrics.get('positive_months'):>10}",
            f"  Negative Monate       {metrics.get('negative_months'):>10}",
            f"  Bester Monat          {metrics.get('best_month_pct'):>+10.2f} %",
            f"  Schlechtester Monat   {metrics.get('worst_month_pct'):>+10.2f} %",
            "",
            "=" * 62,
            f"  Generiert: {metrics.get('generated_at')}",
            "=" * 62,
        ]
        out = RESULTS_DIR / "report.txt"
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"  -> {out}")
        print()
        for line in lines:
            safe = line.encode("cp1252", errors="replace").decode("cp1252")
            print(f"  {safe}")

    def _save_trades_csv(self, trades_df: pd.DataFrame) -> None:
        """Speichert alle Trades + aggregierte Ticker-Stats."""
        if trades_df.empty:
            return

        out = RESULTS_DIR / "trades.csv"
        trades_df.to_csv(out, index=False)
        print(f"  -> {out}")

        # Aggregiert nach Ticker
        agg = trades_df.groupby("symbol").agg(
            n_trades    = ("pnl_usd", "count"),
            total_pnl   = ("pnl_usd", "sum"),
            avg_pnl     = ("pnl_usd", "mean"),
            win_rate    = ("outcome", lambda x: (x == "WIN").mean() * 100),
            best        = ("pnl_usd", "max"),
            worst       = ("pnl_usd", "min"),
            avg_hold    = ("holding_days", "mean"),
        ).round(2).sort_values("total_pnl", ascending=False)

        out2 = RESULTS_DIR / "trades_by_ticker.csv"
        agg.to_csv(out2)
        print(f"  -> {out2}")

    def _plot_equity_curve(self, equity_df: pd.DataFrame, metrics: dict) -> None:
        """Erstellt Equity-Curve + Drawdown-Chart als PNG."""
        try:
            import matplotlib
            matplotlib.use("Agg")   # Kein Display nötig
            import matplotlib.pyplot as plt
            import matplotlib.ticker as mticker

            equity = equity_df["equity"].values
            dates  = pd.to_datetime(equity_df["date"])

            # Drawdown-Serie
            peak     = np.maximum.accumulate(equity)
            drawdown = (equity - peak) / peak * 100

            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(14, 8),
                gridspec_kw={"height_ratios": [3, 1]},
                sharex=True,
            )
            fig.patch.set_facecolor("#0d0d0d")
            for ax in (ax1, ax2):
                ax.set_facecolor("#0d0d0d")
                ax.tick_params(colors="white")
                ax.spines["bottom"].set_color("#333")
                ax.spines["top"].set_color("#333")
                ax.spines["left"].set_color("#333")
                ax.spines["right"].set_color("#333")

            # -- Equity-Linie --------------------------------------------------
            ax1.plot(dates, equity, color="#00d4ff", linewidth=1.5, label="Portfolio")
            ax1.fill_between(dates, self.initial_capital, equity,
                             where=equity >= self.initial_capital,
                             alpha=0.15, color="#00d4ff")
            ax1.fill_between(dates, self.initial_capital, equity,
                             where=equity < self.initial_capital,
                             alpha=0.15, color="#ff4444")
            ax1.axhline(self.initial_capital, color="#888", linewidth=0.8, linestyle="--")

            # Key Metrics als Text
            ax1.set_title(
                f"Gamebreaking Backtest  |  CAGR: {metrics.get('cagr_pct', 0):+.1f}%  "
                f"Sharpe: {metrics.get('sharpe_ratio', 0):.2f}  "
                f"Max DD: {metrics.get('max_drawdown_pct', 0):.1f}%",
                color="white", fontsize=11, pad=10,
            )
            ax1.set_ylabel("Portfolio-Wert (USD)", color="white")
            ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
            ax1.legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor="white")
            ax1.grid(True, alpha=0.15, color="#444")

            # -- Drawdown ------------------------------------------------------
            ax2.fill_between(dates, drawdown, 0, color="#ff4444", alpha=0.7)
            ax2.plot(dates, drawdown, color="#ff2222", linewidth=0.8)
            ax2.set_ylabel("Drawdown %", color="white")
            ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
            ax2.grid(True, alpha=0.15, color="#444")

            plt.xlabel("Datum", color="white")
            plt.tight_layout()

            out = RESULTS_DIR / "equity_curve.png"
            plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
            plt.close(fig)
            print(f"  -> {out}")

        except ImportError:
            print("  [CHART] matplotlib nicht installiert -> pip install matplotlib")
        except Exception as exc:
            print(f"  [CHART] Equity-Curve Fehler: {exc}")

    def _plot_monthly_heatmap(self) -> None:
        """Erstellt Monatliche-Returns-Heatmap."""
        if not self.monthly_log:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            df = pd.DataFrame(self.monthly_log)
            df["year"]  = df["month"].str[:4].astype(int)
            df["month_num"] = df["month"].str[5:].astype(int)

            pivot = df.pivot(index="year", columns="month_num", values="monthly_return")
            pivot.columns = ["Jan","Feb","Mär","Apr","Mai","Jun",
                             "Jul","Aug","Sep","Okt","Nov","Dez"][:len(pivot.columns)]

            fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) * 0.5 + 1)))
            fig.patch.set_facecolor("#0d0d0d")
            ax.set_facecolor("#0d0d0d")

            vmax = max(5.0, float(pivot.abs().max().max()))

            im = ax.imshow(
                pivot.values, cmap="RdYlGn", aspect="auto",
                vmin=-vmax, vmax=vmax,
            )

            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns, color="white", fontsize=9)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index, color="white", fontsize=9)

            # Werte in Zellen schreiben
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    val = pivot.values[i, j]
                    if not np.isnan(val):
                        ax.text(
                            j, i, f"{val:+.1f}%",
                            ha="center", va="center",
                            fontsize=7.5,
                            color="black" if abs(val) < vmax * 0.6 else "white",
                        )

            cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
            cbar.ax.tick_params(labelcolor="white")

            ax.set_title("Monatliche Returns (%)", color="white", pad=10, fontsize=11)
            plt.tight_layout()

            out = RESULTS_DIR / "monthly_returns.png"
            plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
            plt.close(fig)
            print(f"  -> {out}")

        except ImportError:
            pass
        except Exception as exc:
            print(f"  [CHART] Heatmap Fehler: {exc}")

    # -- Hilfsmethoden ---------------------------------------------------------

    def _trades_to_df(self) -> pd.DataFrame:
        """Konvertiert ClosedTrade-Liste zu DataFrame."""
        if not self.closed_trades:
            return pd.DataFrame()
        rows = []
        for t in self.closed_trades:
            rows.append({
                "symbol":        t.symbol,
                "sec_type":      t.sec_type,
                "action":        t.action,
                "entry_price":   t.entry_price,
                "exit_price":    t.exit_price,
                "qty":           t.qty,
                "pnl_usd":       t.pnl_usd,
                "outcome":       t.outcome,
                "entry_date":    t.entry_date.strftime("%Y-%m-%d"),
                "exit_date":     t.exit_date.strftime("%Y-%m-%d"),
                "holding_days":  t.holding_days,
                "commission":    t.commission,
                "slippage_bps":  t.slippage_bps,
                "exit_reason":   t.exit_reason,
                "confidence":    t.confidence,
                "opportunity_score": t.opportunity_score,
                "gamechanger":   t.gamechanger,
            })
        return pd.DataFrame(rows)
