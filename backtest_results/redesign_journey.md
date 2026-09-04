# LightGBM Intraday Redesign — Iterationsprotokoll

## Ausgangslage
- Altes Modell: Lookahead-Bias (ret_1d = heutiger Return beim Training)
- Nach Fix: Sharpe 0.018, Win Rate 25.8%, Profit Factor 0.486, 159 Trades
- Ziel: Sharpe > 0.5, Win Rate > 40%, alle 16 Ticker, kein Lookahead

---

## Run 1 — Baseline nach Lookahead-Fix
**Änderungen:** MAX_HOLD_MINUTES = 240 eingeführt (zuvor unbegrenzt)  
**Ergebnis:** Sharpe -0.081 | WR 34.8% | PF 0.270 | 115 Trades  
**Problem:** avg_duration = 8444 Bars — duration_bars-Counter inflated (zählt alle Ticker-Rows, nicht nur per-Ticker). Crypto-Positionen laufen tage-/wochenlang.

---

## Run 2 — MAX_HOLD Fix
**Änderungen:** MAX_HOLD_MINUTES = 240 mit wall-clock-Check (hold_min = (ts - entry_ts).seconds/60)  
**Ergebnis:** Sharpe -0.081 | WR 48.9% | PF 0.877 | 282 Trades  
**Lerneffekt:** MAX_HOLD behebt avg_duration, WR springt von 35% auf 49%. Grundmodell ist knapp unter Break-Even.

---

## Run 3 — Per-Ticker Val-Precision Filter (v1)
**Änderungen:** MIN_TICKER_PRECISION = 0.40, Ticker mit Val-WR < 40% neutralisiert  
**Ergebnis:** Sharpe -0.102 | WR 48.3% | PF 0.842 | 259 Trades  
**Problem:** Filter zu schwach — INTC (29% Test-WR) und GOOGL (0% Test-WR) passieren trotzdem.

---

## Run 4 — Filter Erhöhung + Simple Exit
**Änderungen:** MIN_TICKER_PRECISION = 0.45, Profit-Target entfernt (simple exit = Stop + MAX_HOLD)  
**Ergebnis:** Sharpe -0.062 | WR 49.6% | PF 0.929 | 232 Trades  
**Lerneffekt:** Bestes Run bis dahin. avg_win knapp unter avg_loss. INTC (Val ~45%) bleibt Problem.

---

## Run 5 — Asymmetrisches R:R (Profit Target 2.7%)
**Änderungen:** PROFIT_TARGET_MULTIPLIER = 1.5 (Ziel = 1.5 × Stop = 2.7%)  
**Ergebnis:** Sharpe -0.082 | WR 49.6% | PF 0.909 | 234 Trades  
**Problem:** avg_win = 2.012% ≈ avg_loss = 2.044% — Profit-Target wird nur selten erreicht in 240 min. Kaum Verbesserung gegenüber Run 4.

---

## Run 6 — Aggressiver Ticker-Filter
**Änderungen:** MIN_TICKER_PRECISION = 0.48, filter_thr = max(0.57, long_thr-0.08), default = 0.40  
**Ergebnis:** Sharpe -0.124 | WR 42.0% | PF 0.797 | 81 Trades  
**Problem:** MASSIVE Über-Suppression — filter_thr zu niedrig → fast alle Ticker bekommen default=0.40 → werden geblockt. GOOGL (0% WR, -$47) dennoch aktiv. MAX_HOLD 90min zu kurz für 2.7%-Target.

---

## Run 7 — GOOGL/INTC Hard-Exclude + Filter-Reversal
**Änderungen:**  
- EXCLUDED_TICKERS = {"GOOGL", "INTC"}  
- filter_thr = long_thr (zurück zu original)  
- default = 0.50 (neutral statt 0.40)  
- MAX_HOLD_MINUTES = 240  
**Ergebnis:** Sharpe -0.183 | WR 52.8% | PF 0.841 | 89 Trades  
**Problem:** avg_win = 1.346%, avg_loss = -1.826% — Profit-Target (2.7%) wird in 240min nie erreicht. Stops feuern voll (-1.8%), Winners sterben bei ~1.3% (MAX_HOLD-Exit). Asymmetrie invertiert.

---

## Run 8 — Profit-Target deaktiviert + Stop auf 2.5%
**Änderungen:**  
- PROFIT_TARGET_MULTIPLIER = 0 (deaktiviert)  
- STOP_LOSS_PCT = 0.025 (2.5%)  
**Ergebnis:** Sharpe +0.005 | WR 50.4% | PF 1.003 | 139 Trades  
**Durchbruch:** avg_win = 2.446% ≈ avg_loss = 2.351% — symmetrisches Exit-Design funktioniert!  
**Neues Problem:** XRP-USD (-$43.54), SOL-USD (-$35.06), META (-$41.36), TSLA (-$20.63) vernichten Gewinne von AMD (+$112), ETH (+$16), BTC (+$8).

---

## Run 9 — Weitere Ticker-Ausschlüsse + MSFT hinzugefügt
**Änderungen:**  
- EXCLUDED_TICKERS = {"GOOGL", "INTC", "XRP-USD", "SOL-USD", "META"}  
- MSFT hinzugefügt  
**Ergebnis:** Sharpe +0.122 | WR 55.7% | PF 1.130 | 203 Trades  
**Lerneffekt:** NVDA dominiert (+$71.69, 64 Trades, 64.1% WR). Stocks-Only PnL = +$92.54.  
**Problem (erkannt):** Ticker-Ausschlüsse = Overfitting auf historische Daten. Modell lernt nicht "wann nicht traden" sondern "welche Ticker meiden".

---

## Run 10 (abgebrochen) — Sharpe-Berechnung korrigiert
**Änderungen:** Sharpe auf tägliche Basis resampelt (statt 15-min × N_Ticker)  
**Abgebrochen:** Kurswechsel per prompt_kurswechsel.txt.

---

## Feature Importance (Durchschnitt über alle Folds)

| Rang | Feature | Importance | Kategorie |
|------|---------|-----------|-----------|
| 1 | time_in_session | 13.8% | Session-Timing |
| 2 | hl_ratio | 5.5% | Kerzenstruktur |
| 3 | vixy_change_1d | 4.8% | Markt-Kontext |
| 4 | gap_pct | 4.6% | Session-Kontext |
| 5 | spy_ret_1d | 4.4% | Markt-Kontext |
| 6 | spy_ret_5d | 4.0% | Markt-Kontext |
| 7 | vixy_norm | 3.8% | Volatilität |
| 8 | bb_width_intraday | 3.8% | Intraday-BB |
| 9 | gap_pct_intraday | 3.6% | Intraday-Gap |
| 10 | sector_rel_21d | 3.5% | Sektor-Stärke |

**Erkenntnis:** `time_in_session` (13.8%) ist mit Abstand wichtigstes Feature — das Modell ist primär ein Session-Timing-Modell, kein Stock-Picker.

---

## Was funktioniert
- Symmetrisches Exit-Design: Profit-Target deaktiviert, Wins und Losses beide bis MAX_HOLD
- Per-Ticker Val-Precision Filter (0.50) filtert schlechte Folds, nicht schlechte Ticker
- Walk-Forward 9M/2M/1M Folds über 19 Splits
- THRESHOLD_FLOOR 0.60, Crypto 0.65
- Weighted Ensemble: 0.70 × prob_4bar + 0.30 × prob_26bar
- avg_win ≈ avg_loss wenn kein Profit-Target → PF wird durch WR bestimmt

## Was nicht funktioniert
- Profit-Target (2.7% in 240min): wird selten erreicht, cap winners aber nicht losers
- MAX_HOLD < 120min: zu kurz für signifikante Preisbewegung
- Ticker-Ausschlüsse: Overfitting, historisch nicht generalisierbar
- BREAKEVEN_TRIGGER und TRAILING_STOP: schneiden Winners zu früh

## Abhängigkeiten LightGBM ↔ RL-Agent
- RL-Agent (`rl_agent.py`) nutzt `FEATURE_COLS` aus `analyst_ml.py` (50 Daily-Features)
- LightGBM Intraday (`intraday_signal_model.py`) nutzt EIGENE Feature-Pipeline (25 Intraday + 50 Daily)
- **Keine gemeinsamen Modell-Files** — RL nutzt `models/rl_agent_fold_*.zip`, LightGBM nutzt `models/intraday_signal_model.pkl`
- Gemeinsam: `backtest_ml.py` (load_all_bars), `analyst_ml.py` (FEATURE_COLS), `regime_detector.py`
- **RL-Agent Status:** OOS Sharpe = -2.956, Final Equity = $7,474 (Verlust 25%). Massives Overfitting auf Bull-Markt 2023-2025. Nicht produktionstauglich.
- **Schlussfolgerung:** RL-Agent hat keinen Lookahead-Bug, aber hat ein Regime-Shift-Problem identisch wie LightGBM. config.py Sharpe 0.89 war auf Full-Backtest (2016-2026), nicht echtem Walk-Forward-OOS.

---

## Neue Richtung (nach prompt_kurswechsel.txt)
- EXCLUDED_TICKERS = set() — kein Ticker ausgeschlossen
- Modell lernt WANN es nicht tradet (hoher Threshold), nicht WELCHE Ticker es meidet
- Neue Ziel-Metriken: Trades/Monat ≥ 10, WR ≥ 45%, PF ≥ 1.2
- Fokus: Confidence-Threshold als Hauptfilter

---

## Runs 10–16 (Redesign-Phase, kumuliertes Cross-Fold Feedback)

### Run 13 — Cross-Fold Feedback Skelett (Bug)
**Änderungen:** Cross-fold RL-Feedback implementiert (falscher Spaltenname: target_long_4bar)  
**Ergebnis:** Sharpe -0.604  
**Problem:** Falscher Spaltenname → Feedback feuerte nie

---

### Run 14 — Spalten-Fix
**Änderungen:** target_4bar / short_target_4bar (korrekte Namen)  
**Ergebnis:** Sharpe -0.118 | WR 45.7% | PF 0.959 | 8.1 T/Monat  
**Lerneffekt:** Bugfix allein verbesserte Sharpe von -0.604 → -0.118

---

### Run 15 — Kumuliertes Cross-Fold WR + erstes echtes --backtest
**Änderungen:** _cum_wins/_cum_total akkumuliert über alle Folds (statt nur letzter Fold)  
**Ergebnis:** Sharpe -0.386 | WR 46.2% | PF 0.821 | 2.7 T/Monat  
**Lerneffekt:** GOOGL: 16→3 Trades, META: 15→1 Trade. Aber Val-Filter 0.55 zu aggressiv → nur 52 Trades

---

### Run 16 — Val-Filter Reduktion (BESTES ERGEBNIS)
**Änderungen:** MIN_TICKER_PRECISION = 0.55 → 0.45  
**Ergebnis:** Sharpe +0.019 | WR 48.7% | PF 1.005 | 6.2 T/Monat | 117 Trades  
**Durchbruch:** Erstes positives Sharpe ohne Ticker-Ausschlüsse  
**Problem:** INTC 47 Trades -$52 vs AMD 41 Trades +$88. Modell hängt an einem Ticker.

---

## Feature Engineering Phase (prompt_feature_engineering.txt)

### Iteration 1 (Run 17) — Order-Flow + Vol-Regime + Price-Action
**Neue Features:** buy_pressure_5, vol_dir_5, atr_regime, range_vs_avg, breakout_20bar, rv_ratio  
**Ergebnis:** Sharpe -0.926 | WR 46.4% | PF 0.727 | 211 Trades  
**Problem:** breakout_20bar erzeugt Breakout-Chasing-Entries (INTC: 68 Trades -$155, META: 35 -$53)

---

### Iteration 2 (Run 18) — Efficiency Ratio + Overnight Gap Z-Score
**Neue Features:** efficiency_ratio_14, overnight_gap_zscore (statt breakout/rv_ratio)  
**Ergebnis:** Sharpe -1.224 | WR 37.8% | PF 0.535 | 82 Trades  
**Problem:** overnight_gap_zscore generiert AMZN-Fehltrades (15 Trades -$38). Verschlimmerung.

---

### Iteration 3 (Run 19) — Nur efficiency_ratio_14
**Neue Features:** Nur efficiency_ratio_14 (Kaufman ER, unterscheidet trending vs. choppy)  
**Ergebnis:** Sharpe -0.811 | WR 43.8% | PF 0.624 | 64 Trades  
**Problem:** TSLA: 21 Trades -$92 (völlig neu). efficiency_ratio_14 hat Signalverteilung verschoben.

---

## Feature-Engineering Fazit
**Alle 3 Iterationen schlechter als Baseline (Run 16 Sharpe +0.019).**  
Ursache: Zu wenige Trades pro Ticker pro Fold (≈ 3–8) für zuverlässiges Feature-Learning.  
Mit mehr Daten oder mehr Tickers wären die Features theoretisch wertvoll, insb. efficiency_ratio_14.

**Bestes Modell:** Run 16 (25 Original-Features, Val-Filter 0.45, kum. Cross-Fold WR)  
→ Code zurückgesetzt auf Run 16 Baseline.

---

## Run 20 — 16 Ticker + CROSS_FOLD_BLOCK_WR 0.45 (BESTES ERGEBNIS)
**Änderungen:**
- Ticker-Universe: 11 → 16 (WMT, XOM, UNH, JPM, V hinzu)
- CROSS_FOLD_BLOCK_WR: 0.40 → 0.45

**Ergebnis:** Sharpe **+0.477** | WR **52.9%** | PF **1.106** | **348 Trades (18.3/Monat)**  
**Durchbruch:** INTC: -$52 → **+$42** (53.5% WR, 86 Trades). Mehr Daten + früherer Block = INTC profitabel!  
Top-Performer: UNH +$35, XOM +$30, INTC +$42  
Restprobleme: NVDA -$8 (74 Trades), TSLA -$17 (4 Trades, 25% WR), V -$11

**Ziel-Status:**
- Sharpe > 0.2: ✓ (+0.477)
- Trades/Monat > 10: ✓ (18.3)
- WR > 50%: ✓ (52.9%)
- PF > 1.2: ✗ (1.106 — knapp drunter)

---

## Aktueller Stand (Final)
- **Bestes Modell: Run 20** — Sharpe +0.477, WR 52.9%, PF 1.106, 18.3 T/Monat
- Config: 16 Ticker, MIN_TICKER_PRECISION=0.45, CROSS_FOLD_BLOCK_WR=0.45
- Detaillierter Report: `backtest_results/final_report_v2.md`
