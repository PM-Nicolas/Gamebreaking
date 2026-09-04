# Feature Engineering Report — LightGBM Intraday
**Datum:** 2026-04-17  
**Ausgangspunkt:** Run 16, Sharpe +0.019, 25 Features  
**Ziel:** Sharpe > 0.3, PF > 1.2, WR > 50%, Trades/Monat > 10

---

## Überblick: 3 Iterationen, alle schlechter als Baseline

| Run | Features | Sharpe | WR | PF | Trades/Mo |
|-----|---------|--------|-----|-----|----------|
| **16 (Baseline)** | 25 Original | **+0.019** | 48.7% | 1.005 | 6.2 |
| 17 (Iter 1) | +6 (Order-Flow, Vol-Regime, Price-Action) | -0.926 | 46.4% | 0.727 | 11.1 |
| 18 (Iter 2) | +4 (ER14, Overnight-Z, ohne Breakout/RV) | -1.224 | 37.8% | 0.535 | 4.3 |
| 19 (Iter 3) | +1 (nur ER14) | -0.811 | 43.8% | 0.624 | 3.4 |

**Ergebnis:** Code zurückgesetzt auf Run 16. Run 16 bleibt bestes Modell.

---

## Iteration 1 (Run 17): Order-Flow + Volatility-Regime + Price-Action

### Features hinzugefügt
| Feature | Berechnung | Zweck |
|---------|-----------|-------|
| `buy_pressure_5` | vol-gew. (close−low)/(high−low) letzte 5 Bars | Kaufdruck (Institutional Accumulation) |
| `vol_dir_5` | vol-gew. sign(close−open) letzte 5 Bars | Gerichtetes Volumen |
| `atr_regime` | ATR(14) / 60-Bar-Median-ATR | Volatilitäts-Regime (trending vs. ranging) |
| `range_vs_avg` | (H−L) / 20-Bar-Avg-(H−L) | Range-Kompression → Breakout-Setup |
| `breakout_20bar` | 1 wenn close > 20-Bar-High-1, −1 wenn < Low | Price-Action Breakout |
| `rv_ratio` | 5-Bar-Std(ret) / 20-Bar-Std(ret) | Volatilitäts-Beschleunigung |

### Ergebnis
- Sharpe -0.926, INTC: 68 Trades -$155, META: 35 Trades -$53
- **Hauptproblem: `breakout_20bar`** generiert LONG-Signale wenn Aktie gerade das 20-Bar-High durchbrochen hat → perfektes Breakout-Chasing
- INTC bricht oft aus, aber Breakouts versagen → hohe Trade-Anzahl, niedrige WR
- Modell lernte "breakout = traden", nicht "breakout = cautious"

### Lerneffekt
`breakout_20bar` ist als direktes ML-Feature gefährlich: LightGBM lernt "Breakout = Signal" aber ignoriert, dass Breakouts bei INTC oft umkehren. Bei zu wenig Daten pro Ticker kann LightGBM diese Fehlassoziation nicht korrigieren.

---

## Iteration 2 (Run 18): Efficiency Ratio + Overnight Gap Z-Score

### Features hinzugefügt (breakout_20bar + rv_ratio entfernt)
| Feature | Berechnung | Zweck |
|---------|-----------|-------|
| `efficiency_ratio_14` | \|net_move_14\| / Σ\|bar_moves_14\| | Trending (→1) vs. Choppy (→0) — INTC-Filter |
| `overnight_gap_zscore` | Z-Score(heute_gap vs. letzte 20 Tage) | Momentum nach starken Gaps |

### Ergebnis
- Sharpe -1.224, AMZN: 15 Trades -$38 (völlig neu), WR kollabiert auf 37.8%
- **Hauptproblem: `overnight_gap_zscore`** — AMZN hat häufige große Gaps (Quartalsergebnisse etc.), Z-Score hoch → LightGBM lernt "großer AMZN-Gap = Long" aber Gaps bei AMZN sind nach großen Moves oft Reversal-Setups
- AAPL: 13 Trades 31% WR -$15 (vorher 9 Trades 56% WR +$11)

### Lerneffekt
Ticker-spezifische Gap-Charakteristik (AMZN vs. MSFT vs. INTC) kann ein globales Feature wie `overnight_gap_zscore` nicht erfassen. AMZN's Gaps sind strukturell anders als AAPL's Gaps.

---

## Iteration 3 (Run 19): Nur efficiency_ratio_14

### Features hinzugefügt (nur ER14, alles andere raus)
| Feature | Berechnung | Zweck |
|---------|-----------|-------|
| `efficiency_ratio_14` | \|net_move_14\| / Σ\|bar_moves_14\| | Trending vs. Choppy |

### Ergebnis  
- Sharpe -0.811, TSLA: 21 Trades -$92 (vorher 2 Trades -$5.38)
- ER14 hat die Signalverteilung aller Tickers verschoben
- TSLA ist bei hohem ER14 manchmal trending (und macht große Moves) → viele Signale aber hohe Verluste
- INTC verbessert sich leicht (9 Trades +$11) — ER14 hilft bei INTC aber schadet TSLA

### Lerneffekt
Mit nur ~117 Trades über 19 Folds und 11 Tickers sind ~3-8 Trades pro Ticker pro Fold zu wenig, damit LightGBM zuverlässig lernen kann, wann ER14 hilft und wann nicht. Das Feature ist theoretisch korrekt, aber data-insufficient.

---

## Warum Feature Engineering hier scheitert

### Das Hauptproblem: zu wenige Trades pro Zelle
```
Datenmenge: ~117 Trades / 19 Folds / 11 Tickers ≈ 0.56 Trades/(Fold×Ticker)
```

LightGBM braucht mindestens 30-50 Samples pro Split-Bedingung für zuverlässige Decisions. Mit < 1 Trade pro Ticker pro Fold überfit das Modell sofort auf zufällige Muster.

Zum Vergleich:
- Run 16: 25 Features, aber Modell zeigt AMD (41 Trades, 61% WR) als dominanten Gewinner
- Das ist **1 Ticker** der das positive Sharpe trägt — statistisch nicht belastbar

### Was theoretisch wertvoll wäre (bei mehr Daten)
1. **`efficiency_ratio_14`** — sollte INTC (ER ≈ 0.2-0.3) von AMD (ER ≈ 0.5-0.7) trennen
2. **`buy_pressure_5`** — vol-gewichteter Kaufdruck ist ein robuster Order-Flow-Proxy
3. **`vol_dir_5`** — Directional Volume Imbalance ist in High-Frequency-Literatur belegt

### Was nie funktionieren wird (fundamental falsch für dieses Setup)
1. **`breakout_20bar`** — Breakout-Chasing ohne Volumen-Bestätigung → Reversal-Risiko
2. **`overnight_gap_zscore`** — Ticker-spezifische Semantik, global nicht lernbar
3. **Jedes Feature das TSLA und INTC ähnlich behandelt** — fundamental verschiedene Tickers

---

## Aktueller Best-Stand: Run 16

```
Features:     25 (Original-Set)
Sharpe:       +0.019
Win Rate:      48.7%
Profit Factor: 1.005
Trades:        117 (6.2/Monat)
```

### Hauptprobleme die Feature Engineering NICHT lösen kann
1. **INTC Cold-Start:** INTC bekommt 47 schlechte Trades bevor Cross-Fold-Block feuert. Das ist ein Feedback-Verzögerungs-Problem, kein Feature-Problem.
2. **AMD-Abhängigkeit:** +$88 von AMD trägt das gesamte positive Ergebnis. Das ist keine Diversifikation.
3. **Zu wenige Trades:** 6.2/Monat (Ziel: 10/Monat). Feature Engineering ändert das nicht.

---

## Was stattdessen helfen könnte

### Ansatz 1: INTC früher blocken (Cross-Fold WR 0.40 → 0.45)
- INTC kumulierte WR ≈ 0.33, also < 0.40 — aber Block feuert erst nach 3+ Trades
- Mit 0.45 würde INTC nach Fold 2-3 geblockt statt Fold 5-6
- Erwartetes Ergebnis: -$30 statt -$52, Sharpe ~0.1-0.2

### Ansatz 2: Mehr Daten (mehr Tickers oder längere History)
- Mit 20+ Tickers oder 3+ Jahren History hätte LightGBM genug Samples
- 500+ Trades / 19 Folds = >25 Trades/(Fold×Ticker) → Feature Engineering würde greifen
- Kostenlos: WMT, XOM, UNH, PLTR, NVDA bereits in live_intraday_trader.py

### Ansatz 3: Feature Engineering auf Daily-Features statt Intraday
- Die 50 Daily-Features (FEATURE_COLS aus analyst_ml.py) haben mehr Daten pro Ticker
- Täglich 1 Datenpunkt statt 26/Tag → weniger Rauschen
- sector_rel_21d ist bereits #8 im Feature Importance

### Ansatz 4: Separate Modelle pro Asset-Klasse
- AMD und NVDA (Semiconductors) haben andere Dynamik als TSLA (EV)
- Separate LightGBM-Modelle für Sectors würden mit weniger Tickers aber mehr Kontext arbeiten

---

*Feature Engineering Phase abgeschlossen. Bestes Modell: Run 16. Code auf Run 16 zurückgesetzt.*
