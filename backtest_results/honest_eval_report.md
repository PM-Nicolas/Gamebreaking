# Honest Evaluation — Daily-Layer vs. S&P 500

Stand: 2026-09-02 · Harness: `honest_eval.py` · Daten: yfinance Tagesbars bis 2026-09-01

## Kurzfassung

1. **Kein Timing-Modell schlaegt SPY Buy&Hold risikoadjustiert ueber 2010–2026.** Mit Kosten hat SPY B&H Sharpe 0.77, QQQ B&H 0.87. Alle Trend-/Vol-Regeln liegen darunter (0.65–0.76). Sie kaufen ausschliesslich einen kleineren Drawdown (-19 % bis -26 % statt -34 %), bezahlt mit 3–6 Prozentpunkten CAGR.
2. **Ab 2016 sieht Trendfolge besser aus als sie ist.** 2016–2026 liegt QQQ SMA200 bei Sharpe 0.84 ueber QQQ B&H (0.83), mit MaxDD -23 % statt -35 %. 2010–2015 (Whipsaw 2010, 2011, 2015/16) dreht das Bild um. Nur die volle Periode ist belastbar.
3. **Der scheinbare Gewinner "SPY SMA200 monatlich, ±2 % Band" (Sharpe 0.87 ab 2016) ist ein Parameter-Artefakt.** Band 1 % / 3 % / 5 % liefern 0.76 / 0.61 / 0.56. Nicht produktionsfaehig.
4. **Die 2022-Anomalie der SMA200-Regel ist echt, kein Bug.** 15 Crossings in 2022; die Crossing-Tage selbst sind die grossen Bewegungen (Einstieg nach +2.5 % / +3.2 %, Ausstieg nach -2 %-Tagen). Mit Ausfuehrung am Signal-Close (unrealistisch) waeren die investierten Tage +5.9 % statt -15.4 %. Hysterese (±2 %) reduziert die Crossings 2022 von 15 auf 3.
5. **Ausfuehrung Next-Open statt Next-Close aendert nichts Systematisches** (±0.5 pp CAGR, Sharpe ±0.02).
7. **Stress-Test (1000 Bootstrap- + 1000 Shuffle-Historien):** QQQ B&H schlaegt SPY in 92–100 % der Welten (Beta, robust). QQQ SMA200 schlaegt SPY auf Sharpe in 87 % der Regime-Permutationen und senkt P(MaxDD < -30 %) von 95 % auf 17 % — aber nur, solange Baermaerkte laenger als ein Quartal dauern: im 63-Tage-Block-Bootstrap, der lange Trends zerhackt, ist es ein Muenzwurf (45 %). SPY-basierte Trendregeln verlieren gegen SPY in 86–100 % der Welten. Band 2 % vs. plain SMA200: innerhalb des Rauschens (Band robuster gegen Kosten, plain robuster gegen Regime-Reihenfolge).
6. **Der RL-Daily-Agent bleibt abgeschaltet.** Referenzkurve: CAGR 12.9 %, 2025 -6.5 %, 2026 -6.3 %, OOS-Fold 2026 Sharpe -2.96. Zusaetzlich: `live_rl_trader.py` bucht Paper-Orders nie ins Portfolio (loggt nur den Fill).

## Ergebnisse (mit Kosten: 4 bps Slippage + $0.005/Aktie, 1 Tag Lag, Cash zu T-Bill)

### 2016-01 bis 2026-09 (10.7 Jahre)

| Strategie | CAGR % | Sharpe | MaxDD % | 2022 | 2025 | 2026 YTD | vs SPY (pp) |
|---|---|---|---|---|---|---|---|
| SPY Buy&Hold (Benchmark) | 15.1 | 0.76 | -33.7 | -18.6 | 18.0 | 12.1 | 0.0 |
| QQQ Buy&Hold | 20.0 | 0.83 | -35.1 | -33.2 | 21.0 | 15.7 | +4.8 |
| QQQ SMA200 | 16.1 | 0.84 | -23.0 | -19.1 | 15.1 | 11.6 | +1.0 |
| **QQQ SMA200 ±2 % Band** | 15.9 | 0.83 | -21.7 | -10.3 | 11.2 | 6.5 | +0.8 |
| QQQ VolTarget 20 % max 2x | 17.6 | 0.81 | -21.8 | -14.8 | 18.8 | 11.9 | +2.4 |
| TQQQ wenn QQQ > SMA200 | 35.0 | 0.81 | -59.7 | -50.4 | 29.9 | 20.6 | +19.9 |
| SPY SMA200 | 11.1 | 0.76 | -22.4 | -17.6 | 10.3 | 8.2 | -4.0 |
| SPY SMA200 ±2 % Band | 11.4 | 0.76 | -18.2 | -15.3 | 12.7 | 4.2 | -3.7 |
| SPY SMA200 monatlich ±2 % | 13.2 | 0.87 | -19.3 | -11.3 | 12.2 | 12.0 | -1.9 |
| RL Daily Agent (Referenz, bis 2026-03) | 12.9 | 0.73 | -18.5 | -7.2 | -6.5 | -6.3 | -1.0 |
| Dual Momentum GEM | 8.6 | 0.46 | -33.5 | -17.6 | 14.4 | 11.1 | -6.5 |
| Sektor-Momentum Top3 (gated) | 5.3 | 0.29 | -25.8 | -15.1 | -0.1 | -8.1 | -9.8 |

### 2010-01 bis 2026-09 (16.7 Jahre, zusaetzliche OOS-Jahre 2010–2015)

| Strategie | CAGR % | Sharpe | MaxDD % | vs SPY (pp) |
|---|---|---|---|---|
| SPY Buy&Hold | 14.1 | 0.77 | -33.7 | 0.0 |
| QQQ Buy&Hold | 18.8 | 0.87 | -35.1 | +4.7 |
| QQQ SMA200 | 12.7 | 0.73 | -25.6 | -1.4 |
| QQQ SMA200 ±2 % Band | 12.8 | 0.74 | -25.2 | -1.3 |
| QQQ VolTarget 20 % max 2x | 14.1 | 0.69 | -37.3 | 0.0 |
| SPY SMA200 | 8.8 | 0.65 | -22.4 | -5.3 |
| SPY SMA200 ±2 % Band | 10.2 | 0.74 | -18.4 | -3.9 |
| SPY SMA200 monatlich ±2 % | 11.1 | 0.76 | -19.2 | -3.0 |
| TQQQ wenn QQQ > SMA200 | 21.6 | 0.62 | -74.5 | +7.5 |

Jahre, in denen Trendfolge auf QQQ gegen B&H verlor: 2010 (-4 vs +18), 2011 (-6 vs +4), 2015 (-1 vs +9), 2016 (-10 vs +7), 2019 (+17 vs +39), 2025 (+11 vs +21), 2026 (+6 vs +16). Gewonnen: 2018, 2020, 2022.

Vol-Targeting 2x auf QQQ: MaxDD -37 % vom Hoch 2015-07 bis 2016-07, weil der 20-Tage-Vol-Schaetzer bei einem Schock zu spaet reagiert und der Hebel den ersten Schlag verdoppelt. Ohne Margin-Faehigkeit nicht sinnvoll.

### Sensitivitaet (2016–2026, Sharpe)

| Parameter | SPY | QQQ |
|---|---|---|
| SMA 100 / 150 / 200 / 250 | 0.88 / 0.93 / 0.76 / 0.66 | 0.68 / 0.84 / 0.84 / 0.79 |
| SMA200 Band 1 / 2 / 3 / 5 % | 0.77 / 0.76 / 0.74 / 0.66 | 0.89 / 0.83 / 0.87 / 0.75 |
| SMA200 monatlich Band 1 / 2 / 3 / 5 % | 0.76 / 0.87 / 0.61 / 0.56 | 0.76 / 0.69 / 0.76 / 0.86 |
| VolTarget 15 / 20 / 25 % (max 2x) | 0.59 / 0.66 / 0.68 | 0.80 / 0.81 / 0.82 |

Die Spannweite innerhalb einer Regelfamilie (0.56–0.93) ist groesser als der Abstand zur Benchmark. Ein einzelner Parametersatz ist damit nicht vom Zufall unterscheidbar.

## Was ehrlich moeglich ist

| Ziel | Realistisch? | Weg |
|---|---|---|
| S&P 500 CAGR schlagen | Ja, +4–5 pp | QQQ statt SPY halten (Tech-Beta, kein Skill; 2022 -33 %) |
| S&P schlagen bei ~1/3 weniger Drawdown | Nur seit 2016, nicht ueber 2010+ | QQQ SMA200 (±2 % Band) |
| 20 % p.a. ohne Drawdown > 25 % | Nein, in keinem getesteten Setup | — |
| 31 % p.a. | Nein | Nur TQQQ-Rotation (35 %) bei -60 % MaxDD |

## Entscheidung Daily-Layer (umgesetzt 2026-09-02)

- `config.py`: `ML_VERSION = "core"`, `CORE_STRATEGY = "qqq_sma200_band2"`, Budget $5 000 im gemeinsamen Paper-Portfolio, Hebel gekappt bei 1.0.
- `live_core_trader.py` (neu): importiert die Signal-Funktionen direkt aus `honest_eval.py`, handelt hoechstens einmal pro abgeschlossener Tagesbar, laesst die laufende Session-Bar weg, bucht Orders ueber `paper_broker.execute_order`. Trades in `logs/core_trades.csv`, Equity in `logs/core_equity.csv`, Zustand in `logs/core_trader_state.json`.
- `gamebreaking.py start` startet den Core-Trader statt `live_rl_trader.py`, Re-Training entfaellt.
- Wahl der Strategie: Hysterese-Variante wegen 1/3 weniger Trades (17 % vs 40 % Umsatz/Monat) und 2022 -10 % statt -19 %, bei praktisch gleichem CAGR/Sharpe. Der Preis: 2025/2026 bleibt sie hinter QQQ B&H zurueck (+11 / +6 vs +21 / +16). Wer nur den Index schlagen will und -35 % aushaelt, setzt `CORE_STRATEGY = "qqq_buy_hold"`.
- Erster Paper-Trade: 2026-09-02, BUY 7 QQQ @ 709.56 (Signal 2026-09-01, QQQ 8 % ueber SMA200).

## Nebenbefunde

- `paper_broker.get_equity()` / `get_summary()` rechneten Equity = Cash + unrealisierter P&L (ohne Einstandswert der Positionen). Jede investierte Position erschien als Verlust; `executor_stocks.py` nutzt diesen Wert fuer die Positionsgroesse. Behoben (Equity = Cash + Marktwert).
- `live_rl_trader._order_paper()` bucht nichts ins Paper-Portfolio. Der RL-Paper-Lauf seit 2026-03-29 hat also nie Positionen gehalten; `paper_portfolio.json` enthaelt nur Executor-Trades.
- RL-Modelle (`rl_agent.simulate_fold`, `hybrid_strategy.RLPredictor`) laden `VecNormalize` nicht, obwohl mit `norm_obs` trainiert wurde. Wahrscheinliche Ursache des OOS-Kollapses; nicht behoben, da der Pfad stillgelegt ist.

## Stress-Test (adversarial), 2010-01-01 bis 2026-09-02

Harness: `stress_test.py`, n = 1000 Szenarien je Zufallsmodus, Bewertung gegen SPY Buy&Hold in derselben synthetischen Welt. Rohdaten: `backtest_results/stress_test.json`.

### Block-Bootstrap (mittlere Blocklaenge 63 Tage)

| Strategie | CAGR p5 / Median / p95 | Sharpe p5 / Median / p95 | MaxDD p5 / Median | P(CAGR > SPY) | P(Sharpe > SPY) | P(MaxDD < -30 %) | P(MaxDD < -50 %) |
|---|---|---|---|---|---|---|---|
| SPY Buy&Hold | 9.0 / 14.8 / 20.5 | 0.48 / 0.77 / 1.11 | -43.8 / -33.7 | 0% | 0% | 68% | 1% |
| QQQ Buy&Hold | 13.1 / 20.8 / 28.1 | 0.61 / 0.93 / 1.25 | -44.8 / -31.5 | 99% | 92% | 57% | 2% |
| QQQ SMA200 | 6.4 / 14.0 / 22.6 | 0.37 / 0.77 / 1.16 | -43.6 / -30.2 | 42% | 45% | 51% | 1% |
| QQQ SMA200 band2% | 6.4 / 14.2 / 22.8 | 0.37 / 0.77 / 1.17 | -44.0 / -30.0 | 44% | 46% | 50% | 1% |
| QQQ VolTarget20 max2x | 6.0 / 15.0 / 25.1 | 0.33 / 0.72 / 1.12 | -49.3 / -34.2 | 55% | 37% | 74% | 5% |
| SPY SMA200 band2% | 4.3 / 10.0 / 16.4 | 0.27 / 0.65 / 1.04 | -38.8 / -25.8 | 1% | 14% | 28% | 1% |
| SPY SMA200 monthly band2% | 3.9 / 10.2 / 16.9 | 0.23 / 0.63 / 1.05 | -45.2 / -31.2 | 0% | 8% | 54% | 2% |

### Regime-Shuffle (252-Tage-Bloecke permutiert)

| Strategie | CAGR p5 / Median / p95 | Sharpe p5 / Median / p95 | MaxDD p5 / Median | P(CAGR > SPY) | P(Sharpe > SPY) | P(MaxDD < -30 %) | P(MaxDD < -50 %) |
|---|---|---|---|---|---|---|---|
| SPY Buy&Hold | 13.7 / 14.7 / 16.3 | 0.72 / 0.78 / 0.86 | -37.2 / -33.7 | 0% | 0% | 95% | 0% |
| QQQ Buy&Hold | 18.9 / 20.5 / 23.9 | 0.87 / 0.92 / 1.09 | -41.7 / -35.1 | 100% | 100% | 94% | 0% |
| QQQ SMA200 | 13.1 / 15.3 / 18.0 | 0.73 / 0.85 / 0.97 | -32.9 / -26.1 | 70% | 87% | 17% | 0% |
| QQQ SMA200 band2% | 12.3 / 14.7 / 17.5 | 0.69 / 0.82 / 0.95 | -37.1 / -25.6 | 49% | 67% | 24% | 0% |
| QQQ VolTarget20 max2x | 13.4 / 16.4 / 19.5 | 0.65 / 0.79 / 0.92 | -42.2 / -29.2 | 86% | 52% | 46% | 1% |
| SPY SMA200 band2% | 8.1 / 10.1 / 11.9 | 0.55 / 0.69 / 0.82 | -32.3 / -22.8 | 0% | 8% | 8% | 0% |
| SPY SMA200 monthly band2% | 8.0 / 10.1 / 12.4 | 0.49 / 0.63 / 0.82 | -36.2 / -33.6 | 0% | 6% | 68% | 0% |

### Kosten-Schocks auf der echten Historie (CAGR % / Sharpe)

| Strategie | base 4bps lag1 | slip 10bps | slip 25bps | slip 50bps | lag 2 | lag 3 | slip 25bps + lag 2 |
|---|---|---|---|---|---|---|---|
| SPY Buy&Hold | 14.1 / 0.77 | 14.1 / 0.77 | 14.1 / 0.77 | 14.1 / 0.77 | 14.1 / 0.77 | 14.1 / 0.77 | 14.1 / 0.77 |
| QQQ Buy&Hold | 18.8 / 0.87 | 18.8 / 0.87 | 18.8 / 0.87 | 18.8 / 0.87 | 18.8 / 0.87 | 18.8 / 0.87 | 18.8 / 0.87 |
| QQQ SMA200 | 12.7 / 0.73 | 12.2 / 0.71 | 11.2 / 0.65 | 9.5 / 0.55 | 13.1 / 0.75 | 12.4 / 0.70 | 11.6 / 0.67 |
| QQQ SMA200 band2% | 12.8 / 0.74 | 12.7 / 0.73 | 12.3 / 0.71 | 11.7 / 0.68 | 11.5 / 0.66 | 11.6 / 0.66 | 10.9 / 0.63 |
| QQQ VolTarget20 max2x | 14.1 / 0.69 | 13.0 / 0.64 | 10.3 / 0.52 | 5.8 / 0.31 | 14.3 / 0.69 | 14.5 / 0.69 | 10.5 / 0.52 |
| SPY SMA200 band2% | 10.2 / 0.74 | 10.1 / 0.73 | 9.8 / 0.71 | 9.4 / 0.68 | 8.6 / 0.61 | 9.4 / 0.66 | 8.2 / 0.58 |
| SPY SMA200 monthly band2% | 11.1 / 0.76 | 11.0 / 0.76 | 10.8 / 0.75 | 10.6 / 0.73 | 10.6 / 0.73 | 10.8 / 0.74 | 10.4 / 0.71 |

## Reproduktion

```
python honest_eval.py --start 2016-01-01 --sensitivity
python honest_eval.py --start 2010-01-01 --sensitivity
python honest_eval.py --start 2016-01-01 --exec open      # Ausfuehrung Next-Open
python live_core_trader.py --once                          # ein Core-Zyklus
python live_core_trader.py --status
python stress_test.py --n 1000                             # Stress-Test (~10 min)
```

Ergebnisdateien: `backtest_results/honest_eval_{2010,2016}[_open].json` und `_equity.csv`.
