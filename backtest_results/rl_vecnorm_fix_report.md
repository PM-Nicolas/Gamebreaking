# RL-Daily-Agent: VecNormalize-Fix und ehrliche Fold-Bewertung (2026-09-03)

## 1. Befund

Der RL-Daily-Agent (PPO, Walk-Forward) war am 2026-09-02 stillgelegt worden, weil er
out-of-sample kollabierte (Fold 2026: Val-Sharpe +1.5, OOS-Sharpe -2.96). Ursache
gefunden: Das Training lief mit `VecNormalize(norm_obs=True)`, d. h. das Netz sah
standardisierte Observations. Alle Inferenzpfade (`rl_agent.simulate_fold`,
`hybrid_strategy.RLPredictor`, `live_rl_trader`) gaben dem Modell dagegen **rohe**
Observations. Auf Zufalls-Inputs aendert die Normalisierung 20-70 % der Aktionen —
der Bug war material, nicht kosmetisch.

Nebenbefund: Der Regime-HMM wurde bisher auf der gesamten Historie inkl. Testzeitraum
gefittet (Lookahead). Bei Einzel-Fold-Laeufen (`--folds`) wird jetzt nur mit Daten vor
Test-Start gefittet.

## 2. Aenderungen

| Datei | Aenderung |
|---|---|
| `rl_agent.py` | `RLPolicy` (Modell + `models/rl_vecnorm_fold_N.pkl`, strict), `simulate_fold` normalisiert + zeichnet Tagesgewichte auf, CLI `--folds N` / `--simulate-only`, Regime-Fit ohne Lookahead bei `--folds`, Teil-Laeufe ueberschreiben `rl_report.json` nicht mehr |
| `hybrid_strategy.py`, `live_rl_trader.py` | laden ueber `RLPolicy` |
| `honest_eval.py` | `simulate(..., hold_nan=True)`: NaN-Zielgewicht = Position halten (Default unveraendert, Regression geprueft) |
| `rl_honest_eval.py` (neu) | OOS-Gewichte eines Folds durch das Kosten-Harness: Lag 0/1/2, 4 bps + Kommission, Benchmarks SPY B&H, **Universum-EW B&H**, Core; Kosten-Schocks; Block-Bootstrap |
| `models/archive/20260328_pre_vecnorm_fix/` | alte Modelle (42-Feature-Layout, mit heutigem Code nicht simulierbar) |

## 3. Fold 7 (Train 2022-2024, Test 2025) — neu trainiert

Setup: Ticker AAPL NVDA AMD TSLA QQQ SPY + SH SQQQ (auto), 50 Features, obs_dim 442,
5 Seeds x 500k Steps (CPU, 73 min). Val-Sharpe der Seeds: 1.53 / -0.56 / 0.52 / **1.59** / -1.24
(bester Seed nach In-Sample-Validation gewaehlt, OOS nie zur Auswahl benutzt).

### Ergebnis 2025 (identische Kosten fuer alle Zeilen)

| Strategie | Return | Sharpe | MaxDD | Beta vs SPY |
|---|---:|---:|---:|---:|
| RL Env-Sim (Close-Fill, ohne Lag) | +36.0 % | 1.60 | -15.4 % | 0.51 |
| RL Harness Lag 0 | +37.6 % | 1.70 | -15.0 % | 0.52 |
| **RL Harness Lag 1 (Referenz)** | **+45.8 %** | **2.19** | **-12.0 %** | 0.38 |
| RL Harness Lag 2 | +31.3 % | 1.52 | -12.2 % | 0.39 |
| SPY Buy&Hold | +17.7 % | 0.75 | -18.3 % | 1.00 |
| Universum EW Buy&Hold (6 Namen) | +32.2 % | 0.91 | -29.3 % | 1.54 |
| QQQ SMA200 band2 % (Core) | +11.0 % | 0.51 | -13.0 % | 0.42 |
| QQQ Buy&Hold | +20.9 % | 0.76 | -22.7 % | 1.20 |

Harness Lag 1: 148 Aktionstage von 250, Turnover 32x Equity, Kosten $389 (3.9 % des Kapitals).
Harness Lag 0 reproduziert die Env-Simulation (Korrelation der Tagesrenditen 0.997) —
der Adapter ist treu.

### Kosten-Schocks (Harness, Sharpe-Differenz zu SPY / Universum-EW)

| Szenario | Return | Sharpe | vs SPY | vs Universum |
|---|---:|---:|---:|---:|
| Basis 4 bps, Lag 1 | +45.8 % | 2.19 | +1.44 | +1.28 |
| Slippage 10 bps | +41.4 % | 2.00 | +1.25 | +1.09 |
| Slippage 25 bps | +36.0 % | 1.75 | +1.00 | +0.84 |
| Slippage 50 bps | +26.4 % | 1.28 | +0.53 | +0.37 |
| Lag 2 | +31.3 % | 1.52 | +0.77 | +0.61 |
| Lag 3 | +26.0 % | 1.18 | +0.43 | +0.27 |
| 25 bps + Lag 2 | +22.6 % | 1.09 | +0.34 | +0.18 |

### Bootstrap (stationaerer Block-Bootstrap, 21-Tage-Bloecke, n=2000)

| Vergleich | Sharpe-Diff beobachtet | 90 %-Intervall | P(RL besser) |
|---|---:|---:|---:|
| vs SPY B&H | +1.44 | [-0.27, +3.03] | 92 % |
| vs Universum-EW B&H | +1.28 | [-0.11, +2.74] | 94 % |

P(Sharpe_RL > 0) = 98 %.

### Verdikt Fold 7: bestanden (alle 6 Checks)

Sharpe > max(SPY, Universum) bei Lag 0, 1 und 2; robust gegen 25 bps; Bootstrap-P > 80 %
gegen beide Benchmarks.

## 4. Was das Ergebnis NICHT beweist (ehrliche Einordnung)

1. **Ein Fold, ein Jahr.** 2025 war ein Jahr mit einem scharfen Einbruch (April) und
   starker Erholung. Der Vorteil des Agenten gegenueber dem Universum-B&H liegt fast
   vollstaendig in der **Drawdown-Vermeidung** (-12 % statt -29 %), nicht in Titelauswahl.
   Das 90 %-Intervall der Sharpe-Differenz schliesst 0 knapp ein.
2. **Ausfuehrungstag entscheidet ueber +10 Prozentpunkte.** Lag 1 (+45.8 %) ist besser
   als Lag 0 (+37.6 %) und Lag 2 (+31.3 %). Das ist Pfadzufall, kein Feature. Ehrlicher
   Erwartungswert 2025: ~30-38 % Return, Sharpe ~1.5-1.7.
3. **Universum heute gewaehlt** (liquide Tech-Namen, die 2022-2025 gut liefen) — daher
   ist der Universum-EW-Benchmark Pflicht und SPY allein nicht aussagekraeftig.
4. **Seed-Streuung** (-1.24 bis +1.59 Val-Sharpe): Das Training ist instabil; nur 2 von
   5 Seeds sind brauchbar. Ob der Val-beste Seed auch OOS der beste ist, wurde nicht
   geprueft (nur er wird gespeichert).
5. **Hebel/Shorts:** Brutto-Exposure im Mittel 1.15x (max 1.69x), Shorts an vielen Tagen
   (u. a. SH short = gehebelt long). Live braucht das Margin und Leihbarkeit.
6. Weiterhin nicht geprueft: Verhalten 2022 (Baerenmarkt) und 2020 — dafuer sind Folds
   4 und 5 noetig.

## 5. Fold 8 (Train 2023-2025, Test 2026-01-02 .. 2026-09-02) — neu trainiert

5 Seeds x 500k (73 min). Val-Sharpe der Seeds: 2.403 / 1.96 / 1.58 / **3.17** / 0.63.
OOS-Fenster nur 168 Handelstage.

| Strategie | Return | Sharpe | MaxDD | Beta vs SPY |
|---|---:|---:|---:|---:|
| RL Env-Sim | +18.2 % | 1.36 | -8.0 % | 0.36 |
| RL Harness Lag 0 | +18.3 % | 1.43 | -7.4 % | 0.32 |
| **RL Harness Lag 1 (Referenz)** | **+19.3 %** | **1.57** | **-6.9 %** | 0.34 |
| RL Harness Lag 2 | +15.8 % | 1.22 | -7.7 % | 0.41 |
| SPY Buy&Hold | +12.1 % | 1.08 | -8.9 % | 1.00 |
| Universum EW Buy&Hold (6 Namen) | +22.8 % | 1.20 | -12.0 % | 1.61 |
| QQQ SMA200 band2 % (Core) | +5.9 % | 0.36 | -10.9 % | 1.25 |
| QQQ Buy&Hold | +15.3 % | 0.97 | -11.4 % | 1.42 |

95 Aktionstage von 168, Turnover 21x, Kosten $246 (2.5 %).

| Szenario | Return | Sharpe | vs SPY | vs Universum |
|---|---:|---:|---:|---:|
| Basis 4 bps, Lag 1 | +19.3 % | 1.57 | +0.49 | +0.37 |
| Slippage 10 bps | +17.6 % | 1.43 | +0.35 | +0.23 |
| Slippage 25 bps | +14.5 % | 1.15 | +0.07 | -0.05 |
| Slippage 50 bps | +7.1 % | 0.51 | -0.57 | -0.69 |
| Lag 2 | +15.8 % | 1.22 | +0.14 | +0.02 |
| Lag 3 | +20.1 % | 1.62 | +0.54 | +0.42 |

Bootstrap (167 Tage): vs SPY +0.49 [-0.91, +2.04], P = 73 %; vs Universum +0.37 [-0.90, +1.62], P = 70 %.

### Verdikt Fold 8: NICHT bestanden (3 von 6 Checks)

Sharpe liegt bei Lag 0/1/2 ueber beiden Benchmarks, aber: bei 25 bps Slippage ist der
Vorsprung gegenueber dem Universum weg (-0.05), und die Bootstrap-Wahrscheinlichkeiten
(70-73 %) liegen unter der 80-%-Schwelle. Bei 8 Monaten Daten ist das erwartbar — das
Fenster ist zu kurz, um einen Sharpe-Vorsprung von +0.4 statistisch zu belegen. Positiv:
MaxDD -7 % bei Beta 0.34, d. h. der Agent liefert Ueberrendite mit einem Drittel des
Marktrisikos, konsistent mit Fold 7 (Drawdown-Kontrolle als Kern der Edge).

## 6. Gesamtbild und Empfehlung

| | Fold 7 (2025) | Fold 8 (2026 YTD) |
|---|---|---|
| Sharpe RL (Lag 1) / SPY / Universum | 2.19 / 0.75 / 0.91 | 1.57 / 1.08 / 1.20 |
| MaxDD RL / Universum | -12 % / -29 % | -7 % / -12 % |
| Beta RL | 0.38 | 0.34 |
| P(RL > Universum), Bootstrap | 94 % | 70 % |
| Verdikt | bestanden | nicht bestanden (kurzes Fenster, Kosten-Sensitivitaet) |

Zwei von zwei Folds schlagen beide Benchmarks bei Lag 0, 1 und 2 nach Kosten — das ist
ein echter Fortschritt gegenueber dem Stand vom 2026-09-02 (OOS-Kollaps). Beide Folds
zeigen dasselbe Muster: niedriges Beta, kleine Drawdowns, Ueberrendite aus dem Vermeiden
der Einbrueche. Beide Testjahre waren aber Aufwaertsjahre mit V-foermigen Korrekturen;
ob die Edge in einem Baerenmarkt (2022) oder einem ruhigen Seitwaertsjahr traegt, ist
offen. Kosten-Sensitivitaet ist real: ab ~25 bps Slippage schrumpft der Vorsprung stark
(Turnover 20-30x Equity p. a.).

**Empfehlung:**
1. Core bleibt aktiv.
2. Naechster Schritt (User-Entscheidung, ~10 h): Folds 1-8 einzeln mit `--folds k
   --keep-all-seeds` trainieren, insbesondere Fold 4 (Test 2022) und Fold 5 (Test 2023).
   Entscheidungsregel: >= 3 von 8 Folds bestehen alle 6 Checks UND kein Fold hat
   Harness-Sharpe (Lag 1) < 0 UND Fold 2022 verliert nicht mehr als das Universum.
3. Erst dann Paper-Trading des RL-Pfads (`ML_VERSION="rl"`) mit Order-Buchung, die
   tatsaechlich ins Paper-Portfolio schreibt (`live_rl_trader._order_paper()` ist laut
   Befund vom 2026-09-02 noch ein No-op).


---

## 7. Volles Walk-Forward-Retrain (2026-09-03 14:23 bis 2026-09-04 03:51)

Auftrag: alle Folds einzeln mit `--keep-all-seeds` trainieren, zusaetzlich Baeren- und
Flat-Jahre. Umsetzung: `run_rl_folds.ps1`, 10 Folds (kanonisch 1-8 = Test 2019-2026 plus
Fold 0 = Test 2018, Fold -3 = Test 2015), Daten ab 2011, 5 Seeds x 500k Steps je Fold,
Regime-HMM je Fold nur mit Daten vor Test-Start, jedes Seed-Modell OOS simuliert.
Bewertung je Fold mit `rl_honest_eval.py` (Harness, Lag 1, Kosten, 6 Checks).
Rohdaten: `rl_fold_summary.md/.json`, `rl_seed_ensemble.json`, `rl_honest_eval_fold_<k>.json`.

### 7.1 Ergebnis je Fold (Harness Lag 1, identische Kosten)

| Fold | Testjahr | RL Return | RL Sharpe | RL MaxDD | SPY Sharpe | Universum Sharpe | Checks | Seeds OOS min/med/max |
|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| -3 | 2015 (flat) | +12.3 % | 0.91 | -7.7 % | 0.16 | 0.50 | 5/6 | -0.34 / 0.66 / 1.30 |
| 0 | 2018 (Baer -6 %) | +2.4 % | 0.13 | -18.3 % | -0.35 | 0.08 | 2/6 | 0.51 / 0.84 / 1.14 |
| 1 | 2019 | +26.5 % | 1.30 | -8.8 % | 2.07 | 1.89 | 0/6 | 0.89 / 1.24 / 1.64 |
| 2 | 2020 (Crash) | **+159.6 %** | **3.43** | -14.2 % | 0.63 | 1.99 | **6/6** | 0.30 / 1.43 / 3.30 |
| 3 | 2021 | -0.8 % | 0.00 | -13.5 % | 2.13 | 1.73 | 0/6 | -0.45 / 0.49 / 2.62 |
| 4 | 2022 (Baer) | **-41.9 %** | **-1.75** | **-51.1 %** | -0.82 | -1.29 | 0/6 | -2.20 / -1.59 / -0.49 |
| 5 | 2023 | +71.9 % | 2.50 | -8.1 % | 1.51 | 2.58 | 1/6 | -1.56 / 1.57 / 2.65 |
| 6 | 2024 | -8.0 % | -0.65 | -32.3 % | 1.49 | 1.42 | 0/6 | -0.40 / 1.57 / 2.28 |
| 7 | 2025 | +7.6 % | 0.27 | -19.1 % | 0.75 | 0.91 | 0/6 | -0.01 / 0.27 / 1.19 |
| 8 | 2026 YTD | +1.0 % | -0.03 | -9.7 % | 1.08 | 1.20 | 0/6 | -1.30 / -0.46 / 0.90 |

| Aggregat ueber 10 Folds | |
|---|---|
| Folds bestanden (6/6 Checks) | **1** (2020) |
| Folds mit Harness-Sharpe < 0 | 3 (2022, 2024, 2026) |
| RL Sharpe > SPY | 4 / 10 |
| RL Sharpe > Universum-EW | 3 / 10 |
| Median Sharpe RL / SPY / Universum | **0.20 / 0.92 / 1.31** |
| Entscheidungsregel (>= 3 bestanden, keiner < 0, 2022 >= Universum) | **nicht erfuellt** (alle drei Bedingungen verletzt) |

### 7.2 Fold 7 ist nicht reproduzierbar

Derselbe Fold 7 (Test 2025) hatte am Vormittag alle 6 Checks bestanden (Abschnitt 3:
+45.8 %, Sharpe 2.19). Im Nachtlauf, mit identischen Tickern, Seeds und Hyperparametern,
aber Daten ab 2011 statt 2016 (einziger Effekt: anderes Fit-Fenster des Regime-HMM),
kam +7.6 % / Sharpe 0.27 heraus, alle 5 Seeds zwischen -0.01 und 1.19. Der Vormittags-
Erfolg war eine Ziehung aus einer breiten Verteilung, kein robuster Effekt. Gleiches bei
Fold 8: vormittags +19.3 % / 1.57, nachts +1.0 % / -0.03.

### 7.3 Seed-Auswahl und Ensemble (Env-Sim, vor Harness-Kosten)

| | Median ueber 10 Folds |
|---|---:|
| per In-Sample-Validation gewaehlter Seed | 0.55 |
| Median-Seed | 0.75 |
| Ensemble (Kapital gleich auf 5 Seeds) | 1.20 |
| SPY Buy&Hold | 1.15 |

OOS-Rang des gewaehlten Seeds unter 5 (1 = bester): 1, 3, 2, 1, 4, 3, 1, 5, 3, 4 --
Mittel 2.7 gegenueber 3.0 bei Zufall. Die In-Sample-Validation (letzte 6 Monate des
Trainingsfensters) sagt praktisch nichts ueber OOS voraus; in drei Folds (2021, 2024,
2026) landete sie am oder nahe am unteren Ende. Das Ensemble entfernt Trainingsrauschen
und liegt vor Kosten gleichauf mit SPY (5/10 Folds besser) -- nach Harness-Kosten und Lag
laege es darunter.

### 7.4 Muster

* Die Edge existiert nur in Jahren mit scharfem V-Einbruch (2020, teilweise 2015/2023):
  der Agent haelt Beta 0.3-0.8 und verliert im Einbruch weniger.
* In ruhigen Aufwaertsjahren (2019, 2021, 2024) kostet dieselbe Zurueckhaltung 10-30
  Prozentpunkte gegenueber dem Index.
* Im gleitenden Baerenmarkt 2022 schuetzt sie nicht: -42 %, schlechter als SPY, gleich
  schlecht wie das Universum, alle Seeds negativ.
* Turnover 20-30x Equity p. a.; ab 25 bps Slippage kippt selbst Fold 2015.
* Starke Lag-Sensitivitaet in mehreren Folds (2018: +17.9 % bei Lag 0, +2.4 % bei Lag 1):
  der Teil des Signals, der Geld verdient, lebt nur einen Tag.

### 7.5 Fazit

Der VecNormalize-Bug war real und der Fix richtig -- ohne ihn war jede Bewertung des
Agenten wertlos. Aber der korrekt bewertete RL-Daily-Agent hat **keine verlaessliche
Edge**: Median-Sharpe 0.20 gegen 0.92 (SPY) und 1.31 (einfach die sechs Namen halten),
1 von 10 Folds besteht, das Ergebnis eines Folds haengt vom Startjahr der Daten und vom
Seed ab. Die Schlussfolgerung vom 2026-09-02 bleibt bestehen: Core (QQQ SMA200 band2 %)
bleibt der Daily-Layer. Weitere PPO-Retrains dieser Architektur sind kein sinnvoller
Rechenzeit-Einsatz. Wenn ueberhaupt, waere die einzige Beobachtung mit Substanz (weniger
Beta in Hochvol-Phasen) als einfache Regel zu pruefen -- und genau das (VolTarget20 im
honest_eval) hat B&H risikoadjustiert ebenfalls nicht geschlagen.
