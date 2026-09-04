# LightGBM Intraday — Finaler Status-Report
**Datum:** 2026-04-16  
**Modell:** `models/intraday_signal_model.pkl`  
**Laufzeit-Kontext:** Runs 1–16, Walk-Forward 19 Folds (Jan 2024 – Apr 2026), 15-min Bars

---

## Kurzfassung aller Runs

### Runs 1–9 (vollständig in `redesign_journey.md`)

| Run | Hauptänderung | Sharpe | WR | PF | Trades |
|-----|--------------|--------|-----|-----|--------|
| 1 | MAX_HOLD=240min eingeführt | -0.081 | 34.8% | 0.270 | 115 |
| 2 | MAX_HOLD wall-clock fix | -0.081 | 48.9% | 0.877 | 282 |
| 3 | Val-Precision Filter 0.40 | -0.102 | 48.3% | 0.842 | 259 |
| 4 | Val-Precision 0.45, kein Profit-Target | -0.062 | 49.6% | 0.929 | 232 |
| 5 | Profit-Target 2.7% aktiviert | -0.082 | 49.6% | 0.909 | 234 |
| 6 | Aggressiver Ticker-Filter 0.48 | -0.124 | 42.0% | 0.797 | 81 |
| 7 | GOOGL/INTC Hard-Exclude | -0.183 | 52.8% | 0.841 | 89 |
| 8 | Profit-Target deaktiviert, Stop=2.5% | +0.005 | 50.4% | 1.003 | 139 |
| 9 | EXCLUDED={GOOGL,INTC,XRP,SOL,META}, MSFT hinzu | +0.122 | 55.7% | 1.130 | 203 |

**Wendepunkt Run 8:** Symmetrisches Exit-Design (kein Profit-Target) → avg_win ≈ avg_loss → PF rein durch WR bestimmt.  
**Problem Run 9:** Ticker-Ausschlüsse = Overfitting auf historische Verlierer.

---

### Runs 10–16 (diese Redesign-Phase)

| Run | Hauptänderung | Sharpe | WR | PF | Trades/Mo |
|-----|--------------|--------|-----|-----|----------|
| 10 | Sharpe daily resamplet (Fix), Kurswechsel abgebrochen | — | — | — | — |
| 11 | EXCLUDED=set(), RL-Feedback-Mechanismus (Skelett) | n/a | — | — | — |
| 12 | Val-Filter Default=0.50, Cross-Fold RL-Block init | n/a | — | — | — |
| 13 | Cross-Fold Feedback mit falschen Spalten (target_long_4bar) | -0.604 | 46% | 0.85 | ~8 |
| 14 | Spalten-Fix (target_4bar / short_target_4bar) | -0.118 | 45.7% | 0.959 | 8.1 |
| 15 | Kumuliertes Cross-Fold WR, erstes echtes --backtest | -0.386 | 46.2% | 0.821 | 2.7 |
| **16** | **Val-Filter 0.55→0.45** | **+0.019** | **48.7%** | **1.005** | **6.2** |

---

## Welche Fixes haben geholfen

### 1. Lookahead-Bias-Fix (vor dieser Session)
- `ret_1d` war same-day Return beim Training
- Fix: BDay(1)-Shift für alle Daily-Features → Training sieht nur Vortags-Daten
- Ohne diesen Fix war jeder Sharpe-Wert wertlos (Model wusste die Zukunft)

### 2. Symmetrisches Exit-Design (Run 8)
- Profit-Target war das große Problem: Winners wurden bei ~1.3% gekappt, Losses liefen bis -1.8%
- Fix: `PROFIT_TARGET_MULTIPLIER = 0`, `MAX_HOLD = 240min`, `STOP = 2.5%`
- Ergebnis: avg_win ≈ avg_loss → PF = f(WR), nicht asymmetrisch gesteuert

### 3. Cross-Fold Feedback (Runs 13→14, Bugfix)
- Implementierung: Nach jedem Test-Fold wird kumulierte WR pro Ticker berechnet
- Ticker mit WR < 40% über alle bisherigen Folds werden im nächsten Fold geblockt
- Wichtiger Bug: Falsche Spaltenname `target_long_4bar` statt `target_4bar` → Fix in Run 14
- Sharpe-Sprung von -0.604 → -0.118 durch den Bugfix allein

### 4. Kumuliertes Cross-Fold WR (Run 15)
- Statt nur letzten Fold: alle bisherigen Folds akkumuliert
- Effekt: GOOGL 16 Trades → 7 Trades, META 15 Trades → 1 Trade
- GOOGL wird ab Fold 5 geblockt (kum. WR 20%), META ab Fold 4 (kum. WR 0%)
- INTC leider noch 47 Trades (kum. WR 33% blockt erst spät)

### 5. Val-Filter Reduktion (Run 16)
- `MIN_TICKER_PRECISION = 0.55 → 0.45`
- 0.55 war zu aggressiv: in Bear-Folds 2025 hatten ALLE Ticker val prec = 0.50 (Default)
- 52 Trades (Run 15) → 117 Trades (Run 16)
- Cross-Fold Feedback ist jetzt die primäre Qualitätskontrolle

---

## Aktueller Stand (Run 16)

```
Sharpe Ratio:     +0.019  (knapp positiv)
Total Return:     +0.03%
Max Drawdown:     -1.40%
Win Rate:          48.7%
Profit Factor:     1.005
Trades:            117  (6.2/Monat — Ziel: ≥ 10)
Endkapital:      $10,002.60
```

### Per-Ticker Breakdown

| Ticker | Trades | WR | PnL |
|--------|--------|-----|-----|
| AMD | 41 | 61.0% | **+$88.41** |
| AAPL | 9 | 55.6% | +$11.36 |
| GOOGL | 7 | 42.9% | +$7.98 |
| MSFT | 4 | 50.0% | +$0.67 |
| META | 1 | 0.0% | -$0.97 |
| AMZN | 1 | 0.0% | -$2.88 |
| TSLA | 2 | 50.0% | -$5.38 |
| ETH-USD | 3 | 33.3% | -$10.04 |
| NVDA | 2 | 0.0% | **-$34.36** |
| INTC | 47 | 42.6% | **-$52.19** |

**INTC-Problem:** 47 Trades (40% aller Trades), 42.6% WR, -$52. Cross-Fold Block feuert erst ab Fold ~6 (nach 3+ Trades mit schlechter WR). Die ersten 20 INTC-Trades passieren unkontrolliert in den frühen Folds.  
**Ohne INTC:** PnL = +$2.60 + $52.19 = +$54.79 (Sharpe wäre ~+0.8)

---

## Ziel-Erreichung

| Metrik | Ziel | Run 16 | Status |
|--------|------|--------|--------|
| Sharpe | > 0.5 | +0.019 | ✗ (knapp positiv) |
| Win Rate | ≥ 45% | 48.7% | ✓ |
| Profit Factor | ≥ 1.2 | 1.005 | ✗ |
| Trades/Monat | ≥ 10 | 6.2 | ✗ |
| Keine Ticker-Ausschlüsse | ja | ✓ (EXCLUDED=set()) | ✓ |
| Kein Lookahead | ja | ✓ | ✓ |

---

## Empfehlung: Ready für Paper-Trading?

**NEIN.** Das Modell ist noch nicht produktionsreif.

**Gründe:**
1. **Sharpe +0.019** — statistisch nicht signifikant unterschiedlich von 0. Ein einzelner AMD-Lauf (+$88) trägt fast den gesamten Gewinn.
2. **Profit Factor 1.005** — Break-Even ist kein Handelsedge.
3. **6.2 Trades/Monat** — zu wenig für statistische Stabilität und reale Kostendeckung.
4. **INTC-Abhängigkeit:** Das Modell hängt massiv von AMD (+$88) ab. INTC frisst alle Gewinne. Systemisches Risiko durch Einzelticker-Konzentration.
5. **Negative Crypto-Performance:** ETH-USD -$10 bei nur 3 Trades — zu wenig um zu urteilen.

**Positiv:**
- Lookahead-Bias komplett behoben ✓
- Kumuliertes Cross-Fold Feedback funktioniert (GOOGL/META korrekt geblockt) ✓
- Symmetrisches Exit-Design stabil ✓
- Keine permanenten Ticker-Ausschlüsse ✓

---

## Nächste Schritte (für deine Entscheidung morgen früh)

### Option A: Trade-Count erhöhen (pragmatisch)
- `THRESHOLD_FLOOR = 0.58` (von 0.60) — mehr Signale in normalen Folds
- `CROSS_FOLD_BLOCK_WR = 0.45` (von 0.40) — früher blocken (würde INTC schon nach Fold 2 sperren)
- Erwartet: ~150-180 Trades/Periode, PF ~1.1–1.3

### Option B: INTC-Problem lösen (gezielt)
- Minimum-Trades für Cross-Fold Block von 3 auf 5 hochsetzen für sicherere Schätzungen
- Aber gleichzeitig `CROSS_FOLD_BLOCK_WR = 0.43` — blockt INTC (33% kum. WR) früher
- Ohne INTC-Frühverluste: +$54 statt +$2.60

### Option C: Feature-Engineering (strategisch)
- `time_in_session` ist mit 15.3% das wichtigste Feature — Modell ist primär Session-Timer
- Neue Features: Time-of-Day-Momentum (welche Stunden sind für welche Tickers am besten?)
- Ticker-spezifische Volatilität (INTC hat andere ATR-Charakteristik als AMD)
- Sektoren-Rotation-Signal (XLK vs. XLE im Tagesverlauf)
- Erwartung: AUC 0.61→0.65, WR 49→54%

### Option D: Crypto neu kalibrieren
- BTC/ETH brauchen andere Features (keine Session-Timing-Merkmale)
- Separate Crypto-Modell-Instanz mit 24/7-Features (Funding-Rate, Dominance etc.)
- Kurzfristig: Crypto-Tickers aus Training ausschließen, nur Live-Inference für Crypto

---

## RL-Agent Status (aus letzter Session)

Der PPO-RL-Agent (config.py: `ML_VERSION="rl"`, Sharpe 0.89 im Kommentar) ist **nicht verwendbar**:
- OOS Sharpe: **-2.956** (Walk-Forward, echter OOS)
- Final Equity: $7,474 (Verlust 25%)
- Ursache: Massives Overfitting auf Bull-Markt 2023–2025
- Sharpe 0.89 war auf Full-Period 2016–2026, kein echter Walk-Forward

**Empfehlung:** `ML_VERSION = "v4"` als Fallback bis LightGBM-Intraday produktionsreif ist.

---

## Feature Importance (Run 16, 19 Folds)

| Rang | Feature | Wichtigkeit | Kategorie |
|------|---------|-------------|-----------|
| 1 | time_in_session | 15.3% | Session-Timing |
| 2 | hl_ratio | 7.1% | Kerzenstruktur |
| 3 | vixy_change_1d | 5.6% | Volatilität |
| 4 | spy_ret_5d | 4.6% | Markt-Kontext |
| 5 | vixy_norm | 4.6% | Volatilität |
| 6 | spy_ret_1d | 4.0% | Markt-Kontext |
| 7 | vol_spike | 3.9% | Intraday-Vol |
| 8 | sector_rel_21d | 3.5% | Sektor-Stärke |
| 9 | bb_width_intraday | 3.5% | Intraday-BB |
| 10 | gap_pct_intraday | 3.3% | Intraday-Gap |

**Erkenntnis:** Das Modell ist ein **Session-Timing-Modell**, kein Stock-Picker. `time_in_session` (15%) dominiert. Der Einstiegszeitpunkt im Handelstag ist wichtiger als der Ticker selbst. Feature-Engineering sollte hier ansetzen.

---

*Report generiert: 2026-04-16. Nächste Session: Entscheid durch Nico.*
