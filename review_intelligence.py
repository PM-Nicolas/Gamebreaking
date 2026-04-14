#!/usr/bin/env python3
"""
review_intelligence.py  -  Self-Learning Feedback Engine
=========================================================
Analysiert abgeschlossene Trades aus trade_context_history.json,
fragt Claude Opus 4.6 nach Lerneffekten und speichert gelernte
Handelsregeln in trading_rules_learned.md.

Die erzeugten Regeln werden von analyst_stocks.py und forecast_analyst.py
bei JEDER neuen Analyse zwingend berücksichtigt (Recursive Prompting).

Nutzung:
  python review_intelligence.py           # Nur noch nicht reviewed Trades
  python review_intelligence.py --all     # Alle Trades neu analysieren
  python review_intelligence.py --stats   # Nur Statistik anzeigen, kein Schreiben

Pakete: pip install anthropic
"""

import sys, os
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import json, re, datetime, shutil, argparse
from pathlib import Path

try:
    import anthropic
except ImportError:
    print("[ERROR] pip install anthropic")
    sys.exit(1)

# ── Konfiguration ──────────────────────────────────────────────────────────────
OPUS_MODEL          = "claude-opus-4-6"
THINKING_BUDGET     = 6_000
CONTEXT_FILE        = Path("trade_context_history.json")
RULES_FILE          = Path("trading_rules_learned.md")
FORECAST_CONTEXT    = Path("forecast_context_history.json")   # optional
MIN_PNL_FOR_REVIEW  = 0.0   # Alle Trades reviewen (auch Flat-Trades)
MAX_TRADES_PER_RUN  = 10    # Max Trades pro Durchlauf (API-Kosten begrenzen)


# ── Zeitstempel ────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")

def _log(tag: str, msg: str) -> None:
    print(f"[{_ts()}] [{tag}] {msg}")


# ── Atomic File I/O ────────────────────────────────────────────────────────────
def _load_json(path: Path) -> list:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []

def _save_json(path: Path, data: list) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.move(str(tmp), str(path))


# ── Regel-Zähler (für fortlaufende Nummerierung) ──────────────────────────────
def _next_rule_number() -> int:
    if not RULES_FILE.exists():
        return 1
    content = RULES_FILE.read_text(encoding="utf-8")
    matches = re.findall(r"## Regel #(\d+)", content)
    if not matches:
        return 1
    return max(int(m) for m in matches) + 1


# ── Opus: Trade-Review ─────────────────────────────────────────────────────────
def opus_review_trade(client: anthropic.Anthropic, trade: dict) -> dict | None:
    """
    Analysiert einen einzelnen Trade via Opus 4.6 (Extended Thinking).
    Gibt strukturierte Lernregel zurück oder None bei Fehler.
    """
    symbol    = trade.get("symbol", "?")
    action    = trade.get("action", "?")
    price     = trade.get("price", 0.0)
    pnl       = trade.get("result", {}).get("pnl_delta", 0.0)
    outcome   = trade.get("result", {}).get("outcome", "FLAT")
    score     = trade.get("opportunity_score", 0)
    conf      = trade.get("confidence", 0.0)
    reasoning = trade.get("reasoning", "Kein Reasoning verfügbar.")
    catalysts = ", ".join(trade.get("catalysts", [])) or "Keine"
    news      = trade.get("news_context", "Nicht verfügbar.")
    social    = trade.get("social_context", {})
    sentiment = trade.get("sentiment", "?")
    risk      = trade.get("risk_level", "?")
    gamechg   = trade.get("gamechanger", False)
    momentum  = trade.get("momentum_triggered", False)
    timestamp = trade.get("timestamp", "?")[:19]
    ai_model  = trade.get("ai_model", "?")

    outcome_emoji = "✅ GEWINN" if outcome == "WIN" else ("❌ VERLUST" if outcome == "LOSS" else "⚠️ FLAT")

    prompt = f"""Du bist der Risk Manager und Performance-Analyst dieses Handelssystems.
Analysiere den folgenden abgeschlossenen Trade und extrahiere eine präzise, wiederverwendbare Handelsregel.

═══════════════════════════════════════════════════════════════
TRADE-DETAILS
═══════════════════════════════════════════════════════════════
Zeitpunkt:         {timestamp}
Symbol:            {symbol}
Aktion:            {action}  @  ${price:.4f}
Ergebnis:          {outcome_emoji}  |  PnL: {pnl:+.2f} USD
KI-Modell:         {ai_model}
Opportunity Score: {score}/100
Confidence:        {conf:.0%}
Sentiment:         {sentiment}
Risiko-Level:      {risk}
Gamechanger:       {'Ja' if gamechg else 'Nein'}
Momentum-Trigger:  {'Ja (>2% in 30 Min)' if momentum else 'Nein'}
Katalysatoren:     {catalysts}

URSPRÜNGLICHES KI-REASONING:
{reasoning}

NEWS-KONTEXT ZUM ZEITPUNKT DER ENTSCHEIDUNG:
{news[:800] if news else 'Nicht verfügbar.'}

SOCIAL-MEDIA HYPE:
Hype-Score: {social.get('hype_score', 'N/A')}/100
Viral:      {social.get('viral', 'N/A')}
Quellen:    {social.get('sources', 'N/A')}
Vorschau:   {social.get('mentions_preview', 'N/A')[:300] if social.get('mentions_preview') else 'N/A'}
═══════════════════════════════════════════════════════════════

DEINE AUFGABE:
1. War die ursprüngliche KI-Analyse korrekt oder fehlerhaft?
2. Was wurde falsch eingeschätzt (bei VERLUST) bzw. richtig erkannt (bei GEWINN)?
3. Formuliere eine KONKRETE, WIEDERVERWENDBARE Handelsregel für zukünftige Entscheidungen.
   Die Regel muss: WENN [Bedingung] → DANN [Aktion/Vorsicht].
4. Welche Indikatoren/Faktoren wurden über- oder untergewichtet?
5. Confidence-Anpassung: Soll bei ähnlichem Kontext die Confidence erhöht oder gesenkt werden?

Antworte AUSSCHLIESSLICH mit validem JSON:
{{
  "trade_assessment": "KORREKT|FEHLERHAFT|NEUTRAL",
  "error_analysis": "Was wurde falsch eingeschätzt (max 3 Sätze Deutsch)",
  "success_factors": "Was hat funktioniert (max 2 Sätze, leer wenn Verlust)",
  "learned_rule": "WENN [konkreter Kontext/Bedingung] → DANN [konkrete Handlungsregel] (1-2 Sätze)",
  "overweighted_factors": ["Faktor der zu viel Gewicht bekam"],
  "underweighted_factors": ["Faktor der zu wenig Gewicht bekam"],
  "confidence_adjustment": "ERHÖHEN|SENKEN|NEUTRAL",
  "confidence_adjustment_reason": "Warum (1 Satz)",
  "confidence_adjustment_pct": 0,
  "applicable_patterns": ["Pattern 1 (z.B. 'High-Hype-Low-Fundamental')", "Pattern 2"],
  "severity": "KRITISCH|WICHTIG|MINOR"
}}"""

    try:
        resp = client.messages.create(
            model=OPUS_MODEL,
            max_tokens=4_000,
            thinking={"type": "enabled", "budget_tokens": THINKING_BUDGET},
            temperature=1,
            messages=[{"role": "user", "content": prompt}],
        )
        text = next((b.text.strip() for b in resp.content if b.type == "text"), "")
        if not text:
            return None
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if not m:
            return None
        return json.loads(m.group())
    except Exception as exc:
        _log("OPUS-ERR", f"{symbol}: {exc}")
        return None


# ── Regel in trading_rules_learned.md schreiben ───────────────────────────────
def append_rule(trade: dict, review: dict, rule_nr: int) -> None:
    """
    Hängt eine gelernte Regel an trading_rules_learned.md an.
    Format: Markdown mit Frontmatter-ähnlicher Struktur.
    """
    symbol   = trade.get("symbol", "?")
    action   = trade.get("action", "?")
    price    = trade.get("price", 0.0)
    pnl      = trade.get("result", {}).get("pnl_delta", 0.0)
    outcome  = trade.get("result", {}).get("outcome", "FLAT")
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    outcome_icon = "✅" if outcome == "WIN" else ("❌" if outcome == "LOSS" else "⚠️"  )
    severity_icon = {"KRITISCH": "🔴", "WICHTIG": "🟡", "MINOR": "🟢"}.get(
        review.get("severity", ""), "⚪"
    )
    adj_pct   = review.get("confidence_adjustment_pct", 0)
    adj_dir   = review.get("confidence_adjustment", "NEUTRAL")
    adj_str   = f"{adj_dir} ({adj_pct:+d}%)" if adj_pct != 0 else adj_dir

    over_f  = ", ".join(review.get("overweighted_factors", [])) or "Keine"
    under_f = ", ".join(review.get("underweighted_factors", [])) or "Keine"
    patterns = ", ".join(f"`{p}`" for p in review.get("applicable_patterns", [])) or "Keine"

    block = f"""
## Regel #{rule_nr:03d} {severity_icon} — {date_str}
**Trade:** `{symbol}` {action} @ ${price:.4f} → {outcome_icon} PnL: `{pnl:+.2f} USD`
**Bewertung:** {review.get("trade_assessment", "?")}
**Fehleranalyse:** {review.get("error_analysis", "")}
**Erfolgsfaktoren:** {review.get("success_factors", "") or "–"}
**Übergewichtet:** {over_f}
**Untergewichtet:** {under_f}
**Confidence-Anpassung:** {adj_str} — {review.get("confidence_adjustment_reason", "")}
**Anwendbare Muster:** {patterns}

> **LERNREGEL:** {review.get("learned_rule", "")}

---"""

    # Datei initialisieren falls nicht vorhanden
    if not RULES_FILE.exists():
        RULES_FILE.write_text(
            "# Trading Rules — Self-Learning Knowledge Base\n"
            "> Automatisch generiert von review_intelligence.py\n"
            "> Diese Regeln werden von analyst_stocks.py und forecast_analyst.py "
            "vor jeder Analyse geladen und zwingend berücksichtigt.\n\n",
            encoding="utf-8",
        )

    with open(RULES_FILE, "a", encoding="utf-8") as f:
        f.write(block + "\n")

    _log("REGEL", f"#{rule_nr:03d} [{severity_icon}{review.get('severity','')}] "
                  f"{symbol} → {review.get('learned_rule','')[:80]}")


# ── Statistik-Übersicht ───────────────────────────────────────────────────────
def print_stats(trades: list[dict]) -> None:
    total   = len(trades)
    wins    = sum(1 for t in trades if t.get("result", {}).get("outcome") == "WIN")
    losses  = sum(1 for t in trades if t.get("result", {}).get("outcome") == "LOSS")
    pending = sum(1 for t in trades if not t.get("reviewed", False))

    pnls    = [t.get("result", {}).get("pnl_delta", 0.0) for t in trades]
    total_pnl = sum(pnls)

    reviewed_count = sum(1 for t in trades if t.get("reviewed", False))

    print("\n" + "=" * 60)
    print("  TRADE MEMORY — Statistik")
    print("=" * 60)
    print(f"  Gesamt Trades:      {total}")
    print(f"  Wins / Losses:      {wins} / {losses}")
    print(f"  Win-Rate:           {wins/total*100:.1f}%" if total else "  Win-Rate: N/A")
    print(f"  Total PnL:          {total_pnl:+.2f} USD")
    print(f"  Reviewed:           {reviewed_count} / {total}")
    print(f"  Noch zu reviewen:   {pending}")
    print(f"  Regeln in KB:       {_next_rule_number() - 1}")
    print("=" * 60 + "\n")


# ── Hauptprogramm ─────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Self-Learning Feedback Engine — analysiert Trades & generiert Handelsregeln"
    )
    parser.add_argument("--all",   action="store_true", help="Alle Trades re-reviewen")
    parser.add_argument("--stats", action="store_true", help="Nur Statistik anzeigen")
    parser.add_argument("--limit", type=int, default=MAX_TRADES_PER_RUN,
                        help=f"Max Trades pro Lauf (default: {MAX_TRADES_PER_RUN})")
    args = parser.parse_args()

    print("=" * 60)
    print("  GAMEBREAKING  –  Self-Learning Review Engine")
    print(f"  Modell:    {OPUS_MODEL} (Extended Thinking {THINKING_BUDGET} Tokens)")
    print(f"  Context:   {CONTEXT_FILE}")
    print(f"  Rules KB:  {RULES_FILE}")
    print("=" * 60 + "\n")

    trades = _load_json(CONTEXT_FILE)
    if not trades:
        _log("INFO", f"{CONTEXT_FILE} leer oder nicht vorhanden. Noch keine Trades aufgezeichnet.")
        return

    print_stats(trades)

    if args.stats:
        return

    # Trades zum Reviewen auswählen
    if args.all:
        to_review = [t for t in trades if isinstance(t, dict)]
        _log("INFO", f"--all: Re-Review aller {len(to_review)} Trades")
    else:
        to_review = [
            t for t in trades
            if isinstance(t, dict) and not t.get("reviewed", False)
        ]
        _log("INFO", f"{len(to_review)} noch nicht reviewte Trades gefunden")

    if not to_review:
        _log("INFO", "Alle Trades bereits reviewed. Verwende --all für erneuten Durchlauf.")
        return

    # Auf Limit begrenzen (nach Datum sortiert, älteste zuerst)
    to_review = sorted(to_review, key=lambda t: t.get("timestamp", ""))[:args.limit]
    _log("INFO", f"Analysiere {len(to_review)} Trades (Limit: {args.limit})")

    client   = anthropic.Anthropic()
    rule_nr  = _next_rule_number()
    reviewed = 0
    skipped  = 0

    for i, trade in enumerate(to_review, 1):
        symbol  = trade.get("symbol", "?")
        outcome = trade.get("result", {}).get("outcome", "FLAT")
        pnl     = trade.get("result", {}).get("pnl_delta", 0.0)

        _log(f"REVIEW {i}/{len(to_review)}",
             f"{symbol} [{outcome}] PnL={pnl:+.2f} USD  "
             f"Score={trade.get('opportunity_score',0)}  Conf={trade.get('confidence',0):.0%}")

        review = opus_review_trade(client, trade)
        if not review:
            _log("SKIP", f"{symbol}: Opus-Analyse fehlgeschlagen")
            skipped += 1
            continue

        # Regel in Knowledge Base schreiben
        append_rule(trade, review, rule_nr)
        rule_nr += 1
        reviewed += 1

        # Trade als reviewed markieren
        for t in trades:
            if t.get("trade_id") == trade.get("trade_id"):
                t["reviewed"]       = True
                t["review_date"]    = datetime.datetime.now().isoformat()
                t["review_result"]  = {
                    "assessment":          review.get("trade_assessment"),
                    "severity":            review.get("severity"),
                    "learned_rule_nr":     rule_nr - 1,
                    "confidence_adjustment": review.get("confidence_adjustment"),
                }
                break

        _save_json(CONTEXT_FILE, trades)

    print("\n" + "=" * 60)
    print(f"  Review abgeschlossen: {reviewed} analysiert, {skipped} übersprungen")
    print(f"  Neue Regeln in {RULES_FILE}: {reviewed}")
    print(f"  Gesamt Regeln in Knowledge Base: {rule_nr - 1}")
    print(f"\n  Die Regeln werden ab sofort von analyst_stocks.py und")
    print(f"  forecast_analyst.py bei jeder neuen Analyse berücksichtigt.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[EXIT] review_intelligence.py beendet.")
