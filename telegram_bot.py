#!/usr/bin/env python3
"""
Telegram bot: receive /analyze commands and reply with QuantAgent chart + report.

Environment:
  TELEGRAM_BOT_TOKEN     — required (@BotFather)
  OPENAI_API_KEY (or other LLM keys) — same as web app

Optional access control (recommended):
  TELEGRAM_CHAT_ID       — if set, merged into allowed ids (typical DM setup)
  TELEGRAM_ALLOWED_IDS   — comma-separated user or chat ids allowed to run /analyze
  If neither CHAT_ID nor ALLOWED_IDS is set, any Telegram user can trigger analysis (logged once).

Run: python telegram_bot.py
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Set

import requests

from telegram_notifier import push_analysis_to_telegram

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("telegram_bot")


def _parse_allowed_ids() -> Set[str]:
    raw: Set[str] = set()
    cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if cid:
        raw.add(cid)
    extra = os.environ.get("TELEGRAM_ALLOWED_IDS", "").strip()
    if extra:
        for part in extra.split(","):
            p = part.strip()
            if p:
                raw.add(p)
    return raw


def _authorized(chat_id: int, user_id: Optional[int], allowed: Set[str]) -> bool:
    if not allowed:
        return True
    ids = {str(chat_id)}
    if user_id is not None:
        ids.add(str(user_id))
    return bool(allowed & ids)


def _api(token: str, method: str, **params: Any) -> Dict[str, Any]:
    url = TELEGRAM_API.format(token=token, method=method)
    r = requests.post(url, json=params, timeout=120)
    try:
        data = r.json()
    except Exception:
        raise RuntimeError(f"Telegram non-JSON: {r.text[:300]}") from None
    if not data.get("ok"):
        raise RuntimeError(data.get("description", r.text[:300]))
    return data


def _send_plain(token: str, chat_id: int, text: str) -> None:
    url = TELEGRAM_API.format(token=token, method="sendMessage")
    r = requests.post(
        url,
        data={"chat_id": str(chat_id), "text": text},
        timeout=60,
    )
    if not r.ok:
        log.warning("sendMessage failed: %s", r.text[:200])


def _send_html(token: str, chat_id: int, text: str) -> None:
    url = TELEGRAM_API.format(token=token, method="sendMessage")
    r = requests.post(
        url,
        data={"chat_id": str(chat_id), "text": text, "parse_mode": "HTML"},
        timeout=60,
    )
    if not r.ok:
        j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if j.get("description", "").startswith("Bad Request: can't parse entities"):
            _send_plain(token, chat_id, text)
        else:
            log.warning("sendMessage HTML failed: %s", r.text[:300])


def _chat_action(token: str, chat_id: int, action: str = "typing") -> None:
    try:
        requests.post(
            TELEGRAM_API.format(token=token, method="sendChatAction"),
            data={"chat_id": str(chat_id), "action": action},
            timeout=10,
        )
    except Exception as e:
        log.debug("sendChatAction: %s", e)


def _lookback_days(timeframe: str) -> int:
    """Keep Yahoo Finance interval limits in mind."""
    return {
        "1m": 5,
        "5m": 30,
        "15m": 30,
        "30m": 30,
        "1h": 60,
        "4h": 90,
        "1d": 365,
        "1w": 730,
        "1mo": 730,
    }.get(timeframe, 60)


def _help_text() -> str:
    return (
        "<b>QuantAgent bot</b>\n\n"
        "<code>/analyze &lt;SYMBOL&gt; [TIMEFRAME]</code>\n"
        "Example: <code>/analyze BTC 4h</code>\n"
        "Default timeframe: <code>4h</code>\n\n"
        "Symbols: SPX, BTC, GC, NQ, AAPL, … or a Yahoo ticker.\n"
        "Uses the last window of history suitable for that timeframe, ending now."
    )


def run_bot() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        log.error("Set TELEGRAM_BOT_TOKEN")
        sys.exit(1)

    allowed = _parse_allowed_ids()
    if not allowed:
        log.warning(
            "No TELEGRAM_CHAT_ID / TELEGRAM_ALLOWED_IDS: any user can run /analyze "
            "(costs API usage). Set ids to restrict."
        )

    from analyzer import TradingAnalyzer

    analyzer = TradingAnalyzer()

    _api(token, "deleteWebhook", drop_pending_updates=True)

    me = _api(token, "getMe")["result"]
    log.info("Logged in as @%s", me.get("username", "?"))

    offset: Optional[int] = None

    while True:
        try:
            params: Dict[str, Any] = {"timeout": 50}
            if offset is not None:
                params["offset"] = offset
            r = requests.get(
                TELEGRAM_API.format(token=token, method="getUpdates"),
                params=params,
                timeout=55,
            )
            data = r.json()
            if not data.get("ok"):
                log.error("getUpdates: %s", data)
                time.sleep(3)
                continue

            for upd in data.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or upd.get("edited_message")
                if not msg:
                    continue

                chat = msg["chat"]
                chat_id = chat["id"]
                from_user = msg.get("from")
                user_id = from_user["id"] if from_user else None

                if not _authorized(chat_id, user_id, allowed):
                    _send_html(
                        token,
                        chat_id,
                        "<b>Not authorized</b> to use this bot.",
                    )
                    continue

                text = (msg.get("text") or "").strip()
                if not text:
                    continue

                parts = text.split()
                cmd = parts[0].split("@", 1)[0].lower()

                if cmd in ("/start", "/help"):
                    _send_html(token, chat_id, _help_text())
                    continue

                if cmd != "/analyze":
                    _send_html(
                        token,
                        chat_id,
                        "Send <code>/help</code> for commands.",
                    )
                    continue

                if len(parts) < 2:
                    _send_html(
                        token,
                        chat_id,
                        "Usage: <code>/analyze BTC 4h</code>",
                    )
                    continue

                asset = parts[1].upper()
                timeframe = parts[2].lower() if len(parts) > 2 else "4h"

                if timeframe not in analyzer.yfinance_intervals:
                    _send_html(
                        token,
                        chat_id,
                        f"Unknown timeframe <code>{timeframe}</code>. Try 1m,5m,15m,30m,1h,4h,1d,1w,1mo",
                    )
                    continue

                days = _lookback_days(timeframe)
                end_dt = datetime.now()
                start_dt = end_dt - timedelta(days=days)

                _chat_action(token, chat_id, "typing")
                _send_html(
                    token,
                    chat_id,
                    f"Analyzing <b>{asset}</b> <code>{timeframe}</code> … (this can take a minute)",
                )

                try:
                    df = analyzer.fetch_yfinance_data_with_datetime(
                        asset, timeframe, start_dt, end_dt
                    )
                except Exception as e:
                    log.exception("fetch")
                    _send_plain(token, chat_id, f"Data error: {e}")
                    continue

                if df is None or df.empty:
                    _send_plain(
                        token,
                        chat_id,
                        f"No data for {asset} ({timeframe}). Check the symbol on Yahoo Finance.",
                    )
                    continue

                display_name = analyzer.asset_mapping.get(asset, asset)
                raw = analyzer.run_analysis(df, display_name, timeframe)

                if not raw.get("success"):
                    err = raw.get("error", "Analysis failed")
                    push_analysis_to_telegram(
                        {"success": False, "error": err},
                        chart_path=None,
                        bot_token=token,
                        chat_id=str(chat_id),
                    )
                    continue

                formatted = analyzer.extract_analysis_results(raw)
                chart_path = Path("trend_graph.png")
                try:
                    push_analysis_to_telegram(
                        formatted,
                        chart_path=chart_path,
                        bot_token=token,
                        chat_id=str(chat_id),
                    )
                except Exception as e:
                    log.exception("push_analysis_to_telegram")
                    _send_plain(token, chat_id, f"Send error: {e}")

        except KeyboardInterrupt:
            log.info("Stopping.")
            break
        except Exception as e:
            log.exception("loop: %s", e)
            time.sleep(3)


if __name__ == "__main__":
    run_bot()
