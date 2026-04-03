"""
Send QuantAgent chart + analysis text to a Telegram chat via Bot API.

Requires TELEGRAM_BOT_TOKEN and a destination chat_id (env TELEGRAM_CHAT_ID or pass
chat_id=). Get chat_id from @userinfobot or your bot getUpdates.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
# https://core.telegram.org/bots/api#sendphoto
MAX_CAPTION_LEN = 1024
# Stay safely under sendMessage 4096 limit with HTML overhead
MAX_MESSAGE_LEN = 3800


def escape_telegram_html(text: str) -> str:
    if text is None:
        return ""
    return html.escape(str(text), quote=False)


def _decision_lines(final_decision: Any) -> List[str]:
    lines: List[str] = []
    if not final_decision:
        return lines
    if isinstance(final_decision, dict):
        if final_decision.get("raw"):
            lines.append(f"Raw: {final_decision['raw']}")
            return lines
        for key, label in (
            ("decision", "Decision"),
            ("risk_reward_ratio", "Risk/Reward"),
            ("forecast_horizon", "Horizon"),
            ("justification", "Notes"),
        ):
            val = final_decision.get(key)
            if val is not None and str(val).strip():
                lines.append(f"{label}: {val}")
    else:
        lines.append(str(final_decision))
    return lines


def build_photo_caption(formatted: Dict[str, Any]) -> str:
    """Short HTML caption for sendPhoto (<= MAX_CAPTION_LEN)."""
    if not formatted.get("success"):
        err = formatted.get("error", "Unknown error")
        cap = f"<b>QuantAgent</b>\n\n{escape_telegram_html(err)}"
        return cap[:MAX_CAPTION_LEN]

    asset = escape_telegram_html(formatted.get("asset_name", "—"))
    tf = escape_telegram_html(formatted.get("timeframe", "—"))
    n = formatted.get("data_length", "")
    head = f"<b>QuantAgent</b>\n{asset} · <code>{tf}</code>"
    if n:
        head += f" · n={n}"

    dec_lines = _decision_lines(formatted.get("final_decision"))
    body = head
    if dec_lines:
        body += "\n\n<b>" + escape_telegram_html(dec_lines[0]) + "</b>"
        for line in dec_lines[1:]:
            body += "\n" + escape_telegram_html(line)

    if len(body) > MAX_CAPTION_LEN:
        body = body[: MAX_CAPTION_LEN - 1] + "…"
    return body


def build_full_report_html(formatted: Dict[str, Any]) -> str:
    """Full analysis as one HTML string (may exceed Telegram message size)."""
    if not formatted.get("success"):
        return f"<b>QuantAgent error</b>\n\n{escape_telegram_html(formatted.get('error', ''))}"

    parts: List[str] = [
        "<b>QuantAgent — full report</b>",
        f"{escape_telegram_html(formatted.get('asset_name', ''))} · "
        f"<code>{escape_telegram_html(formatted.get('timeframe', ''))}</code>",
        "",
        "<b>Indicators</b>",
        escape_telegram_html(formatted.get("technical_indicators", "") or "—"),
        "",
        "<b>Pattern</b>",
        escape_telegram_html(formatted.get("pattern_analysis", "") or "—"),
        "",
        "<b>Trend</b>",
        escape_telegram_html(formatted.get("trend_analysis", "") or "—"),
        "",
        "<b>Trade decision</b>",
    ]
    for line in _decision_lines(formatted.get("final_decision")):
        parts.append(escape_telegram_html(line))

    return "\n".join(parts)


def chunk_telegram_text(text: str, max_len: int = MAX_MESSAGE_LEN) -> List[str]:
    if len(text) <= max_len:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + max_len])
        start += max_len
    return chunks


def _post_multipart(
    token: str, method: str, data: Dict[str, Any], files: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    url = TELEGRAM_API.format(token=token, method=method)
    r = requests.post(url, data=data, files=files, timeout=120)
    try:
        payload = r.json()
    except Exception as exc:
        raise RuntimeError(f"Telegram invalid JSON: {r.text[:500]}") from exc
    if not payload.get("ok"):
        desc = payload.get("description", r.text)
        raise RuntimeError(f"Telegram API error: {desc}")
    return payload


def send_photo(
    token: str,
    chat_id: str,
    photo_path: Path,
    caption: str = "",
    parse_mode: str = "HTML",
) -> Dict[str, Any]:
    path = Path(photo_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chart not found: {path.absolute()}")
    cap = caption[:MAX_CAPTION_LEN] if caption else ""
    with open(path, "rb") as f:
        return _post_multipart(
            token,
            "sendPhoto",
            {"chat_id": str(chat_id), "caption": cap, "parse_mode": parse_mode},
            files={"photo": f},
        )


def send_message(
    token: str, chat_id: str, text: str, parse_mode: str = "HTML"
) -> Dict[str, Any]:
    return _post_multipart(
        token,
        "sendMessage",
        {"chat_id": str(chat_id), "text": text, "parse_mode": parse_mode},
    )


def push_analysis_to_telegram(
    formatted_results: Dict[str, Any],
    chart_path: Optional[Path | str] = None,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    *,
    skip_photo: bool = False,
) -> Dict[str, Any]:
    """
    Send trend (or provided) chart with caption, then full report as text message(s).

    Returns a dict with keys: ok (bool), photo (optional), messages (list of API results).
    """
    token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    cid = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not cid:
        raise ValueError(
            "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, or pass bot_token and chat_id."
        )

    out: Dict[str, Any] = {"ok": True, "photo": None, "messages": []}
    caption = build_photo_caption(formatted_results)

    if not skip_photo and formatted_results.get("success"):
        path = Path(chart_path) if chart_path else Path("trend_graph.png")
        if path.is_file():
            out["photo"] = send_photo(token, cid, path, caption=caption)
        else:
            out["photo_skipped"] = str(path)
            out["messages"].append(
                send_message(token, cid, caption + "\n\n<i>(chart file missing)</i>")
            )
    elif not formatted_results.get("success"):
        out["messages"].append(send_message(token, cid, caption))

    if formatted_results.get("success"):
        full = build_full_report_html(formatted_results)
        for part in chunk_telegram_text(full):
            out["messages"].append(send_message(token, cid, part))

    return out
