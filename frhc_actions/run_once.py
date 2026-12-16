"""Один запуск бота: GitHub Actions вызывает этот скрипт по расписанию.

  python run_once.py poll   — ответить на команды, пришедшие с прошлого запуска
  python run_once.py daily  — разослать утренний отчёт всем из ALLOWED_CHAT_IDS
  python run_once.py summary — разослать сводку Claude из файла claude_summary.md

Бот не работает постоянно, поэтому ответ на команду приходит
в течение нескольких минут (по расписанию проверки).
Состояние нигде не хранится: Telegram сам «забывает» обработанные
сообщения, когда мы подтверждаем их через getUpdates(offset=...).
"""
from __future__ import annotations

import os
import sys
import time

import requests

import analytics as A

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
SYMBOL = os.environ.get("SYMBOL", "FRHC")
SEC_UA = os.environ.get("SEC_USER_AGENT", "frhc-bot contact@example.com")
ALLOWED = [int(x) for x in os.environ.get("ALLOWED_CHAT_IDS", "").replace(" ", "").split(",") if x]
API = f"https://api.telegram.org/bot{TOKEN}"

HELP = (f"Бот следит за акцией {SYMBOL}. Команды:\n"
        "/prob — шансы роста и падения\n/tech — техника\n/news — новости\n/frhc — полный отчёт\n\n"
        "Ответ приходит в течение нескольких минут: бот проверяет сообщения по расписанию.\n"
        "Утренний отчёт приходит сам (вт–сб).\n"
        "Это аналитика, а не инвестиционная рекомендация.")
COMMANDS = {"/prob": "prob", "/tech": "tech", "/news": "news", "/frhc": "full", "/report": "full"}


def tg(method: str, **params):
    r = requests.post(f"{API}/{method}", json=params, timeout=30)
    data = r.json()
    if not data.get("ok"):
        raise RuntimeError(f"Telegram {method}: {data.get('description')}")
    return data["result"]


def send(chat_id: int, text: str, html: bool = True):
    params = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    if html:
        params["parse_mode"] = "HTML"
    tg("sendMessage", **params)


_market = None


def market():
    global _market
    if _market is None:
        import yfinance as yf
        t = yf.Ticker(SYMBOL)
        df = t.history(period="2y", interval="1d", auto_adjust=False)
        if df.empty or len(df) < 30:
            raise RuntimeError("нет данных о котировках")
        try:
            info = t.info or {}
        except Exception:
            info = {}
        tech = A.technicals(df)
        _market = (df, A.implied_vol(t, tech.price, tech.hv60), info)
    return _market


_news = None


def report(section: str) -> str:
    global _news
    df, iv, info = market()
    if section in ("full", "news") and _news is None:
        _news = A.fetch_news(SEC_UA)
    return A.build_report(SYMBOL, df, iv, info, _news if section in ("full", "news") else None, section)


def command_of(msg: dict) -> str | None:
    text = (msg.get("text") or "").strip()
    if not text.startswith("/"):
        return None
    return text.split()[0].split("@")[0].lower()  # /prob@MyBot -> /prob


def poll():
    updates = tg("getUpdates", timeout=0, allowed_updates=["message"])
    if not updates:
        print("новых сообщений нет")
        return
    done: dict[tuple[int, str], bool] = {}  # не отвечать дважды на одно и то же в одном запуске
    for u in updates:
        msg = u.get("message") or {}
        chat = (msg.get("chat") or {}).get("id")
        cmd = command_of(msg)
        if chat is None or cmd is None:
            continue
        if cmd == "/start" or cmd == "/help":
            note = "" if chat in ALLOWED else f"\n\nВаш chat id: {chat} — добавьте его в ALLOWED_CHAT_IDS."
            send(chat, HELP + note, html=False)
            continue
        if chat not in ALLOWED:
            send(chat, f"Этот бот приватный. Ваш chat id: {chat}", html=False)
            continue
        section = COMMANDS.get(cmd)
        if section is None or done.get((chat, section)):
            continue
        done[(chat, section)] = True
        try:
            send(chat, report(section))
        except Exception as e:
            send(chat, f"Не удалось собрать отчёт: {e}", html=False)
    # подтверждаем обработку — Telegram больше не вернёт эти сообщения
    tg("getUpdates", offset=updates[-1]["update_id"] + 1, timeout=0)
    print(f"обработано обновлений: {len(updates)}")


def daily():
    if not ALLOWED:
        print("ALLOWED_CHAT_IDS пуст — некому отправлять")
        return
    try:
        text = report("full")
    except Exception as e:
        text = f"Утренний отчёт по {SYMBOL} не собрался: {e}"
    for chat in ALLOWED:
        try:
            send(chat, text)
        except Exception as e:
            print(f"не отправлено в {chat}: {e}")
        time.sleep(0.5)


SUMMARY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "claude_summary.md")


def chunks(text: str, size: int = 3900):
    """Telegram принимает до 4096 символов: режем по строкам."""
    part = ""
    for line in text.splitlines(keepends=True):
        if len(part) + len(line) > size and part:
            yield part
            part = ""
        part += line
    if part.strip():
        yield part


def summary():
    if not ALLOWED:
        print("ALLOWED_CHAT_IDS пуст — некому отправлять")
        return
    try:
        text = open(SUMMARY_FILE, encoding="utf-8").read().strip()
    except FileNotFoundError:
        print("claude_summary.md не найден")
        return
    if not text:
        return
    text = "🧠 Аналитика Claude\n\n" + text
    for chat in ALLOWED:
        for part in chunks(text):
            try:
                send(chat, part, html=False)
            except Exception as e:
                print(f"не отправлено в {chat}: {e}")
            time.sleep(0.5)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "poll"
    if mode == "newscheck":  # проверка новостей в логе, без отправки в Telegram
        for n in A.fetch_news(SEC_UA):
            print(("SEC" if n.primary else "KZ " if n.kz else "WLD"), n.date, n.source, "|", n.title)
        sys.exit(0)
    {"poll": poll, "daily": daily, "summary": summary}[mode]()
