"""Аналитика по акции: цена, техника, вероятности движения, новости.

Вероятности считаются двумя независимыми способами:
  1) по опционам — подразумеваемая волатильность (IV) рынка, логнормальная модель;
  2) по истории — как часто за последние 2 года цена за такой же срок
     росла / падала / уходила дальше порога.
Это статистические оценки разброса, а не прогноз направления.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from urllib.parse import quote

import numpy as np
import pandas as pd

TRADING_DAYS = 252
HORIZONS = [("неделю", 5), ("месяц", 21)]
THRESHOLD = 0.10  # порог «сильного» движения: ±10%


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# ---------- техника ----------

def rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    val = 100 - 100 / (1 + rs)
    return float(val.iloc[-1]) if not np.isnan(val.iloc[-1]) else 100.0


def hist_vol(close: pd.Series, window: int = 60) -> float:
    """Годовая историческая волатильность по последним `window` дням."""
    lr = np.log(close / close.shift(1)).dropna().tail(window)
    return float(lr.std(ddof=1) * math.sqrt(TRADING_DAYS))


@dataclass
class Technicals:
    price: float
    prev: float
    change_pct: float
    sma20: float | None
    sma50: float | None
    sma200: float | None
    rsi14: float
    hv60: float
    high52: float
    low52: float
    vol: float
    avg_vol20: float
    trend: str
    notes: list[str] = field(default_factory=list)


def technicals(df: pd.DataFrame) -> Technicals:
    close = df["Close"].dropna()
    price, prev = float(close.iloc[-1]), float(close.iloc[-2])
    sma = lambda n: float(close.tail(n).mean()) if len(close) >= n else None
    s20, s50, s200 = sma(20), sma(50), sma(200)
    last_year = df.tail(TRADING_DAYS)
    vol = float(df["Volume"].iloc[-1])
    avg20 = float(df["Volume"].tail(21).iloc[:-1].mean())
    r = rsi(close)

    score = 0
    for s in (s20, s50, s200):
        if s is not None:
            score += 1 if price > s else -1
    trend = "восходящий" if score >= 2 else "нисходящий" if score <= -2 else "смешанный"

    notes = []
    if r >= 70:
        notes.append("RSI выше 70 — перекупленность, часто бывает откат")
    elif r <= 30:
        notes.append("RSI ниже 30 — перепроданность, часто бывает отскок")
    if avg20 and vol > 2 * avg20:
        notes.append(f"объём в {vol / avg20:.1f}× выше среднего — повышенный интерес")
    chg = (price / prev - 1) * 100
    if abs(chg) >= 5:
        notes.append(f"сильное движение за день: {chg:+.1f}%")
    if s50 and s200:
        if s50 > s200 and float(close.tail(51).head(50).mean()) <= float(close.tail(201).head(200).mean()):
            notes.append("SMA50 пересекла SMA200 снизу вверх («золотой крест»)")
        if s50 < s200 and float(close.tail(51).head(50).mean()) >= float(close.tail(201).head(200).mean()):
            notes.append("SMA50 пересекла SMA200 сверху вниз («крест смерти»)")

    return Technicals(price, prev, chg, s20, s50, s200, r, hist_vol(close),
                      float(last_year["High"].max()), float(last_year["Low"].min()),
                      vol, avg20, trend, notes)


# ---------- вероятности ----------

@dataclass
class Probs:
    days: int
    p_up: float
    p_up_big: float
    p_down_big: float
    lo: float  # нижняя граница ~68% диапазона
    hi: float


def lognormal_probs(price: float, sigma: float, days: int, thr: float = THRESHOLD) -> Probs:
    """Безарбитражная логнормальная модель с нулевым дрейфом."""
    t = days / TRADING_DAYS
    s = sigma * math.sqrt(t)
    mu = -0.5 * s * s  # медиана чуть ниже текущей цены — эффект волатильности

    def p_above(k: float) -> float:
        return 1 - norm_cdf((math.log(k / price) - mu) / s)

    return Probs(
        days=days,
        p_up=p_above(price),
        p_up_big=p_above(price * (1 + thr)),
        p_down_big=1 - p_above(price * (1 - thr)),
        lo=price * math.exp(mu - s),
        hi=price * math.exp(mu + s),
    )


def historical_probs(close: pd.Series, price: float, days: int, thr: float = THRESHOLD) -> Probs | None:
    """Частоты по скользящим окнам за доступную историю (до 2 лет)."""
    c = close.dropna().tail(2 * TRADING_DAYS)
    if len(c) < days + 60:
        return None
    ret = (c.shift(-days) / c - 1).dropna()
    lo, hi = np.percentile(ret, [16, 84])
    return Probs(
        days=days,
        p_up=float((ret > 0).mean()),
        p_up_big=float((ret >= thr).mean()),
        p_down_big=float((ret <= -thr).mean()),
        lo=price * (1 + lo),
        hi=price * (1 + hi),
    )


@dataclass
class ImpliedVol:
    iv: float
    expiry: str
    source: str  # "опционы" или "история (опционы недоступны)"


def implied_vol(ticker, price: float, hv: float, target_days: int = 30) -> ImpliedVol:
    """ATM-волатильность из опционной цепочки; при плохих данных — историческая."""
    try:
        exps = list(ticker.options or [])
        today = datetime.now(timezone.utc).date()
        cands = []
        for e in exps:
            d = (datetime.strptime(e, "%Y-%m-%d").date() - today).days
            if d >= 7:
                cands.append((abs(d - target_days), e))
        if cands:
            exp = min(cands)[1]
            ch = ticker.option_chain(exp)
            ivs = []
            for side in (ch.calls, ch.puts):
                if side is None or side.empty:
                    continue
                row = side.iloc[(side["strike"] - price).abs().argsort()[:1]]
                v = float(row["impliedVolatility"].iloc[0])
                if 0.05 < v < 3.0:
                    ivs.append(v)
            if ivs:
                return ImpliedVol(float(np.mean(ivs)), exp, "опционы")
    except Exception:
        pass
    return ImpliedVol(hv, "", "история (опционы недоступны)")


# ---------- новости ----------

@dataclass
class NewsItem:
    date: str
    title: str
    link: str
    source: str
    primary: bool  # первоисточник (SEC / компания)
    kz: bool = False  # казахстанское СМИ


SEC_FEED = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000924805"
            "&type=&dateb=&owner=include&count=20&output=atom")
GNEWS_FEED = "https://news.google.com/rss/search?q=%22Freedom+Holding%22+OR+FRHC&hl=en-US&gl=US&ceid=US:en"
KZ_SITES = ("kursiv.media", "forbes.kz", "tengrinews.kz", "lsm.kz", "inbusiness.kz",
            "kapital.kz", "zakon.kz", "informburo.kz", "ranking.kz", "dknews.kz")
KZ_QUERY = ('(Freedom OR Фридом OR Турлов OR FRHC) ('
            + " OR ".join(f"site:{d}" for d in KZ_SITES) + ")")
KZ_FEED = ("https://news.google.com/rss/search?q=" + quote(KZ_QUERY)
           + "&hl=ru&gl=KZ&ceid=KZ:ru")
KZ_RELEVANT = ("freedom", "фридом", "турлов", "frhc")
LAWFIRM_WORDS = ("investigation", "investigating", "berger montague", "shareholder alert", "class action", "investor alert", "investors who", "deadline",
                 "rosen", "pomerantz", "bfa law", "faruqi", "glancy", "hagens", "kaplan fox", "levi & korsinsky")


def _gnews(url: str, kz: bool, need: int, must: tuple[str, ...] = ()) -> list[NewsItem]:
    import feedparser

    out: list[NewsItem] = []
    seen = set()
    for e in feedparser.parse(url).entries:
        title = e.get("title", "")
        low = title.lower()
        if any(w in low for w in LAWFIRM_WORDS):
            continue  # реклама юрфирм — не новость
        if must and not any(w in low for w in must):
            continue  # не про Freedom
        key = low[:60]
        if key in seen:
            continue
        seen.add(key)
        dt = e.get("published_parsed")
        date = datetime(*dt[:6]).strftime("%Y-%m-%d") if dt else ""
        src = e.get("source", {}).get("title", "СМИ") if isinstance(e.get("source"), dict) else "СМИ"
        out.append(NewsItem(date, title, e.get("link", ""), src, False, kz))
        if len(out) >= need:
            break
    return out


def fetch_news(user_agent: str, limit: int = 6, limit_kz: int = 4) -> list[NewsItem]:
    import feedparser
    import requests

    world: list[NewsItem] = []
    try:
        r = requests.get(SEC_FEED, headers={"User-Agent": user_agent}, timeout=20)
        for e in feedparser.parse(r.content).entries[:5]:
            world.append(NewsItem((e.get("updated") or "")[:10], e.get("title", ""), e.get("link", ""), "SEC EDGAR", True))
    except Exception:
        pass
    try:
        world += _gnews(GNEWS_FEED, False, limit + 5)
    except Exception:
        pass
    kz: list[NewsItem] = []
    try:
        kz = _gnews(KZ_FEED, True, limit_kz + 6, KZ_RELEVANT)
    except Exception:
        pass
    world.sort(key=lambda x: x.date, reverse=True)
    kz.sort(key=lambda x: x.date, reverse=True)
    return world[:limit] + kz[:limit_kz]


# ---------- сборка отчёта ----------

def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def fmt_probs(title: str, p: Probs) -> str:
    return (f"<b>{title}</b>\n"
            f"  выше текущей цены: <b>{pct(p.p_up)}</b> · ниже: <b>{pct(1 - p.p_up)}</b>\n"
            f"  рост на +{THRESHOLD*100:.0f}% и больше: {pct(p.p_up_big)}\n"
            f"  падение на −{THRESHOLD*100:.0f}% и больше: {pct(p.p_down_big)}\n"
            f"  вероятный диапазон (~2 из 3 случаев): {p.lo:.0f}–{p.hi:.0f} $")


def build_report(symbol: str, df: pd.DataFrame, iv: ImpliedVol, info: dict,
                 news: list[NewsItem] | None, section: str = "full") -> str:
    t = technicals(df)
    close = df["Close"]
    out = []
    head = (f"📊 <b>{escape(symbol)}</b> · {df.index[-1]:%d.%m.%Y}\n"
            f"Цена: <b>{t.price:.2f} $</b> ({t.change_pct:+.2f}% за день)\n"
            f"52 недели: {t.low52:.2f} – {t.high52:.2f} $")
    out.append(head)

    if section in ("full", "tech"):
        def rel(s):
            return "—" if s is None else f"{s:.2f} ({'выше' if t.price > s else 'ниже'})"
        pe = info.get("trailingPE")
        mcap = info.get("marketCap")
        tech = (f"\n📈 <b>Техника</b>\n"
                f"Тренд: <b>{t.trend}</b>\n"
                f"SMA20: {rel(t.sma20)} · SMA50: {rel(t.sma50)} · SMA200: {rel(t.sma200)}\n"
                f"RSI(14): {t.rsi14:.0f} · Волатильность (60 дн., год.): {t.hv60*100:.0f}%")
        if pe or mcap:
            tech += "\n" + " · ".join(x for x in [f"P/E: {pe:.1f}" if pe else "", f"Капитализация: {mcap/1e9:.2f} млрд $" if mcap else ""] if x)
        if t.notes:
            tech += "\n⚡ " + "\n⚡ ".join(escape(n) for n in t.notes)
        out.append(tech)

    if section in ("full", "prob"):
        src = f"IV {iv.iv*100:.0f}%" + (f", экспирация {iv.expiry}" if iv.expiry else "") + f" — {iv.source}"
        block = [f"\n🎲 <b>Вероятности движения</b>\n<i>Модель рынка ({escape(src)})</i>"]
        for name, d in HORIZONS:
            block.append(fmt_probs(f"Через {name}:", lognormal_probs(t.price, iv.iv, d)))
        block.append("\n<i>По истории за 2 года (как часто так было):</i>")
        for name, d in HORIZONS:
            hp = historical_probs(close, t.price, d)
            if hp:
                block.append(fmt_probs(f"За {name}:", hp))
        block.append("<i>Шансы около 50/50 по направлению — это нормально: рынок не даёт "
                     "надёжного прогноза «вверх/вниз». Полезная часть — размер возможного разброса. "
                     "Модель не учитывает внезапные события (решение суда по иску SEC и т.п.).</i>")
        out.append("\n".join(block))

    if section in ("full", "news") and news is not None:
        if news:
            lines = ["\n📰 <b>Новости</b> (✅ первоисточник, 📎 мировые СМИ, 🇰🇿 казахстанские СМИ; реклама юрфирм отфильтрована)"]
            for n in news:
                mark = "✅" if n.primary else "🇰🇿" if n.kz else "📎"
                title = escape(n.title)
                link = n.link if n.link.startswith(("https://", "http://")) else ""
                lines.append(f"{mark} {n.date} — " + (f'<a href="{escape(link)}">{title}</a>' if link else title)
                             + f" <i>({escape(n.source)})</i>")
            out.append("\n".join(lines))
        else:
            out.append("\n📰 Новости сейчас не удалось загрузить.")

    out.append("\n<i>Котировки с задержкой (Yahoo Finance). Это аналитика, а не инвестиционная рекомендация.</i>")
    return "\n".join(out)
