"""
sentiment.py
------------
Sentiment scoring via a lightweight lexicon-based approach and simulated
multi-source aggregation (News, Twitter/X, Reddit, Analyst reports).

In a production capstone, replace `_fetch_headlines()` with calls to:
  - NewsAPI (news), Twitter API v2 (tweets), PRAW (reddit), Refinitiv (analyst)
"""

import re
import math
import hashlib
import numpy as np
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────── Financial lexicon ───────

POSITIVE_WORDS = {
    "beat", "beats", "surge", "surged", "jump", "jumped", "rally", "rallied",
    "gain", "gains", "growth", "grew", "strong", "stronger", "upgrade",
    "upgraded", "outperform", "buy", "bullish", "record", "profit", "profits",
    "revenue", "upside", "positive", "optimistic", "promising", "momentum",
    "robust", "solid", "expansion", "dividend", "breakout", "target", "raised",
    "exceed", "exceeds", "exceeded", "boost", "boosted", "recovery", "recover",
}

NEGATIVE_WORDS = {
    "miss", "misses", "missed", "drop", "dropped", "fall", "fell", "decline",
    "declined", "weak", "weaker", "downgrade", "downgraded", "underperform",
    "sell", "bearish", "loss", "losses", "concern", "warning", "risk",
    "negative", "pessimistic", "cut", "cuts", "reduce", "reduced", "below",
    "disappoint", "disappoints", "disappointed", "layoff", "layoffs",
    "investigation", "lawsuit", "recall", "crash", "crashes", "debt",
}

INTENSIFIERS = {"very", "extremely", "significantly", "sharply", "highly",
                "massively", "dramatically"}


def lexicon_score(text: str) -> float:
    """Returns sentiment score in [0, 1], 0.5 = neutral."""
    words    = re.findall(r"\b[a-z]+\b", text.lower())
    pos = neg = 0
    intensify = 1.0
    for word in words:
        if word in INTENSIFIERS:
            intensify = 1.5
            continue
        if word in POSITIVE_WORDS:
            pos += intensify
        elif word in NEGATIVE_WORDS:
            neg += intensify
        intensify = 1.0
    total = pos + neg
    if total == 0:
        return 0.5
    return pos / total


# ─────────────────────────────────────────────── Simulated headlines ─────────

_HEADLINE_TEMPLATES = {
    "bullish": [
        "{t} beats Q3 earnings estimates by 12%, raises guidance",
        "{t} surges after record revenue report; analysts upgrade to Buy",
        "{t} momentum strong as institutional buying accelerates",
        "{t} expands AI division; product launch exceeds expectations",
        "{t} stock rallied on robust demand data and positive macro outlook",
    ],
    "neutral": [
        "{t} reports in-line earnings; management cautious on next quarter",
        "{t} CEO to speak at investor conference next week",
        "{t} maintains guidance despite mixed macro environment",
        "{t} announces strategic review; analysts await clarity",
    ],
    "bearish": [
        "{t} misses revenue targets as competition intensifies",
        "{t} drops after disappointing product sales data released",
        "{t} faces regulatory investigation; analyst cuts price target",
        "{t} layoffs announced as company reduces operating costs",
    ],
}


def _ticker_seed(ticker: str) -> int:
    return int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16)


def _fetch_headlines(ticker: str, n: int = 20) -> list[str]:
    """Deterministic headline simulation keyed on ticker."""
    rng = np.random.default_rng(_ticker_seed(ticker))
    sentiment_bias = {"AAPL": 0.65, "MSFT": 0.70, "GOOGL": 0.55,
                      "TSLA": 0.40, "AMZN": 0.60, "NVDA": 0.75}.get(ticker, 0.55)

    headlines = []
    for _ in range(n):
        roll = rng.random()
        if roll < sentiment_bias:
            pool = _HEADLINE_TEMPLATES["bullish"]
        elif roll < sentiment_bias + 0.25:
            pool = _HEADLINE_TEMPLATES["neutral"]
        else:
            pool = _HEADLINE_TEMPLATES["bearish"]
        hl = rng.choice(pool).format(t=ticker)
        headlines.append(hl)
    return headlines


# ─────────────────────────────────────────────── Aggregated scorer ────────────

@dataclass
class SentimentResult:
    ticker: str
    composite: float          # [0, 1]
    label: str                # Bullish / Neutral / Bearish
    sources: dict             # source → score
    headlines: list[str]
    trend: list[float]        # 30-day daily scores


class SentimentAnalyzer:
    SOURCE_WEIGHTS = {
        "News headlines":  0.35,
        "Twitter/X":       0.20,
        "Reddit":          0.15,
        "Analyst reports": 0.30,
    }

    def analyze(self, ticker: str, days: int = 30) -> SentimentResult:
        rng  = np.random.default_rng(_ticker_seed(ticker) + 1)
        hl   = _fetch_headlines(ticker, n=30)
        base = np.mean([lexicon_score(h) for h in hl])

        # Per-source scores with slight noise
        offsets = {"News headlines": 0.03, "Twitter/X": -0.07,
                   "Reddit": -0.10, "Analyst reports": 0.08}
        sources = {}
        for src, off in offsets.items():
            noise = rng.uniform(-0.04, 0.04)
            sources[src] = round(float(np.clip(base + off + noise, 0.05, 0.98)), 3)

        composite = round(
            sum(sources[s] * w for s, w in self.SOURCE_WEIGHTS.items()), 3
        )

        # 30-day trend (random walk around composite)
        trend = [composite]
        for _ in range(days - 1):
            step = rng.normal(0, 0.04)
            trend.append(round(float(np.clip(trend[-1] + step, 0.05, 0.98)), 3))

        label = ("Bullish" if composite > 0.60
                 else "Bearish" if composite < 0.40
                 else "Neutral")

        return SentimentResult(
            ticker=ticker,
            composite=composite,
            label=label,
            sources=sources,
            headlines=hl[:8],
            trend=trend,
        )
