"""
sentiment.py
------------
Lexicon-based financial sentiment scoring, aggregated across sources
(news, Twitter/X, Reddit, analyst reports).

Every score is computed from the text of the headlines. Pass real headlines with
`analyze(ticker, headlines_by_source={...})` (for example from NewsAPI, the
Twitter API v2 or PRAW for Reddit). If none are passed, the analyzer generates
**simulated** demo headlines and marks the result with `simulated=True`.
"""

import re
import hashlib
from dataclasses import dataclass

import numpy as np


# ─────────────────────────────────────────────────── Financial lexicon ───────

POSITIVE_WORDS = {
    "beat", "beats", "surge", "surged", "surges", "jump", "jumped", "rally", "rallied",
    "gain", "gains", "growth", "grew", "strong", "stronger", "upgrade",
    "upgraded", "upgrades", "outperform", "buy", "bullish", "record", "profit", "profits",
    "upside", "positive", "optimistic", "promising", "momentum",
    "robust", "solid", "expansion", "expands", "dividend", "breakout", "raised", "raises",
    "exceed", "exceeds", "exceeded", "boost", "boosted", "recovery", "recover",
}

NEGATIVE_WORDS = {
    "miss", "misses", "missed", "drop", "dropped", "drops", "fall", "fell", "decline",
    "declined", "weak", "weaker", "downgrade", "downgraded", "underperform",
    "sell", "bearish", "loss", "losses", "concern", "warning", "risk",
    "negative", "pessimistic", "cut", "cuts", "reduce", "reduced", "reduces", "below",
    "disappoint", "disappoints", "disappointed", "disappointing", "layoff", "layoffs",
    "investigation", "lawsuit", "recall", "crash", "crashes", "debt", "intensifies",
}

INTENSIFIERS = {"very", "extremely", "significantly", "sharply", "highly",
                "massively", "dramatically"}

NEGATIONS = {"not", "no", "never", "without", "despite", "isn't", "wasn't", "didn't", "doesn't"}


def lexicon_score(text: str) -> float:
    """Sentiment of one text in [0, 1]: 0 = very negative, 0.5 = neutral, 1 = very positive.

    * Intensifiers ("sharply") weigh the next sentiment word 1.5x.
    * A negation ("not", "despite") flips the polarity of a sentiment word within
      the next 3 words, so "not strong" counts as negative.
    """
    words = re.findall(r"[a-z']+", text.lower())
    pos = neg = 0.0
    weight = 1.0
    negate_left = 0
    for word in words:
        if word in NEGATIONS:
            negate_left = 3
            continue
        if word in INTENSIFIERS:
            weight = 1.5
            continue
        polarity = 1 if word in POSITIVE_WORDS else (-1 if word in NEGATIVE_WORDS else 0)
        if polarity:
            if negate_left > 0:
                polarity = -polarity
                negate_left = 0
            if polarity > 0:
                pos += weight
            else:
                neg += weight
            weight = 1.0
        if negate_left > 0:
            negate_left -= 1
    total = pos + neg
    return 0.5 if total == 0 else pos / total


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
        "{t} growth not strong enough to offset rising debt",
    ],
}

# Demo-only assumption: how positive the simulated news flow is for each ticker
_SIMULATED_BIAS = {"AAPL": 0.65, "MSFT": 0.70, "GOOGL": 0.55,
                   "TSLA": 0.40, "AMZN": 0.60, "NVDA": 0.75}


def _seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def simulate_headlines(ticker: str, source: str, n: int = 20, day: int = 0) -> list[str]:
    """Deterministic demo headlines for one ticker, source and day (not real news)."""
    rng = np.random.default_rng(_seed(ticker, source, day))
    bias = _SIMULATED_BIAS.get(ticker, 0.55)
    headlines = []
    for _ in range(n):
        roll = rng.random()
        if roll < bias:
            pool = _HEADLINE_TEMPLATES["bullish"]
        elif roll < bias + 0.25:
            pool = _HEADLINE_TEMPLATES["neutral"]
        else:
            pool = _HEADLINE_TEMPLATES["bearish"]
        headlines.append(rng.choice(pool).format(t=ticker))
    return headlines


# ─────────────────────────────────────────────── Aggregated scorer ────────────

@dataclass
class SentimentResult:
    ticker: str
    composite: float          # [0, 1], weighted average of the source scores
    label: str                # Bullish / Neutral / Bearish
    sources: dict             # source -> mean headline score
    headlines: list[str]      # sample headlines
    trend: list[float]        # daily composite scores, oldest first
    simulated: bool           # True when demo headlines were used


class SentimentAnalyzer:
    # Hand-picked weights: professional sources count more than social media.
    # A data-driven alternative is to weight each source by how well its
    # sentiment has predicted next-day returns in the past.
    SOURCE_WEIGHTS = {
        "News headlines":  0.35,
        "Twitter/X":       0.20,
        "Reddit":          0.15,
        "Analyst reports": 0.30,
    }

    def _composite(self, sources: dict) -> float:
        w = {s: self.SOURCE_WEIGHTS[s] for s in sources}
        total = sum(w.values())
        return round(sum(sources[s] * w[s] for s in sources) / total, 3)

    @staticmethod
    def _label(score: float) -> str:
        return "Bullish" if score > 0.60 else ("Bearish" if score < 0.40 else "Neutral")

    def analyze(self, ticker: str, headlines_by_source: dict | None = None,
                days: int = 30) -> SentimentResult:
        """Score each source's headlines and combine them into one composite score.

        headlines_by_source: {source name: [headline, ...]}; source names must be
        keys of SOURCE_WEIGHTS. If None, simulated demo headlines are used and a
        daily trend over the last `days` days is computed from simulated news.
        """
        simulated = headlines_by_source is None
        if simulated:
            headlines_by_source = {s: simulate_headlines(ticker, s, n=20)
                                   for s in self.SOURCE_WEIGHTS}
        unknown = set(headlines_by_source) - set(self.SOURCE_WEIGHTS)
        if unknown:
            raise ValueError(f"Unknown sources: {unknown}")

        sources = {s: round(float(np.mean([lexicon_score(h) for h in hl])), 3)
                   for s, hl in headlines_by_source.items() if hl}
        composite = self._composite(sources)

        if simulated:
            trend = []
            for d in range(days - 1, -1, -1):          # oldest day first
                daily = {s: float(np.mean([lexicon_score(h)
                                           for h in simulate_headlines(ticker, s, n=5, day=d + 1)]))
                         for s in self.SOURCE_WEIGHTS}
                trend.append(self._composite(daily))
        else:
            trend = [composite]

        sample = [h for hl in headlines_by_source.values() for h in hl][:8]
        return SentimentResult(ticker=ticker, composite=composite,
                               label=self._label(composite), sources=sources,
                               headlines=sample, trend=trend, simulated=simulated)
