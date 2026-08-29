"""Redaction, and the choice of what to put in the hole.

Three strategies, and the difference between them is not cosmetic:

  MASK      replace with `[NAME]`. Safe, and destroys the sentence structure
            that a downstream NLP model relies on.
  SURROGATE replace with a *plausible different* value of the same type -
            "Karim Ahmed" becomes "Daniel Foster", a date shifts consistently.
            Keeps the text readable and keeps downstream models working, and
            is what the i2b2 de-identification track recommends.
  REMOVE    delete the span. Shortest output, worst readability.

Surrogates carry a specific risk worth naming: a reader cannot tell a surrogate
from a real value, so a *missed* identifier sitting next to a surrogate looks
equally fake and stops being questioned. That is why `deidentify` returns the
residual-risk report alongside the text rather than just the text.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from .detect import CATEGORIES, LIMITATIONS, detect

SURROGATE_NAMES = [
    "Daniel Foster", "Marie Lambert", "Peter Nagy", "Anna Kovacs",
    "Thomas Reed", "Clara Bennett", "Victor Marsh", "Elena Duarte",
    "Owen Whitfield", "Iris Calloway",
]

SURROGATE_STREETS = ["12 Elm Street", "48 Cedar Road", "7 Maple Lane",
                     "233 Birch Avenue", "91 Willow Drive"]


@dataclass
class RedactionReport:
    n_spans: int
    by_category: dict = field(default_factory=dict)
    strategy: str = "mask"
    characters_redacted: int = 0
    characters_total: int = 0
    residual_risk: list = field(default_factory=list)
    limitations: list = field(default_factory=lambda: list(LIMITATIONS))

    @property
    def redaction_rate(self) -> float:
        return (self.characters_redacted / self.characters_total
                if self.characters_total else 0.0)

    def __str__(self):
        lines = ["%d identifiers redacted (%s), %.1f%% of characters"
                 % (self.n_spans, self.strategy, 100 * self.redaction_rate)]
        for category, count in sorted(self.by_category.items(),
                                      key=lambda kv: -kv[1]):
            lines.append("  %-14s %d" % (category, count))
        if self.residual_risk:
            lines.append("residual risk:")
            lines.extend("  ! " + r for r in self.residual_risk)
        lines.append("this output is de-identified, not anonymous")
        return "\n".join(lines)


def _surrogate(span, salt):
    """Deterministic replacement of the same type as the original."""
    digest = hashlib.sha256((str(salt) + "|" + span.text.lower()).encode())
    index = int.from_bytes(digest.digest()[:4], "big")

    if span.category == "NAME":
        return SURROGATE_NAMES[index % len(SURROGATE_NAMES)]
    if span.category == "ADDRESS":
        return SURROGATE_STREETS[index % len(SURROGATE_STREETS)]
    if span.category == "DATE":
        return _shift_date_text(span.text, (index % 730) - 365)
    if span.category == "PHONE":
        return "(%03d) %03d-%04d" % (200 + index % 700, index % 1000,
                                     index % 10000)
    if span.category == "EMAIL":
        return "person%04d@example.org" % (index % 10000)
    if span.category == "ZIP":
        return "%05d" % (10000 + index % 80000)
    if span.category in {"MRN", "ACCOUNT", "DEVICE_ID", "LICENCE"}:
        return "%s%08d" % (span.category[:3], index % 100000000)
    if span.category == "SSN":
        return "%03d-%02d-%04d" % (index % 900, index % 100, index % 10000)
    if span.category == "AGE_OVER_89":
        return "90 or older"
    if span.category == "IP":
        return "10.%d.%d.%d" % (index % 256, (index >> 8) % 256,
                                (index >> 16) % 256)
    if span.category == "URL":
        return "https://example.org/redacted"
    return "[%s]" % span.category


def _shift_date_text(text, days):
    """Shift a date found in prose, keeping its original written format."""
    import datetime as dt

    formats = ["%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d", "%d-%m-%Y",
               "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y",
               "%b %d", "%B %d"]
    cleaned = text.strip().rstrip(".")
    for fmt in formats:
        try:
            parsed = dt.datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
        shifted = parsed + dt.timedelta(days=days)
        try:
            return shifted.strftime(fmt)
        except ValueError:
            return "[DATE]"
    return "[DATE]"


def redact(text, spans, strategy="mask", salt="default-salt") -> str:
    """Apply redaction, working right to left so offsets stay valid."""
    if strategy not in {"mask", "surrogate", "remove"}:
        raise ValueError("strategy must be mask, surrogate or remove")

    out = text
    for span in sorted(spans, key=lambda s: -s.start):
        if strategy == "mask":
            replacement = "[%s]" % span.category
        elif strategy == "remove":
            replacement = ""
        else:
            replacement = _surrogate(span, salt)
        out = out[:span.start] + replacement + out[span.end:]
    return out


def residual_risk(text, spans) -> list:
    """What might still be identifying after redaction.

    Not a guarantee of anything - it is a checklist that fires on the patterns
    that most often survive a rule-based pass, so a reviewer knows where to
    look rather than trusting the output wholesale.
    """
    risks = []
    found = {s.category for s in spans}

    if re.search(r"\b(?:hospital|clinic|centre|center|ward)\b", text,
                 re.IGNORECASE):
        risks.append("an institution is named; combined with a date it "
                     "narrows the population sharply")
    if re.search(r"\b(?:rare|unusual|first\s+reported|only\s+case)\b", text,
                 re.IGNORECASE) and "DATE" in found:
        risks.append("a rarity claim plus a date can identify a patient with "
                     "no explicit identifier present")
    if re.search(r"\b(?:employed|works?\s+(?:at|as)|occupation)\b", text,
                 re.IGNORECASE):
        risks.append("an occupation or employer is mentioned; both are "
                     "quasi-identifiers")
    if re.search(r"\b(?:twin|triplet|quadruplet)\b", text, re.IGNORECASE):
        risks.append("multiple-birth status is highly identifying")
    remaining = re.findall(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b", text)
    if remaining:
        risks.append("%d capitalised word pair(s) remain and were not matched "
                     "as names; review them" % len(remaining))
    return risks


def deidentify(text, strategy="surrogate", gazetteer=None, salt="default-salt",
               categories=None):
    """Detect, redact and report. Returns (clean_text, RedactionReport)."""
    spans = detect(text, gazetteer=gazetteer, categories=categories)
    clean = redact(text, spans, strategy=strategy, salt=salt)

    by_category = {}
    for span in spans:
        by_category[span.category] = by_category.get(span.category, 0) + 1

    report = RedactionReport(
        n_spans=len(spans),
        by_category=by_category,
        strategy=strategy,
        characters_redacted=sum(len(s) for s in spans),
        characters_total=len(text),
        residual_risk=residual_risk(clean, spans),
    )
    return clean, report
