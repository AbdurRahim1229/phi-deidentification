"""Detecting protected health information in clinical free text.

Clinical notes are where the identifiers hide. A structured field can be
dropped by name; a discharge summary mentions the patient, their doctor, their
employer, their street and the date of their operation in prose, and any of
those can re-identify them.

This is a rule and gazetteer system rather than a learned model, for a reason
worth stating: a de-identifier has to be *auditable*. A compliance officer can
read a regular expression and a name list and say what it will and will not
catch. They cannot do that with a set of weights, and "the model missed it" is
not an answer anyone accepts after a breach.

The honest limits are in `LIMITATIONS` and are repeated in the report, because
the failure mode of this whole category of tool is a user believing the output
is safe when it is only safer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# HIPAA Safe Harbor names eighteen identifier categories. These are the ones
# that appear in free text; the rest live in structured fields.
CATEGORIES = [
    "NAME", "DATE", "PHONE", "EMAIL", "MRN", "SSN", "ADDRESS", "ZIP",
    "AGE_OVER_89", "URL", "IP", "DEVICE_ID", "ACCOUNT", "LICENCE",
]

LIMITATIONS = [
    "Names are matched against a gazetteer plus title and context cues. A name "
    "that is neither in the list nor introduced by a cue will be missed.",
    "This does not detect identifiers implied by combination - a rare "
    "diagnosis plus a small town identifies a person with no explicit "
    "identifier present.",
    "Non-English text and transliterated names are not covered.",
    "Output is de-identified, not anonymous. Re-identification remains "
    "possible against an auxiliary dataset.",
]


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    category: str
    text: str
    rule: str = ""
    confidence: float = 1.0

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end

    def __len__(self):
        return self.end - self.start


# --------------------------------------------------------------- patterns ---
# Ordered: the first rule to claim a span wins, so specific beats general.
PATTERNS = [
    ("SSN", r"\b\d{3}-\d{2}-\d{4}\b", "ssn-dashed"),
    ("SSN", r"\bSSN[:# ]{0,3}\d{9}\b", "ssn-labelled"),
    ("MRN", r"\b(?:MRN|MR|Medical\s+Record(?:\s+Number)?)[:.#\s]{0,4}\d{4,12}\b",
     "mrn-labelled"),
    ("MRN", r"\b[A-Z]{2,4}\d{6,10}\b", "mrn-prefixed"),
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "email"),
    ("URL", r"\bhttps?://\S+|\bwww\.[A-Za-z0-9.-]+\.[A-Za-z]{2,}\S*", "url"),
    ("IP", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "ipv4"),
    ("PHONE", r"\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b", "phone-parenthesised"),
    ("PHONE", r"\b(?:\+?\d{1,3}[-.\s]?)?\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
     "phone-separated"),
    ("PHONE", r"\b(?:phone|tel|mobile|cell)[:.\s]{1,3}\+?[\d\s().-]{7,}\b",
     "phone-labelled"),
    ("ACCOUNT", r"\b(?:account|acct)[:.#\s]{0,4}\d{6,}\b", "account"),
    ("LICENCE", r"\b(?:licen[cs]e|DEA|NPI)[:.#\s]{0,4}[A-Z0-9]{6,}\b", "licence"),
    ("DEVICE_ID", r"\b(?:serial|device|implant)[:.#\s]{0,4}[A-Z0-9-]{6,}\b",
     "device"),
    ("ZIP", r"\b\d{5}(?:-\d{4})?\b(?=\s*(?:$|[,.]|\s))", "zip"),
    ("DATE",
     r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b",
     "date-numeric"),
    ("DATE",
     r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}"
     r"(?:,\s*\d{4})?\b",
     "date-month-name"),
    ("DATE",
     r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
     r"\.?\s+\d{4}\b",
     "date-day-first"),
    ("AGE_OVER_89", r"\b(?:9\d|1\d{2})[-\s]?(?:year|yr)s?[-\s]?old\b",
     "age-over-89"),
    ("AGE_OVER_89", r"\bage[d]?\s+(?:9\d|1\d{2})\b", "age-over-89-labelled"),
    ("ADDRESS",
     r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){0,3}"
     r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Boulevard|Blvd|Drive|Dr|Way)\b\.?",
     "street-address"),
]

# Titles that introduce a name.
TITLES = r"(?:Dr|Doctor|Mr|Mrs|Ms|Miss|Prof|Professor|Nurse|Sr|Jr)"

# Phrases that introduce a patient name in a clinical note.
NAME_CUES = (r"(?:patient(?:'s)?\s+name|name\s+is|admitted|discharged|"
             r"seen\s+by|referred\s+by|attending|signed|dictated\s+by|"
             r"presented|reviewed\s+by)")

DEFAULT_GAZETTEER = {
    "rahim", "fatima", "karim", "nusrat", "imran", "ayesha", "tanvir",
    "sadia", "rafiq", "nadia", "ahmed", "hossain", "islam", "khan",
    "rahman", "chowdhury", "sultana", "begum", "uddin", "akter",
    "smith", "jones", "patel", "garcia", "chen", "kim", "okafor",
    "silva", "novak", "haddad", "moreau", "rossi",
}

# Words that look like names but are clinical vocabulary. Without this the
# detector redacts the diagnosis, which destroys the note's usefulness.
CLINICAL_STOPWORDS = {
    "patient", "history", "chest", "heart", "lung", "liver", "kidney",
    "normal", "abnormal", "acute", "chronic", "left", "right", "bilateral",
    "anterior", "posterior", "diabetes", "hypertension", "pneumonia",
    "fracture", "carcinoma", "melanoma", "sepsis", "asthma", "copd",
    "mri", "ct", "xray", "ultrasound", "biopsy", "discharge", "admission",
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
}


def _regex_spans(text) -> list:
    spans = []
    for category, pattern, rule in PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            spans.append(Span(match.start(), match.end(), category,
                              match.group(0), rule))
    return spans


def _name_spans(text, gazetteer) -> list:
    spans = []

    # Title followed by one or two capitalised words.
    for match in re.finditer(TITLES + r"\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                             text):
        spans.append(Span(match.start(1), match.end(1), "NAME",
                          match.group(1), "title-cue"))

    # A cue phrase followed by a capitalised name.
    for match in re.finditer(NAME_CUES + r"[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                             text, flags=re.IGNORECASE):
        candidate = match.group(1)
        if candidate.lower().split()[0] not in CLINICAL_STOPWORDS:
            spans.append(Span(match.start(1), match.end(1), "NAME",
                              candidate, "context-cue"))

    # Gazetteer match on a capitalised token.
    for match in re.finditer(r"\b[A-Z][a-z]{2,}\b", text):
        word = match.group(0)
        lowered = word.lower()
        if lowered in CLINICAL_STOPWORDS:
            continue
        if lowered in gazetteer:
            spans.append(Span(match.start(), match.end(), "NAME", word,
                              "gazetteer", confidence=0.9))

    # Surname-comma-forename, the header format in most note systems.
    for match in re.finditer(r"\b([A-Z][a-z]+),\s*([A-Z][a-z]+)\b", text):
        if match.group(1).lower() in CLINICAL_STOPWORDS:
            continue
        spans.append(Span(match.start(), match.end(), "NAME",
                          match.group(0), "surname-comma"))

    return spans


def resolve_overlaps(spans) -> list:
    """Keep the longest span where two rules claim overlapping text.

    Longest-wins because a partial redaction is worse than either alternative:
    redacting `4471029` out of `MRN 4471029` leaves the label behind, and
    leaving half a date leaves half a date.
    """
    ordered = sorted(spans, key=lambda s: (-len(s), s.start))
    kept = []
    for span in ordered:
        if not any(span.overlaps(other) for other in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)


def detect(text, gazetteer=None, categories=None) -> list:
    """Find every PHI span in `text`."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    gazetteer = {g.lower() for g in (gazetteer
                                     if gazetteer is not None
                                     else DEFAULT_GAZETTEER)}
    if categories is not None:
        unknown = set(categories) - set(CATEGORIES)
        if unknown:
            raise ValueError("unknown categories: %s" % sorted(unknown))

    spans = _regex_spans(text) + _name_spans(text, gazetteer)
    if categories is not None:
        spans = [s for s in spans if s.category in categories]
    return resolve_overlaps(spans)
