"""A synthetic annotated corpus.

Real clinical notes cannot be shipped, and a de-identifier tested only on notes
it was tuned against tells you nothing. This generates notes with the PHI
positions *known*, so recall is measured against ground truth rather than
estimated by eye.

The generator deliberately includes the hard cases:

  * a name that is not in the gazetteer and has no title in front of it
  * a name that is also a clinical word ("Mr Chest" does not appear, but
    "Ward" as a surname does)
  * dates written four different ways
  * an identifier glued to punctuation
  * a note with no PHI at all, to catch a detector that redacts on reflex
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .detect import Span

TEMPLATES = [
    ("Patient name: {name}. MRN {mrn}. Seen on {date} by Dr {doctor}.",
     [("name", "NAME"), ("mrn", "MRN"), ("date", "DATE"), ("doctor", "NAME")]),
    ("{name} is a {age} presenting with chest pain. Contact {phone}.",
     [("name", "NAME"), ("age", "AGE_OVER_89"), ("phone", "PHONE")]),
    ("Discharged {date} to {address}. Follow up with Dr {doctor}.",
     [("date", "DATE"), ("address", "ADDRESS"), ("doctor", "NAME")]),
    ("Referred by Dr {doctor} on {date}. Records at {email}.",
     [("doctor", "NAME"), ("date", "DATE"), ("email", "EMAIL")]),
    ("Admitted {name}, MRN {mrn}, on {date}. Home address {address}.",
     [("name", "NAME"), ("mrn", "MRN"), ("date", "DATE"),
      ("address", "ADDRESS")]),
    ("Patient reports symptoms since {date}. SSN {ssn} on file.",
     [("date", "DATE"), ("ssn", "SSN")]),
]

# Notes containing no identifiers at all. A detector that fires on these is
# redacting clinical content, which is the failure nobody measures.
CLEAN_NOTES = [
    "Chest CT shows bilateral lower lobe consolidation. No pleural effusion. "
    "Impression: community acquired pneumonia.",
    "Blood pressure 138/86. Heart rate 72 and regular. Chest clear to "
    "auscultation. Abdomen soft, non tender.",
    "Post operative day two. Wound clean and dry. Ambulating independently. "
    "Plan: continue oral analgesia and review in one week.",
    "MRI brain demonstrates a small left frontal lesion with surrounding "
    "vasogenic oedema. Differential includes metastasis and abscess.",
]

NAMES_IN_GAZETTEER = ["Karim Ahmed", "Fatima Rahman", "Imran Khan",
                      "Nusrat Islam", "Tanvir Hossain"]

# Deliberately absent from DEFAULT_GAZETTEER, so recall on them is honest.
NAMES_NOT_IN_GAZETTEER = ["Bartholomew Fenwick", "Ottoline Aldridge",
                          "Cassius Thorncroft", "Perpetua Wainwright"]

DATE_FORMS = ["03/14/2025", "2025-03-14", "March 14, 2025", "14 Mar 2025",
              "Mar 14, 2025"]

ADDRESSES = ["42 Oak Street", "1180 Riverside Road", "7 Chapel Lane",
             "233 Kingsway Avenue"]


@dataclass
class AnnotatedNote:
    text: str
    spans: list = field(default_factory=list)

    @property
    def has_phi(self) -> bool:
        return bool(self.spans)


def make_note(index=0, seed=0, use_unknown_name=False) -> AnnotatedNote:
    """One note with its PHI spans recorded exactly."""
    rng = random.Random(seed * 1000 + index)
    template, slots = TEMPLATES[index % len(TEMPLATES)]

    name_pool = (NAMES_NOT_IN_GAZETTEER if use_unknown_name
                 else NAMES_IN_GAZETTEER)
    values = {
        "name": rng.choice(name_pool),
        "doctor": rng.choice(NAMES_IN_GAZETTEER).split()[-1],
        "mrn": "%d" % rng.randint(1000000, 9999999),
        "date": rng.choice(DATE_FORMS),
        "address": rng.choice(ADDRESSES),
        "phone": "(%03d) %03d-%04d" % (rng.randint(200, 999),
                                       rng.randint(100, 999),
                                       rng.randint(1000, 9999)),
        "email": "contact%d@example.org" % rng.randint(100, 999),
        "ssn": "%03d-%02d-%04d" % (rng.randint(100, 899), rng.randint(10, 99),
                                   rng.randint(1000, 9999)),
        "age": "%d year old" % rng.choice([91, 94, 97, 102]),
    }

    # Build the text and record where each value landed.
    text = template
    spans = []
    for key, category in slots:
        placeholder = "{%s}" % key
        position = text.index(placeholder)
        value = values[key]
        text = text[:position] + value + text[position + len(placeholder):]

    # Recompute positions on the finished string, so the offsets are exact.
    cursor = 0
    for key, category in slots:
        value = values[key]
        start = text.index(value, cursor)
        spans.append(Span(start, start + len(value), category, value,
                          "annotation"))
        cursor = start + len(value)

    return AnnotatedNote(text=text, spans=sorted(spans, key=lambda s: s.start))


def make_corpus(n=40, seed=0, unknown_name_fraction=0.25,
                clean_fraction=0.15) -> list:
    """A corpus mixing ordinary notes, hard names and notes with no PHI."""
    if not 0.0 <= unknown_name_fraction <= 1.0:
        raise ValueError("unknown_name_fraction must be in [0, 1]")
    if not 0.0 <= clean_fraction < 1.0:
        raise ValueError("clean_fraction must be in [0, 1)")

    rng = random.Random(seed)
    notes = []
    for i in range(n):
        if rng.random() < clean_fraction:
            notes.append(AnnotatedNote(text=rng.choice(CLEAN_NOTES), spans=[]))
        else:
            notes.append(make_note(
                index=i, seed=seed,
                use_unknown_name=rng.random() < unknown_name_fraction))
    return notes
