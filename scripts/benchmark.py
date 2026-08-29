"""Measure recall against a corpus whose PHI positions are known.

    python scripts/benchmark.py

Recall is the number a compliance review turns on, and it is reported with a
Wilson lower bound because "we missed none of N" does not bound the true miss
rate at zero.

The names deliberately outside the gazetteer are the honest part: a rule system
misses those, the corpus contains them on purpose, and the reported figure
includes them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.corpus import make_corpus                     # noqa: E402
from src.detect import Span, detect                    # noqa: E402
from src.evaluate import evaluate, utility_cost        # noqa: E402
from src.redact import deidentify                      # noqa: E402


def score(corpus):
    true_spans, predicted_spans = [], []
    offset = 0
    for note in corpus:
        for span in note.spans:
            true_spans.append(Span(span.start + offset, span.end + offset,
                                   span.category, span.text))
        for span in detect(note.text):
            predicted_spans.append(Span(span.start + offset, span.end + offset,
                                        span.category, span.text))
        offset += len(note.text) + 1
    return evaluate(true_spans, predicted_spans)


def false_positive_rate(corpus):
    """How often does it fire on a note containing no PHI at all?"""
    clean = [n for n in corpus if not n.has_phi]
    if not clean:
        return dict(clean_notes=0, notes_with_a_detection=0, rate=0.0)
    fired = sum(1 for n in clean if detect(n.text))
    return dict(clean_notes=len(clean), notes_with_a_detection=fired,
                rate=fired / len(clean))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args(argv)

    corpus = make_corpus(n=args.n, seed=0, unknown_name_fraction=0.30,
                         clean_fraction=0.15)
    result = score(corpus)

    print("CORPUS: %d notes, %d annotated identifiers" % (len(corpus),
                                                          result.n_true))
    print("        30%% of notes carry a name outside the gazetteer, on purpose")
    print()
    print(result)
    print()

    clean = false_positive_rate(corpus)
    print("NOTES CONTAINING NO PHI  (a detector that fires here eats the note)")
    print("  clean notes            %d" % clean["clean_notes"])
    print("  with a false detection %d" % clean["notes_with_a_detection"])
    print("  false-positive rate    %.4f" % clean["rate"])
    print()

    sample = next(n for n in corpus if n.has_phi)
    costs = {}
    print("WHAT EACH STRATEGY COSTS THE TEXT")
    for strategy in ("mask", "surrogate", "remove"):
        redacted, _ = deidentify(sample.text, strategy=strategy, salt="demo")
        costs[strategy] = utility_cost(sample.text, redacted)
        print("  %-10s placeholders %.2f  length ratio %.2f"
              % (strategy, costs[strategy]["placeholder_rate"],
                 costs[strategy]["length_ratio"]))
    print()
    print("  original : %s" % sample.text)
    for strategy in ("mask", "surrogate"):
        redacted, _ = deidentify(sample.text, strategy=strategy, salt="demo")
        print("  %-9s: %s" % (strategy, redacted))

    payload = dict(
        n_notes=len(corpus),
        n_identifiers=result.n_true,
        recall=result.recall,
        recall_lower_bound=result.recall_lower_bound(),
        precision=result.precision,
        leaked=len(result.leaked),
        per_category={k: v["recall"] for k, v in result.per_category.items()},
        clean_note_false_positive_rate=clean["rate"],
        utility=costs,
    )
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=float)
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
