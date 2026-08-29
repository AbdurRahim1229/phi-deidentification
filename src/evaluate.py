"""Scoring a de-identifier the way a compliance review scores it.

F1 is the wrong headline, and the reason is asymmetry: one missed identifier is
a reportable breach, a hundred over-redactions are an inconvenience. Those two
errors are not worth the same, so a metric that averages them is answering a
question nobody asked.

What this reports instead:

  * **Recall, per category and overall** - the number that decides whether the
    dataset can leave the building. Reported with a binomial lower confidence
    bound, because "we missed none of 200" is not evidence of a zero miss rate.
  * **Leaked spans, listed** - not a count. A reviewer needs to see them.
  * **Over-redaction cost** - how much non-PHI text was destroyed, which is
    what the downstream task actually pays.

Matching is token-overlap rather than exact-boundary. Redacting "Karim Ahmed"
when the annotation was "Ahmed" removes the identifier, and scoring it as a
miss would push a system towards under-redaction to win on a metric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class DeidEvaluation:
    n_true: int
    n_predicted: int
    n_matched: int
    leaked: list = field(default_factory=list)
    over_redacted: list = field(default_factory=list)
    per_category: dict = field(default_factory=dict)

    @property
    def recall(self) -> float:
        return self.n_matched / self.n_true if self.n_true else float("nan")

    @property
    def precision(self) -> float:
        return (self.n_matched / self.n_predicted
                if self.n_predicted else float("nan"))

    @property
    def leak_rate(self) -> float:
        return len(self.leaked) / self.n_true if self.n_true else 0.0

    def recall_lower_bound(self, confidence=0.95) -> float:
        """Wilson lower bound on recall.

        Because "we missed none of 200" bounds the true miss rate at roughly
        1.5%, not at zero, and a compliance decision should be made against the
        bound rather than the point estimate.
        """
        return wilson_lower_bound(self.n_matched, self.n_true, confidence)

    def __str__(self):
        lines = [
            "recall    %.4f  (95%% lower bound %.4f)  <- the number that decides"
            % (self.recall, self.recall_lower_bound()),
            "precision %.4f  (over-redaction costs readability, not compliance)"
            % self.precision,
            "leaked    %d of %d true identifiers" % (len(self.leaked),
                                                     self.n_true),
        ]
        if self.per_category:
            lines.append("per category:")
            for category, stats in sorted(self.per_category.items()):
                lines.append("  %-14s recall %.3f  (%d/%d)"
                             % (category, stats["recall"], stats["matched"],
                                stats["true"]))
        if self.leaked:
            lines.append("LEAKED SPANS - every one is a potential breach:")
            for span in self.leaked[:10]:
                lines.append("  %-12s %r" % (span.category, span.text))
            if len(self.leaked) > 10:
                lines.append("  ... and %d more" % (len(self.leaked) - 10))
        return "\n".join(lines)


def wilson_lower_bound(successes, trials, confidence=0.95) -> float:
    """Lower end of the Wilson score interval for a proportion."""
    if trials <= 0:
        return float("nan")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if successes > trials:
        raise ValueError("successes cannot exceed trials")

    z = {0.90: 1.6448536269514722,
         0.95: 1.959963984540054,
         0.99: 2.5758293035489004}.get(confidence)
    if z is None:
        z = math.sqrt(2.0) * _inverse_erf(confidence)

    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = p + z * z / (2 * trials)
    spread = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return max(0.0, (centre - spread) / denominator)


def _inverse_erf(x):
    """Inverse error function, Winitzki's approximation."""
    a = 0.147
    ln = math.log(1 - x * x)
    first = 2 / (math.pi * a) + ln / 2
    return math.copysign(math.sqrt(math.sqrt(first * first - ln / a) - first), x)


def _overlaps(a, b) -> bool:
    return a.start < b.end and b.start < a.end


def evaluate(true_spans, predicted_spans, require_category=False) -> DeidEvaluation:
    """Compare predicted spans against annotations by token overlap.

    `require_category=False` by default. For a compliance question the category
    label is irrelevant - what matters is whether the characters were removed.
    Set it to True when auditing whether the system understands what it found.
    """
    true_spans = list(true_spans)
    predicted_spans = list(predicted_spans)

    matched_true, matched_predicted = set(), set()
    for i, truth in enumerate(true_spans):
        for j, prediction in enumerate(predicted_spans):
            if j in matched_predicted:
                continue
            if not _overlaps(truth, prediction):
                continue
            if require_category and truth.category != prediction.category:
                continue
            matched_true.add(i)
            matched_predicted.add(j)
            break

    leaked = [s for i, s in enumerate(true_spans) if i not in matched_true]
    over = [s for j, s in enumerate(predicted_spans) if j not in matched_predicted]

    per_category = {}
    for i, truth in enumerate(true_spans):
        stats = per_category.setdefault(truth.category,
                                        {"true": 0, "matched": 0})
        stats["true"] += 1
        if i in matched_true:
            stats["matched"] += 1
    for stats in per_category.values():
        stats["recall"] = stats["matched"] / stats["true"] if stats["true"] else 0.0

    return DeidEvaluation(
        n_true=len(true_spans),
        n_predicted=len(predicted_spans),
        n_matched=len(matched_true),
        leaked=leaked,
        over_redacted=over,
        per_category=per_category,
    )


def utility_cost(original, redacted) -> dict:
    """What the redaction cost the text.

    The trade-off nobody quantifies: a de-identifier that redacts every
    capitalised word achieves perfect recall and produces a document no
    downstream model can use. Reporting both sides makes the trade visible.
    """
    original_tokens = original.split()
    redacted_tokens = redacted.split()
    placeholders = sum(1 for t in redacted_tokens
                       if t.strip(".,;:").startswith("[")
                       and t.strip(".,;:").endswith("]"))

    return dict(
        original_tokens=len(original_tokens),
        redacted_tokens=len(redacted_tokens),
        placeholder_tokens=placeholders,
        placeholder_rate=placeholders / max(len(redacted_tokens), 1),
        length_ratio=len(redacted) / max(len(original), 1),
    )
