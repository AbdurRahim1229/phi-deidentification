import pytest

from src.corpus import (
    CLEAN_NOTES,
    NAMES_NOT_IN_GAZETTEER,
    make_corpus,
    make_note,
)
from src.detect import (
    CATEGORIES,
    LIMITATIONS,
    Span,
    detect,
    resolve_overlaps,
)
from src.evaluate import (
    evaluate,
    utility_cost,
    wilson_lower_bound,
)
from src.redact import deidentify, redact, residual_risk


def categories_found(text, **kwargs):
    return {s.category for s in detect(text, **kwargs)}


# ---------------------------------------------------------------- detect ---

def test_finds_a_social_security_number():
    assert "SSN" in categories_found("Patient SSN 123-45-6789 on file.")


def test_finds_a_medical_record_number():
    assert "MRN" in categories_found("Admitted, MRN 4471029, this morning.")
    assert "MRN" in categories_found("Medical Record Number: 8891233")


def test_finds_contact_details():
    text = "Call (617) 555-0142 or email karim.ahmed@example.com"
    found = categories_found(text)
    assert "PHONE" in found
    assert "EMAIL" in found


def test_finds_dates_in_four_formats():
    for written in ["03/14/2025", "2025-03-14", "March 14, 2025", "14 Mar 2025"]:
        assert "DATE" in categories_found("Seen on %s for review." % written), written


def test_finds_an_age_over_89():
    """Ages above 89 are identifying on their own under HIPAA Safe Harbor."""
    assert "AGE_OVER_89" in categories_found("A 94 year old man presented.")
    assert "AGE_OVER_89" in categories_found("Patient aged 97 was admitted.")


def test_does_not_flag_an_ordinary_age():
    assert "AGE_OVER_89" not in categories_found("A 47 year old man presented.")


def test_finds_a_street_address():
    assert "ADDRESS" in categories_found("Discharged to 42 Oak Street.")


def test_finds_a_name_after_a_title():
    spans = detect("Reviewed by Dr Bartholomew this afternoon.")
    assert any(s.category == "NAME" and "Bartholomew" in s.text for s in spans)


def test_finds_a_name_after_a_context_cue():
    spans = detect("Patient name: Ottoline Aldridge, admitted overnight.")
    assert any(s.category == "NAME" for s in spans)


def test_finds_a_surname_comma_forename_header():
    spans = detect("Ahmed, Karim - discharge summary")
    assert any(s.category == "NAME" for s in spans)


def test_does_not_redact_clinical_vocabulary():
    """A detector that eats the diagnosis has destroyed the note."""
    text = ("Chest CT shows bilateral consolidation. Impression: Pneumonia. "
            "History of Diabetes and Hypertension.")
    spans = detect(text)
    redacted_words = {s.text.lower() for s in spans}
    for clinical in ("pneumonia", "diabetes", "hypertension", "chest"):
        assert clinical not in redacted_words


def test_clean_notes_produce_no_detections():
    """The failure nobody measures: firing on notes with no PHI at all."""
    for note in CLEAN_NOTES:
        spans = detect(note)
        assert not spans, "%r fired on %r" % ([s.text for s in spans], note[:40])


def test_overlapping_rules_resolve_to_the_longest():
    """A partial redaction is worse than either alternative - removing the
    digits out of 'MRN 4471029' leaves the label behind."""
    spans = detect("Record MRN 4471029 filed.")
    mrn = [s for s in spans if s.category == "MRN"]
    assert mrn
    assert "4471029" in mrn[0].text
    assert len(mrn[0].text) > len("4471029")


def test_resolve_overlaps_keeps_the_longest():
    long_span = Span(0, 10, "MRN", "MRN 447102")
    short_span = Span(4, 10, "MRN", "447102")
    kept = resolve_overlaps([short_span, long_span])
    assert kept == [long_span]


def test_resolve_overlaps_keeps_disjoint_spans():
    a = Span(0, 5, "NAME", "Karim")
    b = Span(10, 15, "DATE", "03/14")
    assert len(resolve_overlaps([a, b])) == 2


def test_spans_are_returned_in_order():
    spans = detect("Karim Ahmed, MRN 4471029, seen 03/14/2025.")
    assert [s.start for s in spans] == sorted(s.start for s in spans)


def test_category_filter():
    text = "Karim Ahmed, MRN 4471029, seen 03/14/2025"
    only_dates = detect(text, categories=["DATE"])
    assert {s.category for s in only_dates} == {"DATE"}
    with pytest.raises(ValueError, match="unknown categories"):
        detect(text, categories=["ASTROLOGY"])


def test_custom_gazetteer_extends_coverage():
    text = "Reviewed with Thorncroft this morning."
    assert "NAME" not in categories_found(text)
    assert "NAME" in categories_found(text, gazetteer={"thorncroft"})


def test_detect_type_checked():
    with pytest.raises(TypeError):
        detect(12345)


def test_every_pattern_category_is_declared():
    spans = detect("Karim Ahmed MRN 4471029 SSN 123-45-6789 on 03/14/2025 "
                   "at 42 Oak Street, call (617) 555-0142, a@b.com, "
                   "https://x.org, 10.0.0.1, aged 94, zip 02139")
    for span in spans:
        assert span.category in CATEGORIES, span.category


# ---------------------------------------------------------------- redact ---

def test_mask_strategy_replaces_with_the_category():
    clean, _ = deidentify("MRN 4471029 filed.", strategy="mask")
    assert "4471029" not in clean
    assert "[MRN]" in clean


def test_remove_strategy_deletes():
    clean, _ = deidentify("MRN 4471029 filed.", strategy="remove")
    assert "4471029" not in clean
    assert "[MRN]" not in clean


def test_surrogate_keeps_the_text_readable():
    """The i2b2 recommendation: a surrogate keeps sentence structure, which is
    what downstream NLP relies on."""
    text = "Patient name: Karim Ahmed. Seen on 03/14/2025."
    clean, _ = deidentify(text, strategy="surrogate", salt="s")
    assert "Karim" not in clean
    assert "03/14/2025" not in clean
    assert "[NAME]" not in clean
    assert "Patient name:" in clean


def test_surrogates_are_deterministic():
    text = "Patient name: Karim Ahmed."
    a, _ = deidentify(text, strategy="surrogate", salt="s")
    b, _ = deidentify(text, strategy="surrogate", salt="s")
    assert a == b


def test_surrogates_change_with_the_salt():
    text = "Patient name: Karim Ahmed."
    a, _ = deidentify(text, strategy="surrogate", salt="alpha")
    b, _ = deidentify(text, strategy="surrogate", salt="beta")
    assert a != b


def test_surrogate_dates_keep_their_written_format():
    clean, _ = deidentify("Seen on 03/14/2025 for review.",
                          strategy="surrogate", salt="s")
    import re
    assert re.search(r"\d{2}/\d{2}/\d{4}", clean)
    assert "03/14/2025" not in clean


def test_redaction_offsets_stay_valid_with_many_spans():
    """Redacting left to right invalidates every later offset."""
    text = ("Karim Ahmed, MRN 4471029, SSN 123-45-6789, seen 03/14/2025 "
            "at 42 Oak Street, phone (617) 555-0142.")
    clean, report = deidentify(text, strategy="mask")
    for leaked in ("4471029", "123-45-6789", "03/14/2025", "555-0142"):
        assert leaked not in clean, leaked
    assert report.n_spans >= 5


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError, match="strategy must be"):
        redact("text", [], strategy="obfuscate")


def test_report_lists_categories_and_limits():
    text = "Karim Ahmed, MRN 4471029, seen 03/14/2025."
    _, report = deidentify(text)
    assert report.by_category
    assert report.limitations == LIMITATIONS
    assert "not anonymous" in str(report)


def test_residual_risk_flags_an_institution():
    risks = residual_risk("Transferred from Central Hospital on [DATE].", [])
    assert any("institution" in r for r in risks)


def test_residual_risk_flags_an_occupation():
    risks = residual_risk("The patient works as a pilot.", [])
    assert any("occupation" in r for r in risks)


def test_residual_risk_flags_remaining_name_pairs():
    risks = residual_risk("Reviewed by Perpetua Wainwright yesterday.", [])
    assert any("capitalised word pair" in r for r in risks)


def test_residual_risk_is_quiet_on_plain_clinical_text():
    assert residual_risk("Blood pressure 138/86. Chest clear.", []) == []


# -------------------------------------------------------------- evaluate ---

def test_perfect_detection_scores_one():
    note = make_note(index=0, seed=0)
    result = evaluate(note.spans, note.spans)
    assert result.recall == pytest.approx(1.0)
    assert result.precision == pytest.approx(1.0)
    assert not result.leaked


def test_missing_a_span_is_reported_as_a_leak():
    note = make_note(index=0, seed=0)
    result = evaluate(note.spans, note.spans[1:])
    assert result.leaked
    assert result.recall < 1.0
    assert "LEAKED SPANS" in str(result)


def test_partial_overlap_counts_as_a_match():
    """Redacting more than the annotation still removes the identifier;
    scoring it as a miss would push a system towards under-redaction."""
    truth = [Span(10, 15, "NAME", "Ahmed")]
    prediction = [Span(4, 15, "NAME", "Karim Ahmed")]
    assert evaluate(truth, prediction).recall == pytest.approx(1.0)


def test_category_can_be_required_when_auditing():
    truth = [Span(0, 5, "NAME", "Karim")]
    prediction = [Span(0, 5, "MRN", "Karim")]
    assert evaluate(truth, prediction).recall == pytest.approx(1.0)
    assert evaluate(truth, prediction, require_category=True).recall == 0.0


def test_over_redaction_lowers_precision_not_recall():
    """The asymmetry the module exists to express."""
    note = make_note(index=0, seed=0)
    extra = note.spans + [Span(999, 1004, "NAME", "extra")]
    result = evaluate(note.spans, extra)
    assert result.recall == pytest.approx(1.0)
    assert result.precision < 1.0
    assert result.over_redacted


def test_wilson_bound_is_below_the_point_estimate():
    """'We missed none of 200' does not bound the miss rate at zero."""
    assert wilson_lower_bound(200, 200) < 1.0
    assert wilson_lower_bound(200, 200) > 0.98
    assert wilson_lower_bound(20, 20) < wilson_lower_bound(200, 200)


def test_wilson_bound_edges():
    assert wilson_lower_bound(0, 10) == pytest.approx(0.0, abs=1e-9)
    import math
    assert math.isnan(wilson_lower_bound(1, 0))
    with pytest.raises(ValueError):
        wilson_lower_bound(11, 10)
    with pytest.raises(ValueError):
        wilson_lower_bound(5, 10, confidence=1.5)


def test_per_category_recall_is_reported():
    note = make_note(index=0, seed=0)
    result = evaluate(note.spans, note.spans[:1])
    assert result.per_category
    for stats in result.per_category.values():
        assert 0.0 <= stats["recall"] <= 1.0


def test_utility_cost_rises_with_masking():
    text = "Patient name: Karim Ahmed. Seen on 03/14/2025 by Dr Rahman."
    masked, _ = deidentify(text, strategy="mask")
    surrogate, _ = deidentify(text, strategy="surrogate", salt="s")
    assert (utility_cost(text, masked)["placeholder_rate"]
            > utility_cost(text, surrogate)["placeholder_rate"])


# ---------------------------------------------------------------- corpus ---

def test_annotation_offsets_are_exact():
    """If the fixture's own offsets are wrong, every recall number is wrong."""
    for i in range(len(CLEAN_NOTES) + 6):
        note = make_note(index=i, seed=1)
        for span in note.spans:
            assert note.text[span.start:span.end] == span.text


def test_corpus_mixes_clean_and_annotated_notes():
    corpus = make_corpus(n=60, seed=0, clean_fraction=0.2)
    assert any(not n.has_phi for n in corpus)
    assert any(n.has_phi for n in corpus)


def test_corpus_validation():
    with pytest.raises(ValueError):
        make_corpus(unknown_name_fraction=1.5)
    with pytest.raises(ValueError):
        make_corpus(clean_fraction=1.0)


def test_recall_on_the_corpus_is_measured_not_assumed():
    """The end-to-end number. Deliberately not asserted to be near-perfect -
    the corpus contains names outside the gazetteer on purpose, and a rule
    system genuinely misses those."""
    corpus = make_corpus(n=60, seed=0, unknown_name_fraction=0.3)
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

    result = evaluate(true_spans, predicted_spans)
    assert result.n_true > 0
    assert 0.0 <= result.recall <= 1.0
    # Structured identifiers are pattern-matched and must be caught reliably.
    for category in ("MRN", "SSN", "PHONE", "EMAIL", "DATE"):
        if category in result.per_category:
            assert result.per_category[category]["recall"] > 0.85, category


def test_names_outside_the_gazetteer_are_the_known_weakness():
    """Documented rather than hidden: this is what LIMITATIONS says."""
    text = "The patient %s was reviewed." % NAMES_NOT_IN_GAZETTEER[0]
    assert "NAME" not in categories_found(text)
    # And it is recoverable by supplying a gazetteer.
    surname = NAMES_NOT_IN_GAZETTEER[0].split()[-1].lower()
    assert "NAME" in categories_found(text, gazetteer={surname})
