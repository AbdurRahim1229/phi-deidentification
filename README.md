# PHI De-identification

[![tests](https://github.com/AbdurRahim1229/phi-deidentification/actions/workflows/tests.yml/badge.svg)](https://github.com/AbdurRahim1229/phi-deidentification/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> Protected health information detection and redaction scored the way a compliance review actually scores it: recall first, with the residual risk stated

---

Detecting and redacting protected health information in clinical free text,
scored the way a compliance review actually scores it.

## F1 is the wrong headline

One missed identifier is a reportable breach. A hundred over-redactions are an
inconvenience. Those errors are not worth the same, so a metric that averages
them is answering a question nobody asked.

What gets reported instead is **recall, with a lower confidence bound**, the
leaked spans themselves, and what the redaction cost the text.

## Measured

`python scripts/benchmark.py`, on a 400-note corpus whose PHI positions are
known exactly - 30% of the notes carry a name deliberately outside the
gazetteer.

```
CORPUS: 400 notes, 1058 annotated identifiers

recall    0.9849  (95% lower bound 0.9756)  <- the number that decides
precision 0.9621  (over-redaction costs readability, not compliance)
leaked    16 of 1058 true identifiers

  ADDRESS        recall 1.000  (111/111)
  AGE_OVER_89    recall 1.000  ( 57/57 )
  DATE           recall 1.000  (276/276)
  EMAIL          recall 1.000  ( 57/57 )
  MRN            recall 1.000  (112/112)
  NAME           recall 0.952  (319/335)
  PHONE          recall 1.000  ( 57/57 )
  SSN            recall 1.000  ( 53/53 )

NOTES CONTAINING NO PHI
  clean notes            67
  with a false detection  0
  false-positive rate    0.0000
```

Read three things from that.

**The bound, not the point estimate.** "We missed none of 200" bounds the true
miss rate at roughly 1.5%, not at zero. A compliance decision should be made
against 0.9756, not against 0.9849.

**Every leak is listed by name**, and all sixteen are the out-of-gazetteer
surnames the corpus planted on purpose. That is the documented limitation
behaving exactly as documented rather than being hidden by an average.

**Zero false positives on notes containing no PHI.** This is the failure nobody
measures: a detector that fires on "Impression: Pneumonia" has redacted the
diagnosis. There is a stopword list of clinical vocabulary and a test asserting
the diagnosis survives.

## Rules, not a model, on purpose

A de-identifier has to be **auditable**. A compliance officer can read a regular
expression and a name list and say what it will and will not catch. They cannot
do that with a set of weights, and "the model missed it" is not an answer anyone
accepts after a breach.

The limits are in `LIMITATIONS`, repeated in every report, and tested.

## Redaction: three strategies, and the difference is not cosmetic

```
  mask       placeholders 0.36  length ratio 0.76
  surrogate  placeholders 0.00  length ratio 1.15
  remove     placeholders 0.00  length ratio 0.47

  original : Patient name: Nusrat Islam. MRN 1679215. Seen on March 14, 2025 by Dr Islam.
  mask     : Patient name: [NAME]. MRN [MRN]. Seen on [DATE] by Dr [NAME].
  surrogate: Patient name: Clara Bennett. MRN MRN73401679. Seen on November 12, 2025 by Dr Iris Calloway.
```

Surrogates keep the sentence structure that downstream NLP depends on, which is
why the i2b2 de-identification track recommends them. They carry a risk worth
naming: a reader cannot tell a surrogate from a real value, so a *missed*
identifier sitting beside one looks equally fake and stops being questioned.
That is why `deidentify` returns the residual-risk report alongside the text.

## Residual risk

Redaction is not anonymisation. The report flags what may still identify
someone after every span is removed - a named institution, an occupation, a
rarity claim beside a date, multiple-birth status, capitalised word pairs that
were not matched as names. Not a guarantee; a checklist that tells a reviewer
where to look.

## Layout

```
src/detect.py    fourteen HIPAA categories, ordered patterns, gazetteer and
                 context name rules, longest-span overlap resolution
src/redact.py    mask / surrogate / remove, per-patient consistent surrogates,
                 residual-risk checklist
src/evaluate.py  recall-first scoring, Wilson bounds, leaked-span listing,
                 utility cost of the redaction
src/corpus.py    annotated notes with exact offsets, including the hard cases
scripts/benchmark.py   produces the output above
```

## Install and run

```bash
git clone https://github.com/AbdurRahim1229/phi-deidentification.git
cd phi-deidentification
pip install -e ".[dev]"
pytest -q
```


## Scope

Working code, tested, with the reasoning in the docstrings. No dataset is
vendored and no benchmark number is quoted unless a script in this repository
measured it.

## License

MIT - see [LICENSE](LICENSE).
