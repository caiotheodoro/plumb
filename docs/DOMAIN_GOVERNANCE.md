# Domain safety and document governance

Canonical machine-readable contract: `docs/domain_governance.json`. Executable
checks: `forge/tests/test_domain_governance.py` and
`forge/src/plumb_forge/domain_governance.py`.

This is a non-measurement governance correction. It does not change the
benchmark taxonomy, labels, scoring, seeds, prompts, frozen protocols, or any
measurement artifact.

## Boundary

Plumb's benchmark output is an exception report for document review. It is not
a final payment approval, payment denial, lien-law conclusion, accounting
conclusion, or legal determination. Before any operational action, a qualified
human reviewer with authority in the governing jurisdiction must review the
underlying documents and the report. The affected party must have notice, a
human review channel, access to the evidence relied on, and a way to contest
and correct the result before adverse action.

The benchmark `PASS`/`FLAG` strings are unchanged. Operational use is separate
and is represented only by `plumb.operational_review_envelope/1`; the envelope
schema is exported at `docs/operational_review_envelope.schema.json`. The
envelope rejects automated final payment/legal determinations, missing human
review requirements, missing contestability terms, direct identifiers in the
output, and undocumented source documents.

Source-document provenance is machine-checked for coherence, not merely for
presence:

- every source document carries a nonempty identifier, role, and reuse
  posture; empty provenance is rejected even when origin and license terms
  are explicitly recorded as unknown;
- the synthetic-only redaction status is coherent only for synthetic
  generated documents; any non-synthetic origin must record redaction as
  applied before the envelope can validate, and a document whose redaction
  is still pending can be represented in the schema but is always rejected
  by the domain validator;
- synthetic origin requires the internal synthetic license status, customer
  origins require customer license terms, and unknown provenance forces the
  reference-only reuse posture regardless of the recorded license terms;
- the envelope-level privacy redaction status must be coherent with the
  source documents: it cannot claim the synthetic-only status while any
  non-synthetic document is present, and a pending top-level redaction
  status is rejected.

Explicit uncertainty remains representable: a document of unknown origin with
unknown license terms validates only with redaction applied and the
reference-only reuse posture.

## Public-document provenance and license uncertainty

The repository nominatively refers to AIA G702/G703 because that is the domain
vocabulary. The registered public-source facts are limited to the product-page
observations in `docs/domain_governance.json`; dynamic page content,
testimonials, and form payloads are not copied. The pages observed offered the
underlying documents as paid one-time-use documents, so reuse terms are treated
as restricted or uncertain unless permission is verified by a qualified
reviewer. That is a conservative provenance rule, not a legal conclusion.

Plumb's rendered tasks are simplified synthetic documents generated from the
repository's own structured schema. They are not represented as authentic AIA
forms, contractor filings, or completed project documents. Third-party form
payloads must not be copied or redistributed through this repository without
verified permission.

The v0.6 font-license artifact is immutable scientific/reproducibility
evidence. It contains upstream software-license attribution text. That text is
not contractor or pay-application data-subject content, and it is preserved
rather than rewritten because it is evidence. Governance documentation records
its hash and classification without copying its payload.

## Privacy, redaction, and minimization

The canonical task schema has no contractor, owner, architect, surety, worker,
customer, project-address, or personal-contact field. Generated schedule lines
use generic work descriptions. Nevertheless, regex scanning cannot prove that
free text or images are anonymous. The repository therefore uses a registered
tripwire scan over tracked text files:

- reserved documentation placeholders are classified as non-identifying;
- upstream attribution/contact/license text inside the immutable v0.6 font
  license artifact is classified as frozen upstream evidence and preserved;
- any other matching email, phone, identification-number-shaped string, titled
  personal name, postal-address-shaped string, or labelled party identity is
  unclassified and blocks external sharing pending human privacy review,
  minimization, or redaction.

The scanner deliberately reports digests and counts, not matched payloads. It
is a tripwire over tracked text, not proof of absence: names, company or
project identifiers, binary/image content, and formats outside the registered
patterns can evade it. Frozen scientific evidence is never redacted or
rewritten by this gate; non-evidence examples and fixtures are the only
content eligible for correction.

## Contestability boundary

An operational envelope is conforming only when adverse action is not taken
automatically and the contestability fields are affirmative: notice before
adverse action, a human review channel, evidence export, and correction or
reconsideration. These fields are necessary conditions for representing the
output as decision support. The schema can enforce their presence and values,
but it cannot verify that the attested review, permission, redaction, or
contest channel actually exists. They are not sufficient conditions for
deployment, which also requires jurisdiction-specific legal, accounting,
security, and privacy review outside this repository.
