"""Domain-safety and document-governance contracts for construction payment review.

This module is deliberately outside the benchmark scorer.  It does not change
what PASS/FLAG means in any frozen benchmark.  It defines the separate envelope
required before an exception report is represented as operational decision
support, and a scanner/registry for contractor or personal identifiers in the
repository's examples and fixtures.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .schema import Verdict

ROOT = Path(__file__).resolve().parents[3]
GOVERNANCE_SCHEMA = "plumb.domain_governance/1"
ENVELOPE_SCHEMA = "plumb.operational_review_envelope/1"
GOVERNANCE_PATH = Path("docs/domain_governance.json")


class DomainGovernanceError(ValueError):
    """A domain-safety contract or operational envelope violation."""


class SourceRecord(BaseModel):
    """A minimal provenance record for a public or upstream document.

    `public_facts` are facts about the source, not copied payload text.  This
    distinction matters for paid/restricted standard-form documents and for
    immutable evidence artifacts that contain upstream attribution.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal[
        "external_standard_form_product_page",
        "immutable_upstream_license_artifact",
        "repository_license",
    ]
    title: str
    locator: str
    publisher: str
    access_or_freeze_date: str
    sha256: str | None = None
    public_facts: list[str] = Field(min_length=1)
    payload_copied_in_governance_docs: Literal[False]
    license_terms_status: Literal[
        "restricted_or_uncertain",
        "open_license_text_preserved",
        "apache_2_0",
    ]
    reuse_posture: str


class AutomatedDecisionBoundary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_support_only: Literal[True]
    automated_final_payment_determination: Literal[False]
    automated_legal_determination: Literal[False]
    qualified_human_review_required_before_action: Literal[True]
    contestability_required_before_adverse_action: Literal[True]


class PrivacyBoundary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmark_content_is_synthetic: Literal[True]
    contractor_identifiers_in_benchmark_tasks: Literal[False]
    personal_data_minimization_required: Literal[True]
    contractor_data_minimization_required: Literal[True]
    redaction_required_before_external_sharing: Literal[True]
    immutable_evidence_preserved_not_rewritten: Literal[True]
    scan_is_a_tripwire_not_a_proof: Literal[True]


class IdentifierScanContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[str]
    expected_counts: dict[str, int]
    classification_meanings: dict[str, str]


class DomainGovernanceContract(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["plumb.domain_governance/1"] = Field(alias="schema")
    created_at_utc: str
    status: Literal["non_measurement_domain_governance"]
    public_document_sources: list[SourceRecord] = Field(min_length=1)
    automated_decision_boundary: AutomatedDecisionBoundary
    privacy_boundary: PrivacyBoundary
    identifier_scan: IdentifierScanContract
    operational_envelope_required_fields: list[str]
    operational_envelope_prohibited_positive_fields: list[str]
    limitations: list[str] = Field(min_length=1)


class OperationalSourceDocument(BaseModel):
    """Provenance for one document represented in an operational envelope."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    origin: Literal[
        "synthetic_generated",
        "customer_supplied",
        "license_verified_public",
        "public_document_reference",
        "unknown",
    ]
    license_terms_status: Literal[
        "internal_synthetic",
        "open",
        "verified_permission",
        "customer_authorized",
        "customer_terms_unverified",
        "restricted_or_uncertain",
        "unknown",
    ]
    payload_included_in_output: Literal[False]
    redaction_status: Literal[
        "not_applicable_synthetic",
        "applied",
        "required_before_external_sharing",
    ]
    reuse_posture: str = Field(min_length=1)

    @model_validator(mode="after")
    def provenance_redaction_license_coherence(self):
        synthetic = self.origin == "synthetic_generated"
        if synthetic:
            if self.license_terms_status != "internal_synthetic":
                raise ValueError(
                    f"{self.document_id}: synthetic_generated origin requires internal_synthetic license terms"
                )
            if self.redaction_status != "not_applicable_synthetic":
                raise ValueError(
                    f"{self.document_id}: synthetic_generated origin requires not_applicable_synthetic redaction status"
                )
        else:
            if self.license_terms_status == "internal_synthetic":
                raise ValueError(
                    f"{self.document_id}: internal_synthetic license terms are incoherent with non-synthetic origin"
                )
            if self.redaction_status == "not_applicable_synthetic":
                raise ValueError(
                    f"{self.document_id}: non-synthetic origin requires redaction status 'applied'; "
                    "not_applicable_synthetic is only coherent for synthetic documents"
                )
        customer_license = self.license_terms_status in {"customer_authorized", "customer_terms_unverified"}
        if self.origin == "customer_supplied" and not customer_license:
            raise ValueError(
                f"{self.document_id}: customer_supplied origin requires customer_authorized or customer_terms_unverified license terms"
            )
        if customer_license and self.origin != "customer_supplied":
            raise ValueError(
                f"{self.document_id}: customer license terms are incoherent with non-customer origin"
            )
        return self


class QualifiedHumanReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_before_action: Literal[True]
    completed: bool
    decision_authority: Literal["human"]
    reviewer_qualification: str = Field(min_length=1)
    reviewer_identity_in_output: Literal[False]
    reviewer_reference: str | None = None
    reviewed_at_utc: str | None = None

    @model_validator(mode="after")
    def completed_review_needs_opaque_reference(self):
        if self.completed:
            if not self.reviewer_reference:
                raise ValueError("completed review requires an opaque reviewer_reference")
            if not self.reviewed_at_utc:
                raise ValueError("completed review requires reviewed_at_utc")
        return self


class Contestability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    notice_before_adverse_action: Literal[True]
    human_review_channel: Literal[True]
    evidence_export_available: Literal[True]
    correction_reconsideration_available: Literal[True]


class PrivacyAttestation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    personal_data_minimized: Literal[True]
    contractor_data_minimized: Literal[True]
    direct_identifiers_in_output: Literal[False]
    redaction_required_before_external_sharing: Literal[True]
    redaction_status: Literal[
        "not_applicable_synthetic",
        "applied",
        "required_before_external_sharing",
    ]


class OperationalEnvelope(BaseModel):
    """Machine-checkable safety envelope around a benchmark-style report.

    The embedded `exception_report` remains a benchmark/extraction artifact.
    The envelope is the only place where operational use is represented, and
    it never turns the report itself into payment approval, payment denial,
    or a legal conclusion.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["plumb.operational_review_envelope/1"] = Field(alias="schema")
    exception_report: Verdict
    decision_support_only: Literal[True]
    automated_final_payment_determination: Literal[False]
    automated_legal_determination: Literal[False]
    action_taken: Literal[
        "none_pending_qualified_human_review",
        "informational_only",
        "human_approved_after_review",
    ]
    qualified_human_review: QualifiedHumanReview
    contestability: Contestability
    privacy: PrivacyAttestation
    source_documents: list[OperationalSourceDocument] = Field(min_length=1)

    @model_validator(mode="after")
    def action_matches_review(self):
        if self.action_taken == "human_approved_after_review" and not self.qualified_human_review.completed:
            raise ValueError("human_approved_after_review requires completed qualified human review")
        restricted_posture = "reference_only_no_payload_redistribution_without_verified_permission"
        for doc in self.source_documents:
            if doc.redaction_status == "required_before_external_sharing":
                raise ValueError(f"{doc.document_id}: redaction is required before external sharing")
            if doc.license_terms_status in {"restricted_or_uncertain", "unknown", "customer_terms_unverified"}:
                if doc.reuse_posture != restricted_posture:
                    raise ValueError(f"{doc.document_id}: restricted/unknown terms require {restricted_posture}")
            if doc.origin == "unknown" and doc.reuse_posture != restricted_posture:
                raise ValueError(f"{doc.document_id}: unknown provenance requires {restricted_posture}")
        if self.privacy.redaction_status == "required_before_external_sharing":
            raise ValueError("privacy: redaction is required before external sharing")
        non_synthetic = any(doc.origin != "synthetic_generated" for doc in self.source_documents)
        if non_synthetic and self.privacy.redaction_status == "not_applicable_synthetic":
            raise ValueError(
                "privacy: not_applicable_synthetic redaction status is incoherent when any source document is non-synthetic"
            )
        return self


def load_governance_contract(root: Path = ROOT) -> DomainGovernanceContract:
    return DomainGovernanceContract.model_validate(
        json.loads((root / GOVERNANCE_PATH).read_text())
    )


def validate_operational_envelope(envelope: dict[str, Any]) -> list[str]:
    """Return human-readable violations; an empty list means conforming."""
    try:
        OperationalEnvelope.model_validate(envelope)
    except ValidationError as exc:
        return [f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()]
    return identifier_shape_errors(envelope)


def require_operational_envelope(envelope: dict[str, Any]) -> OperationalEnvelope:
    try:
        parsed = OperationalEnvelope.model_validate(envelope)
    except ValidationError as exc:
        raise DomainGovernanceError(str(exc)) from exc
    errors = identifier_shape_errors(envelope)
    if errors:
        raise DomainGovernanceError("; ".join(errors))
    return parsed


def synthetic_operational_envelope(
    exception_report: Verdict | dict[str, Any],
    *,
    document_id: str = "synthetic-pay-application",
) -> dict[str, Any]:
    """Wrap a report as non-actionable decision support for synthetic input.

    The result still requires qualified human review before action.  It is a
    serialization contract only; it neither performs nor asserts that review.
    """
    report = exception_report if isinstance(exception_report, Verdict) else Verdict.model_validate(exception_report)
    return {
        "schema": ENVELOPE_SCHEMA,
        "exception_report": report.model_dump(mode="json"),
        "decision_support_only": True,
        "automated_final_payment_determination": False,
        "automated_legal_determination": False,
        "action_taken": "none_pending_qualified_human_review",
        "qualified_human_review": {
            "required_before_action": True,
            "completed": False,
            "decision_authority": "human",
            "reviewer_qualification": "construction payment professional or counsel qualified in the governing jurisdiction",
            "reviewer_identity_in_output": False,
        },
        "contestability": {
            "notice_before_adverse_action": True,
            "human_review_channel": True,
            "evidence_export_available": True,
            "correction_reconsideration_available": True,
        },
        "privacy": {
            "personal_data_minimized": True,
            "contractor_data_minimized": True,
            "direct_identifiers_in_output": False,
            "redaction_required_before_external_sharing": True,
            "redaction_status": "not_applicable_synthetic",
        },
        "source_documents": [
            {
                "document_id": document_id,
                "role": "payment-application packet",
                "origin": "synthetic_generated",
                "license_terms_status": "internal_synthetic",
                "payload_included_in_output": False,
                "redaction_status": "not_applicable_synthetic",
                "reuse_posture": "synthetic benchmark fixture; no contractor or personal data",
            }
        ],
    }


# Targeted tripwire patterns.  These are not a proof of anonymity: names and
# project/company identifiers can evade regexes, and the EIN-like shape is too
# collision-prone in this hash/seed-heavy repository to be a useful gate.
IDENTIFIER_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "us_phone": re.compile(r"(?<!\d)(?:\+?1[-. ]?)?(?:\(?\d{3}\)?[-. ])\d{3}[-. ]\d{4}(?!\d)"),
    "ssn": re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    "person_title": re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+[A-Z][a-z]+"),
    "postal_address": re.compile(
        r"\b\d{1,6}\s+[A-Z][^\n]{0,45}?\b(?:Street|St\.?|Road|Rd\.?|Avenue|Ave\.?|Drive|Dr\.?|Lane|Ln\.?|Boulevard|Blvd\.?)\b"
    ),
    "labelled_party_identity": re.compile(
        r"(?i)\b(?:contractor|subcontractor|owner|architect|surety)\s*(?:name)?\s*[:=]\s*[^\s,;]"
    ),
}

def identifier_shape_errors(payload: dict[str, Any]) -> list[str]:
    """Reject identifier-shaped strings in an operational output payload.

    The error names categories only, never the matched text.  This is a
    minimization tripwire; it cannot prove that free text is anonymous.
    """
    try:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return ["payload: not JSON serializable for identifier scan"]
    categories = sorted(
        category
        for category, pattern in IDENTIFIER_PATTERNS.items()
        if pattern.search(text)
    )
    if categories:
        return ["payload: direct identifier-shaped content present (" + ", ".join(categories) + ")"]
    return []


PLACEHOLDER_EMAIL_DOMAIN = "@example.com"
FONT_LICENSE_ARTIFACT = "artifacts/v06/fonts/DejaVu-copyright.txt"
CLASS_PLACEHOLDER = "placeholder_non_identifying"
CLASS_IMMUTABLE_UPSTREAM = "upstream_public_license_text_in_immutable_evidence"
CLASS_UNCLASSIFIED = "unclassified_requires_triage"


def tracked_files(root: Path = ROOT) -> list[str]:
    try:
        out = subprocess.check_output(["git", "ls-files"], cwd=root, text=True)
        return sorted(x for x in out.splitlines() if x)
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() and ".git" not in p.parts and ".venv" not in p.parts
        )


def classify_identifier(path: str, category: str, match: str) -> tuple[str, str]:
    if category == "email" and match.lower().endswith(PLACEHOLDER_EMAIL_DOMAIN):
        return CLASS_PLACEHOLDER, "none"
    if path == FONT_LICENSE_ARTIFACT:
        return CLASS_IMMUTABLE_UPSTREAM, "preserve_immutable_evidence"
    return CLASS_UNCLASSIFIED, "triage_required_before_any_external_sharing"


def scan_identifier_patterns(root: Path = ROOT) -> list[dict[str, Any]]:
    """Scan tracked text files and return redacted observations.

    The matched payload is never returned or written to the governance docs;
    only its SHA-256 digest, location, class and required action are exposed.
    """
    observations: list[dict[str, Any]] = []
    binary_suffixes = {".ttf", ".tar", ".xz", ".gz", ".zip", ".png", ".jpg", ".jpeg", ".pdf"}
    for rel in tracked_files(root):
        path = root / rel
        if path.suffix.lower() in binary_suffixes or ''.join(path.suffixes[-2:]).lower() in {".tar.xz", ".tar.gz"}:
            continue
        try:
            with path.open("rb") as handle:
                prefix = handle.read(4096)
                if b"\0" in prefix:
                    continue
                data = prefix + handle.read()
        except OSError:
            continue
        text = data.decode("utf-8", errors="ignore")
        for category, pattern in IDENTIFIER_PATTERNS.items():
            for match in pattern.finditer(text):
                value = match.group(0)
                classification, action = classify_identifier(rel, category, value)
                observations.append({
                    "path": rel,
                    "line": text.count("\n", 0, match.start()) + 1,
                    "category": category,
                    "match_sha256": hashlib.sha256(value.encode()).hexdigest(),
                    "classification": classification,
                    "action": action,
                })
    return sorted(observations, key=lambda x: (x["path"], x["line"], x["category"], x["match_sha256"]))


def scan_count_key(observation: dict[str, Any]) -> str:
    return "|".join((observation["path"], observation["category"], observation["classification"]))


def scan_counts(
    root: Path = ROOT,
    observations: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    if observations is None:
        observations = scan_identifier_patterns(root)
    counts = Counter(scan_count_key(x) for x in observations)
    return dict(sorted(counts.items()))


def governance_scan_violations(
    root: Path = ROOT,
    observations: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Compare the live repository scan with the canonical non-payload registry."""
    contract = load_governance_contract(root)
    actual = scan_counts(root, observations)
    expected = contract.identifier_scan.expected_counts
    violations: list[str] = []
    for key, count in sorted(actual.items()):
        if key not in expected:
            violations.append(f"unregistered identifier observation: {key} count={count}")
        elif count != expected[key]:
            violations.append(f"identifier count moved: {key} expected={expected[key]} actual={count}")
    for key, count in sorted(expected.items()):
        if key not in actual:
            violations.append(f"expected registered observation absent: {key} expected={count}")
    return violations
