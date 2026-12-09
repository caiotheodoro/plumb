"""Executable checks for the non-measurement domain-governance correction."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from plumb_forge import domain_governance as dg
from plumb_forge.schema import ContractContext, Exception_, PayApplication, SOVLine, Task, Verdict

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"


def test_canonical_contract_validates_and_states_the_hard_boundaries():
    contract = dg.load_governance_contract(ROOT)
    assert contract.schema_ == dg.GOVERNANCE_SCHEMA
    assert contract.status == "non_measurement_domain_governance"
    boundary = contract.automated_decision_boundary
    assert boundary.decision_support_only is True
    assert boundary.automated_final_payment_determination is False
    assert boundary.automated_legal_determination is False
    assert boundary.qualified_human_review_required_before_action is True
    assert boundary.contestability_required_before_adverse_action is True
    privacy = contract.privacy_boundary
    assert privacy.benchmark_content_is_synthetic is True
    assert privacy.contractor_identifiers_in_benchmark_tasks is False
    assert privacy.personal_data_minimization_required is True
    assert privacy.redaction_required_before_external_sharing is True
    assert len(contract.public_document_sources) == 4


def test_public_document_register_is_provenance_not_payload():
    contract = dg.load_governance_contract(ROOT)
    by_id = {x.id: x for x in contract.public_document_sources}
    for source_id in ("aia-g702-product-page", "aia-g703-product-page"):
        source = by_id[source_id]
        assert source.license_terms_status == "restricted_or_uncertain"
        assert source.reuse_posture == "reference_only_no_payload_redistribution_without_verified_permission"
        assert source.payload_copied_in_governance_docs is False
        assert source.locator.startswith("https://aiacontracts.com/documents/")
        assert any("paid one-time-use" in fact for fact in source.public_facts)
    font = by_id["dejavu-license-artifact"]
    digest = hashlib.sha256((ROOT / font.locator).read_bytes()).hexdigest()
    assert font.sha256 == digest
    assert font.license_terms_status == "open_license_text_preserved"
    repo = by_id["repository-license"]
    assert repo.sha256 == hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest()


def test_no_paid_standard_form_payload_files_are_tracked():
    payload_suffixes = (
        ".pdf", ".doc", ".docx", ".xls", ".xlsx",
        ".png", ".jpg", ".jpeg", ".tif", ".tiff",
    )
    offenders = [
        path for path in dg.tracked_files(ROOT)
        if path.lower().endswith(payload_suffixes)
    ]
    assert offenders == []


def test_governance_docs_do_not_copy_identifier_payloads():
    email = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    for name in (
        "domain_governance.json",
        "DOMAIN_GOVERNANCE.md",
        "operational_review_envelope.schema.json",
    ):
        assert not email.search((DOCS / name).read_text()), name


def test_identifier_tripwire_scan_matches_registered_counts_without_payloads():
    observations = dg.scan_identifier_patterns(ROOT)
    contract = dg.load_governance_contract(ROOT)
    assert contract.identifier_scan.categories == list(dg.IDENTIFIER_PATTERNS)
    assert dg.governance_scan_violations(ROOT, observations) == []
    counts = dg.scan_counts(ROOT, observations)
    assert counts == contract.identifier_scan.expected_counts
    assert observations
    assert all("match" not in obs and "match_sha256" in obs for obs in observations)
    assert {x["classification"] for x in observations} == {
        dg.CLASS_PLACEHOLDER,
        dg.CLASS_IMMUTABLE_UPSTREAM,
    }


def test_identifier_scanner_classifies_unknown_content_as_blocking_triage():
    classification, action = dg.classify_identifier(
        "examples/new.txt", "email", "person" + "@example.org"
    )
    assert classification == dg.CLASS_UNCLASSIFIED
    assert action == "triage_required_before_any_external_sharing"


def test_canonical_task_schema_has_no_party_or_personal_identity_fields():
    forbidden = {
        "contractor",
        "subcontractor",
        "owner",
        "architect",
        "surety",
        "worker",
        "customer",
        "person",
        "name",
        "address",
        "email",
        "phone",
        "contact",
        "project",
    }

    def fields(model):
        for name, field in model.model_fields.items():
            yield name
            annotation = field.annotation
            if hasattr(annotation, "model_fields"):
                yield from fields(annotation)

    direct = set()
    for model in (Task, PayApplication, ContractContext, SOVLine, Verdict, Exception_):
        direct |= set(fields(model))
    tokens = {part for field in direct for part in field.lower().split("_")}
    assert not (tokens & forbidden)


def test_operational_envelope_schema_export_is_exactly_current():
    exported = json.loads((DOCS / "operational_review_envelope.schema.json").read_text())
    assert exported == dg.OperationalEnvelope.model_json_schema()
    assert exported["required"] == dg.load_governance_contract(ROOT).operational_envelope_required_fields


def test_synthetic_operational_envelope_is_valid_and_does_not_change_report():
    report = {"verdict": "FLAG", "exceptions": []}
    envelope = dg.synthetic_operational_envelope(report)
    assert dg.validate_operational_envelope(envelope) == []
    assert envelope["exception_report"] == report
    assert envelope["decision_support_only"] is True
    assert envelope["automated_final_payment_determination"] is False
    assert envelope["automated_legal_determination"] is False
    assert envelope["action_taken"] == "none_pending_qualified_human_review"
    assert envelope["qualified_human_review"]["completed"] is False


@pytest.mark.parametrize(
    "path,value",
    [
        (("automated_final_payment_determination",), True),
        (("automated_legal_determination",), True),
        (("decision_support_only",), False),
        (("contestability", "human_review_channel"), False),
        (("privacy", "direct_identifiers_in_output"), True),
    ],
)
def test_envelope_rejects_automated_determination_and_missing_safety_terms(path, value):
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    target = envelope
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any(path[-1] in error for error in errors)


def test_envelope_rejects_restricted_source_without_reference_only_posture():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "public_document_reference",
        "license_terms_status": "restricted_or_uncertain",
        "redaction_status": "applied",
        "reuse_posture": "copying allowed",
    })
    envelope["privacy"]["redaction_status"] = "applied"
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any("restricted/unknown terms" in error or "reuse_posture" in error for error in errors)


def test_envelope_rejects_source_whose_redaction_is_still_required():
    # "required_before_external_sharing" is an in-enum schema value: a document
    # whose redaction is still pending can be represented, but the custom
    # domain validator must reject the envelope.  This exercises the custom
    # unresolved-redaction branch rather than ordinary enum validation.
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "customer_supplied",
        "license_terms_status": "customer_authorized",
        "redaction_status": "required_before_external_sharing",
    })
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any("redaction is required before external sharing" in error for error in errors)


def test_envelope_rejects_non_synthetic_document_marked_not_applicable_synthetic():
    # The round-1 verification gap: a customer-supplied document must not
    # validate while claiming the synthetic-only redaction status.
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "customer_supplied",
        "license_terms_status": "customer_authorized",
        "redaction_status": "not_applicable_synthetic",
        "reuse_posture": "customer-authorized review only; no payload in output",
    })
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any("non-synthetic origin requires redaction status" in error for error in errors)


def test_envelope_rejects_incoherent_license_and_origin_combinations():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0]["license_terms_status"] = "open"
    errors = dg.validate_operational_envelope(envelope)
    assert any("synthetic_generated origin requires internal_synthetic" in error for error in errors)

    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "customer_supplied",
        "license_terms_status": "open",
        "redaction_status": "applied",
    })
    errors = dg.validate_operational_envelope(envelope)
    assert any("customer_supplied origin requires" in error for error in errors)


def test_envelope_rejects_empty_provenance_fields_even_when_explicitly_unknown():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "document_id": "",
        "role": "",
        "origin": "unknown",
        "license_terms_status": "unknown",
        "redaction_status": "applied",
        "reuse_posture": "reference_only_no_payload_redistribution_without_verified_permission",
    })
    envelope["privacy"]["redaction_status"] = "applied"
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any("document_id" in error for error in errors)
    assert any("role" in error for error in errors)


def test_envelope_accepts_explicitly_unknown_provenance_with_restricted_posture():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "unknown",
        "license_terms_status": "unknown",
        "redaction_status": "applied",
        "reuse_posture": "reference_only_no_payload_redistribution_without_verified_permission",
    })
    envelope["privacy"]["redaction_status"] = "applied"
    assert dg.validate_operational_envelope(envelope) == []


def test_envelope_rejects_unknown_origin_with_permissive_posture():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "unknown",
        "license_terms_status": "open",
        "redaction_status": "applied",
        "reuse_posture": "copying allowed",
    })
    envelope["privacy"]["redaction_status"] = "applied"
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any("unknown provenance requires" in error for error in errors)


def test_envelope_rejects_top_level_pending_or_incoherent_redaction_status():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "customer_supplied",
        "license_terms_status": "customer_authorized",
        "redaction_status": "applied",
        "reuse_posture": "customer-authorized review only; no payload in output",
    })
    # Top-level privacy status still claims the synthetic-only status while a
    # non-synthetic document is present: incoherent, must be rejected.
    errors = dg.validate_operational_envelope(envelope)
    assert any("not_applicable_synthetic redaction status is incoherent" in error for error in errors)

    envelope["privacy"]["redaction_status"] = "required_before_external_sharing"
    errors = dg.validate_operational_envelope(envelope)
    assert any("redaction is required before external sharing" in error for error in errors)


def test_customer_supplied_document_can_be_represented_after_redaction():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["source_documents"][0].update({
        "origin": "customer_supplied",
        "license_terms_status": "customer_authorized",
        "redaction_status": "applied",
        "reuse_posture": "customer-authorized review only; no payload in output",
    })
    envelope["privacy"]["redaction_status"] = "applied"
    assert dg.validate_operational_envelope(envelope) == []


def test_envelope_rejects_identifier_shaped_content_without_copying_it_to_errors():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    probe_address = "person" + "@example.org"
    envelope["qualified_human_review"]["reviewer_reference"] = probe_address
    errors = dg.validate_operational_envelope(envelope)
    assert errors
    assert any("email" in error and "direct identifier-shaped" in error for error in errors)
    assert all(probe_address not in error for error in errors)
    with pytest.raises(dg.DomainGovernanceError):
        dg.require_operational_envelope(envelope)


def test_completed_review_requires_opaque_reference_and_allows_only_human_action():
    envelope = dg.synthetic_operational_envelope({"verdict": "PASS", "exceptions": []})
    envelope["qualified_human_review"]["completed"] = True
    assert dg.validate_operational_envelope(envelope)

    envelope["qualified_human_review"].update({
        "reviewer_reference": "opaque-review-event-001",
        "reviewed_at_utc": "2026-12-09T04:00:00Z",
    })
    # A completed review with no action is valid, but the action enum cannot
    # silently become human-approved unless review is complete.
    assert dg.validate_operational_envelope(envelope) == []
    envelope["action_taken"] = "human_approved_after_review"
    assert dg.validate_operational_envelope(envelope) == []

    envelope["qualified_human_review"]["completed"] = False
    assert dg.validate_operational_envelope(envelope)
