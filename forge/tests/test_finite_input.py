"""Finite-number validation at the schema and oracle seams."""

import math

import pytest
from pydantic import ValidationError

from plumb_forge.schema import ContractContext, PayApplication, SOVLine
from plumb_forge.verify import NonFiniteInputError, verify


def _valid_pair():
    line = SOVLine(description="line 1", contract_amount=100.0,
                   percent_complete=0.5, this_period=50.0,
                   cumulative=50.0, balance=50.0)
    payapp = PayApplication(lines=[line], completed_stored=50.0,
                            less_retainage=5.0, prior_payments=0.0,
                            current_due=45.0)
    ctx = ContractContext(contract_sum=100.0, retainage_pct=0.1,
                          prior_cumulative={"line 1": 0.0},
                          waiver_amount=45.0)
    return payapp, ctx


def test_schema_rejects_nan_and_infinite_numeric_fields():
    with pytest.raises(ValidationError):
        SOVLine(description="x", contract_amount=math.nan,
                percent_complete=0.0, this_period=0.0,
                cumulative=0.0, balance=0.0)
    with pytest.raises(ValidationError):
        ContractContext(contract_sum=math.inf, retainage_pct=0.1,
                        prior_cumulative={})
    with pytest.raises(ValidationError):
        ContractContext(contract_sum=100.0, retainage_pct=0.1,
                        prior_cumulative={"x": -math.inf})
    with pytest.raises(ValidationError):
        PayApplication(lines=[], completed_stored=math.nan,
                       less_retainage=0.0, prior_payments=0.0,
                       current_due=0.0)


def test_oracle_never_passes_nonfinite_input_even_after_mutation():
    payapp, ctx = _valid_pair()
    assert verify(payapp, ctx).verdict == "PASS"

    payapp.lines[0].contract_amount = math.nan  # mutation bypasses schema validation
    with pytest.raises(NonFiniteInputError, match=r"payapp\.lines\[0\]\.contract_amount"):
        verify(payapp, ctx)

    payapp, ctx = _valid_pair()
    ctx.prior_cumulative["line 1"] = math.inf
    with pytest.raises(NonFiniteInputError, match="prior_cumulative"):
        verify(payapp, ctx)
