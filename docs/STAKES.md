# Stakes: who uses the verdict, and what a wrong one costs

## User

The user is the **payer-side reviewer of a monthly G702/G703**: an architect
or owner's representative, a lender's draw reviewer, or a general
contractor's accounts-payable reviewer for subcontractor applications. Under
the AIA forms, the architect certifies that payment is due (AIA,
"Instructions: G703–1992, Continuation Sheet",
https://help.aiacontracts.com/hc/en-us/articles/1500009308302-Instructions-G703-1992-Continuation-Sheet,
accessed 2026-12-09). One construction-software vendor's guide names the
property owner, the general contractor and the lender as the parties who
review the pay app (Procore, "Subcontractor's Guide to the AIA G703
Continuation Sheet", https://procore.com/library/aia-g703-continuation-sheet,
accessed 2026-12-09). The Procore page is a vendor source and is used only
for that limited role-identification context, not as evidence of error rates,
review minutes, savings, or product performance.

## Decision

The reviewer decides whether to **certify and pay**, **hold**, or **return
the application for correction**. plumb is decision support for that review,
not an automatic payment decision.

## Who loses what

- A missed exception in the contractor's favour: the payer pays the misstated
  amount until it is caught. Unit: dollars, `missed_usd_per_form`.
- A missed `WAIVER_MISSING`: the payer carries lien exposure for the
  unwaived amount. Unit: dollars of exposure, `unwaived_usd_per_form`. This
  is exposure, not money paid twice, and it is excluded from the loss total.
- A false exception: the reviewer spends time clearing it. Unit: minutes and
  reviewer-hours, `review_hours_per_form`; the dollar conversion is
  `review_usd_per_form`.
- A false FLAG on a clean form: the contractor's payment is held. Unit:
  rate of held clean forms, `held_clean_rate`. No sourced holding-cost rate
  exists in the repo, so this is not converted to dollars.
- A PASS verdict on a FLAG-gold form is `passed_flag_rate`; its dollar
  component is already in `missed_usd_per_form` when the missed exception has
  a money field.

## What the dollars are

The dollar amounts are the generator's injection sizes, not an estimate of
errors on real pay applications. Real error sizes have not been measured
here. `DOUBLE_COUNT` can price a whole duplicated line and `OVERPAYMENT` can
price 10% of a line contract, so the per-type breakdown must be read beside
any total.

The wage inputs in the current generated artifact are labelled **sourced**
for May 2025: $55.28/hour primary (construction managers) and $40.23/hour
sensitivity (accountants and auditors), accessed 2026-12-10. Direct HTTPS
requests to `www.bls.gov` from this cloud VM returned HTTP 403, so the BLS
page content was observed through the read-only `r.jina.ai` text-rendering
path recorded in `docs/PRICED.json`; this is not represented as a direct
browser render or external review. The 15 minutes per false exception is
assumed, with 5 and 30 minutes as sensitivity values.

## What a model adds

If the reviewer already has the figures as structured text, a short program
does the check: the committed rule-program row scores verdict accuracy 0.997
on v0.2 and v0.3 (`docs/LM_ZERO_SHOT.json`,
`rule_program_full_benchmark`). A trained model earns its cost only where the
figures arrive as images and extraction is exact enough for the program's
verdict to survive. That is the head-to-head question prepared in issue #23,
not a result claimed here.

## Boundary

plumb is decision support only. A qualified human remains responsible for
certification, payment, holding, or return decisions. See
`docs/DOMAIN_GOVERNANCE.md`: provenance, privacy/redaction, contestability,
and human-review constraints are part of the product boundary.
