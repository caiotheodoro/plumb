# Related work — verification-pending draft

**Status: not a verified related-work page.** Every external source below is
labelled `verification_pending` because this autonomous wave is not authorized
to re-open external primary sources or licences. No statement here is
load-bearing, and this file must not be renamed to `docs/RELATED-WORK.md` until
approved read-only verification opens the sources and licences. Trigger:
permitted source verification converts entries to verified or removes them.

## Prior-work leads supplied by issue #23, all `verification_pending`

| Source lead | What it appears to be | Relation to plumb, pending verification |
|---|---|---|
| FUNSD: Jaume et al., 2019, arXiv:1905.13538 | Form understanding in noisy scanned documents | Extraction/linking benchmark, not a payment-decision oracle |
| Vu & Nguyen, 2020, arXiv:2010.05322 | FUNSD annotation revision | Label-noise contrast with oracle-recomputed gold |
| CORD: Park et al., 2019 | Receipt parsing with line items and totals | Near analogue for line items; totals labelled rather than recomputed |
| SROIE: Huang et al., arXiv:2103.10213 | Scanned receipt OCR/key extraction | Field extraction comparator context |
| Kleister: Stanisławek et al., 2021, arXiv:2105.05796 | Key-information extraction from long formal documents | Extraction rather than reconciliation |
| DocVQA: Mathew et al., arXiv:2007.00398 | Document visual question answering | Reading score, not reconciliation score |
| DUE: Borchmann et al., NeurIPS 2021 | Document-understanding benchmark suite | Extraction/QA suite, no recompute oracle |
| VRDU: Wang et al., arXiv:2211.15421 | Template-split extraction benchmark | Contrast with signature-disjoint split |
| Laatiri et al., 2023, arXiv:2304.14936 | Template replication measurement | Prior overlap-leakage work |
| DocILE: Šimsa et al., arXiv:2302.05658 | Invoice key-information and line-item extraction | Nearest business-document extraction benchmark lead |
| Cui et al., 2021, arXiv:2111.08609 | Document AI survey | Background only |
| LayoutLMv3: Huang et al., arXiv:2204.08387 | Layout-aware document model | Rejected comparator candidate pending licence/output verification |
| Donut: Kim et al., arXiv:2111.15664 | OCR-free document transformer | Rejected comparator candidate pending licence/output verification |
| Gururangan et al., 2018, arXiv:1803.02324 | Annotation artifacts | Methodological lineage for model-free floors |
| Geirhos et al., 2020, arXiv:2004.07780 | Shortcut learning | Framing for twin-file audits |
| Catala: Merigoux et al., arXiv:2103.03198 | Rules as executable code | Prior art for deterministic oracles |
| Qwen2.5-VL-7B-Instruct model card | General vision-language model | Comparator A1/base model; licence and revision must be pinned |
| Tesseract | Open-source OCR engine | Comparator A3; licence/version must be verified and recorded |
| AIA G703 instructions | Form instructions | Domain ground for user/decision; verification pending |

## Draft lineage distinction, pending verification

What predates plumb: seeded generators, recompute oracles, model-free floors,
small-model LoRA, field-level extraction benchmarks, shortcut/artifact audits,
template-overlap measurement, and rules-as-code.

What plumb claims to add, with local artifacts only: a synthetic G702/G703
oracle over nine exception types; decision-level scoring of extraction by
recomputing over transcribed fields; position/cue twin files with paired gaps;
contamination gates; a deterministic program ceiling; and (once issue #21
lands) priced misses and false flags. These are claims about this repository's
artifacts, not external-source claims.

## Comparator disposition draft

Picked pending freeze: A1 zero-shot Qwen2.5-VL-7B-Instruct, A2 plumb's trained
extractor, A2-pub as a descriptive single-run row, and A3 Tesseract 5 plus the
gold-blind fixed-layout parser. Rejected pending verification: Donut-CORD and
LayoutLMv3-FUNSD because their output schemas do not map to G702/G703 fields
without a new trained head; frontier APIs because pinned reproduction is
unavailable; the stopped v0.6 packet family because it is closed and must not
be revived.
