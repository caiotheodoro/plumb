# OCR support matrix and canonical instrument boundary

This is premeasurement harness policy under `docs/DECISIONS.md` R46. It is not an OCR benchmark outcome, pilot, freeze, arm measurement, model result, or portability claim.

## Support matrix

| lane | status | what it proves |
|---|---|---|
| canonical pinned linux/amd64 OCI runtime | supported evidence environment; the **only supported live-OCR evidence** lane | full live render + OCR + parse roundtrip inside one declared instrument |
| noncanonical native Linux OCR | development / **diagnostic-only** | local debugging only; no cross-host evidence claim |
| native macOS/Homebrew OCR | **unsupported for live-OCR evidence** unless separately hermetically pinned | parser fixture/unit tests only |
| no canonical runtime | **fail closed / no evidence claim** | no silent approximation and no evidence claim |

The canonical runtime is linux/amd64 built from `ubuntu@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd`. The image recipe pins the Ubuntu Tesseract package versions, records executable/library/traineddata hashes, uses the locked Python dependency resolution, fixes the OCR argv, and emits a positive fingerprint. A host that merely happens to resemble the runtime is not evidence unless the positive marker and declared OCI digest match and every fingerprint field agrees.

## Unweakened evidence gate

Inside the canonical environment the mandatory **30**-scan clean live render+OCR+parse roundtrip remains **unweakened**: the same task draw, both governed OCR passes, exact pass agreement, the same semantic fields, the same tolerance, and parse misses remain failures. There is no sampling, skip, xfail, retry, tolerance relaxation, artifact-dependent pass conversion, or hiding of a `parse-miss`.

Outside that environment, tests explicitly verify refusal/support classification or parser behavior from fixtures. That is a declared boundary, not equivalent native cross-host live-OCR coverage. The prior macOS/Homebrew failure remains evidence that native macOS is outside the instrument boundary; it is not erased or converted into a pass.

## Parser fixtures

Cross-platform parser regression uses immutable JSON fixtures in `eval/tests/fixtures/ocr/`. Each fixture carries the input PNG hash, generating host/platform/architecture, exact engine/runtime/argv provenance available at collection, raw TSV and its hash, and the governed expected parser outcome. `manifest.json` pins exact fixture bytes. A fixture tests deterministic parser behavior only; it never asserts that a future live engine will emit the same TSV.

## Diagnostics

Failure-only diagnostics may be written outside the repository when `PLUMB_OCR_DIAG_DIR` is set. They are bounded to at most four failing scans, per-file and total byte caps, an allowlisted file set, and a sha256 manifest. They are post hoc boundary evidence only. Tests must not read them back, use them as gold input, retry because of them, skip because of them, or convert failure into pass.

## Coordinate reconstruction

The R43-R45 coordinate reconstruction remains unchanged inside the pinned instrument. R46 does not tune tau, PSM choices, grouping thresholds, or parser heuristics. Any future change requires its own dated premeasurement governance entry.
