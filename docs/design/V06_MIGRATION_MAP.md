# v0.6 frozen-code migration map (preparation only)

The stopped v0.6 scan-packet family is not revived here. This map exists so a
future owner-approved migration can separate reusable harness code from the
frozen evidence implementation without pretending that the frozen evidence
changed.

## Required ordering

1. Create annotated tag `v06-frozen-code` at `d1efee194de0905f3ec16c8186da355bec737ace`,
   the exact `code_commit` recorded in `artifacts/v06/freeze.json` (tree
   sha256 `889c6d5b4e7e0e30bcdae5bce034322eaa3fe31a732889e1c05f4af8cad34bec`).
   **Blocked:** this autonomous wave may not push tags or decide the immutable
   milestone without owner approval.
2. Copy, do not edit in place, reusable OCR/layout/pipeline utilities into a
   new non-frozen package path.
3. Leave `forge/scripts/v06_pipeline.py`, `forge/src/plumb_forge/v06_*.py`,
   `artifacts/v06/**`, and every recorded source/output hash byte-identical.
4. Re-run `make v06-evidence-verify` on a clone containing the raw gitignored
   evidence before deleting or replacing any import path.

## Migration table

| Frozen path | Proposed non-frozen home | Constraint |
|---|---|---|
| `forge/src/plumb_forge/v06_render.py` | `model/src/plumb_model/packet_render.py` | copy then compare rendered fixture bytes |
| `forge/src/plumb_forge/v06_oracle.py` / independent oracle | `eval/plumb_eval/packet_oracle.py` plus independent implementation | dual implementation agreement fixture required |
| `forge/src/plumb_forge/v06_leak.py` | `eval/plumb_eval/packet_leak.py` | no connection to registered v0.7 seeds until owner approves |
| `forge/scripts/v06_pipeline.py` | thin CLI wrappers only | frozen script remains for evidence verification |
| `artifacts/v06/**` | unchanged historical evidence | never rewrite |

## Fixture skeleton

`fixtures/v06_migration/render_fixture.json` names a future byte-identity
fixture. It intentionally contains no generated image bytes in this wave.
