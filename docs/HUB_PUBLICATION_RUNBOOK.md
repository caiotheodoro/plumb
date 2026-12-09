# Hub publication runbook — owner-triggered, not executed in wave 1

This runbook prepares issue #25 without inventing live Hub revisions, sha256
values, owner decisions, publication venues, or external adoption.

## Completed offline preparation

- `scripts/hub_check.py` validates `plumb.hub/1` manifests and compares pinned
  files by sha256. It is read-only and uses no token.
- `scripts/hub_publish.py` encodes the manual upload path. It fails closed
  unless `HF_TOKEN` is present in the environment and `--yes` is supplied by
  an authorized operator.
- `eval/tests/test_hub_manifest.py` tests validation, drift detection,
  provenance requirements, and fail-closed behaviour entirely offline.
- `make hub-check` / `make hub-publish` are manual targets. Neither is in
  `make reproduce`; both require operator action or network context.
- `.github/workflows/hub.yml` is a read-only scheduled/dispatch draft that
  performs no upload and uses no secrets. It skips cleanly until a real
  `docs/HUB.json` exists.

## Exact blockers

1. Hugging Face uploads and live revision queries require network access and
   an owner-authorized token. Neither is available to this agent.
2. Real revisions and file sha256 values are unknowable until upload/query.
   They must not be invented, so no final `docs/HUB.json` is committed here.
3. README links carrying pinned revisions wait for that real manifest.
4. `CITATION.cff` requires the owner's chosen author line, version and release
   date. Those fields are deliberately blank here:

   - author: `<owner decision>`
   - version: `<owner decision>`
   - date-released: `<owner decision>`
   - write-up venue/URL: `<owner decision>`

5. The 7B adapter publication depends on issue #7 adapter/evidence recovery.
6. External use, citations, stars, dependents and arranged uptake are outcomes,
   not tasks, and must not be fabricated or solicited as fake evidence.

## Seeded local generation checklist for an authorized operator

Run only after inspecting the current Makefile and confirming the checks:

```sh
make rebuild
make bench-gen bench-gen-v03 bench-gen-v04 bench-gen-v05
make floors-check v04-check
```

Then build a `plumb.hub_publish_plan/1` file outside git or in a temporary
operator workspace. Upload cards last, after the data configs they name exist.
After upload, inspect the generated `docs/HUB.json`, commit it separately, and
run `make hub-check` in the authorized network environment.

Never put `HF_TOKEN` in a file, CI job, commit message, shell history entry,
or `docs/HUB.json`.
