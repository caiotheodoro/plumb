# plumb — agent operating rules

plumb is a benchmark for checking synthetic G702/G703 pay applications with a deterministic oracle, explicit cheap floors, and machine-readable evidence.

Rules:

- Never hand-edit the README block between the status markers. Run `make status` after changing a committed result file.
- `CONTRACTS.md` is fixed. A contract change needs a `docs/DECISIONS.md` entry before implementation.
- `docs/DECISIONS.md` entries are append-only. Never rewrite frozen text.
- The stopped v0.6 scan-packet family is terminal frozen evidence: do not rerun, revive, or cosmetically rewrite it.
- Numbers in prose come from tracked artifacts. `docs/CLAIMS.json` is the claim ledger.
- Training runs on AWS only (`g5.xlarge`, A10G 24 GB); stop the instance after use. Do not train on the laptop.
- Do not invent model outcomes, human labels, external reviews, or unavailable evidence.

Commands:

```bash
make validate
make status
# after the engineering/repro branch lands: make reproduce
```

Map: `forge/` generator and oracle; `eval/` floors, audits and scoring; `model/` extract adapter work; `curriculum/` Path A curriculum work; `docs/CLAIMS.json` claims; `docs/PLAN-STATUS.md` open promises.
