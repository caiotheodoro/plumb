#!/usr/bin/env python3
"""Locally trained baseline for the shortcut gap (docs/DECISIONS.md R8).

  data        generate the two training files, cache both benchmark files,
              run the contamination check -> docs/artifacts/trained_baseline/DATA.json
  train       train one cell (--arch pos|nopos, --train fixed|random) for
              seeds 0..9 and store per-task predictions and an effort record
              -> docs/artifacts/trained_baseline/runs-<arch>-<train>.json
              NEEDS torch (not a repo dependency; any CPU build works).
  aggregate   re-score the stored predictions and write
              docs/TRAINED_BASELINE.json. numpy only. `--check` fails if the
              committed file differs from a fresh aggregation.

`aggregate` never retrains: torch is not bit-reproducible across machines, so
the checked claim is "these stored predictions score this", not "training
again gives these weights".

The recipe is fixed: no search, no early stopping, no model selection. Seed
777 (both benchmark files) is used for scoring only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "forge" / "src"))
sys.path.insert(0, str(ROOT / "eval"))

ART = ROOT / "docs" / "artifacts" / "trained_baseline"
DATA_DIR = ROOT / "forge" / "data"
TRAIN_SEED, TRAIN_N, TRAIN_POSITION_SEED = 4242, 1000, 304
K = 12  # line slots; the generator emits at most 8 + 3 decoys + 1 duplicate
RECIPE = {"d_model": 64, "layers": 2, "heads": 4, "feed_forward": 128,
          "dropout": 0.0, "line_features": 8, "summary_features": 11,
          "outputs": 9, "threshold": 0.5, "epochs": 60, "batch": 50,
          "optimizer": "AdamW lr 1e-3 weight_decay 0.01",
          "schedule": "OneCycleLR max_lr 2e-3", "loss": "BCE with logits",
          "selection": "none (fixed recipe, last step)"}


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _hardware() -> str:
    model, flags = "unknown CPU", set()
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                model = ln.split(":", 1)[1].strip()
            elif ln.startswith("flags"):
                flags = set(ln.split(":", 1)[1].split())
                break
    except OSError:
        pass
    simd = [f for f in ("avx", "avx2", "avx512f", "fma") if f in flags]
    return (f"{platform.machine()}, {os.cpu_count()} logical CPUs, {model}, "
            f"SIMD {'/'.join(simd) or 'none listed'}, no GPU used")


class Effort:
    """Observed process effort. Nothing here is an estimate."""

    def __init__(self, threads: int):
        self.threads = threads
        self.t0, self.utc0 = time.time(), _utc()
        self.load0 = open("/proc/loadavg").read().split()[:3]

    def done(self) -> dict:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {"observed": True, "utc_start": self.utc0, "utc_end": _utc(),
                "wall_s": round(time.time() - self.t0, 2),
                "cpu_user_s": round(ru.ru_utime, 2),
                "cpu_sys_s": round(ru.ru_stime, 2),
                "max_rss_mb": round(ru.ru_maxrss / 1024),
                "threads": self.threads,
                "loadavg_start": self.load0,
                "loadavg_end": open("/proc/loadavg").read().split()[:3],
                "hardware": _hardware(), "python": platform.python_version(),
                "gpu_seconds": 0, "external_cost_usd": 0, "model_api_calls": 0}


def _load(path: Path):
    from plumb_forge.schema import Task
    return [Task.model_validate_json(ln) for ln in path.read_text().splitlines()
            if ln.strip()]


def _file_record(path: Path, tasks) -> dict:
    from plumb_forge.version import tasks_version

    from plumb_eval import floors as F
    return {"file": path.name, "n": len(tasks),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "signature_digest_sha256": F.signature_digest(tasks),
            "seed": tasks[0].seed, "position_seed": tasks[0].position_seed,
            "benchmark_version_of_generator_mode": tasks_version(tasks),
            "n_flag": sum(1 for t in tasks if t.expected.verdict == "FLAG"),
            "line_level_gold_on_first_or_last_line": F.first_last_share(tasks)}


def _train_paths(data_dir: Path) -> dict:
    return {"fixed": data_dir / f"train.seed{TRAIN_SEED}.fixed.jsonl",
            "random": data_dir / f"train.seed{TRAIN_SEED}.pos{TRAIN_POSITION_SEED}.jsonl"}


def cmd_data(opts) -> int:
    from plumb_forge import contamination
    from plumb_forge.generate import benchmark_tasks
    from plumb_forge.verify import verify

    from plumb_eval import gap
    ef = Effort(threads=1)
    data_dir = Path(opts.data_dir)
    a, b = gap.benchmark_pair(data_dir, expect=gap.committed_digests())
    files = {"benchmark_v0.2": _file_record(gap._cache_path("0.2", data_dir), a),
             "benchmark_v0.3": _file_record(gap._cache_path("0.3", data_dir), b)}
    train = {}
    for name, path in _train_paths(data_dir).items():
        pos = None if name == "fixed" else TRAIN_POSITION_SEED
        if not path.exists():
            ts = benchmark_tasks(TRAIN_SEED, TRAIN_N, pos, partition="train")
            path.write_text("".join(t.model_dump_json() + "\n" for t in ts))
        ts = _load(path)
        assert all(t.seed == TRAIN_SEED and t.partition == "train" for t in ts)
        assert all(t.expected == verify(t.payapp, t.context) for t in ts)
        train[name] = ts
        files[f"train_{name}"] = _file_record(path, ts)
    cont = {}
    for tn, ts in train.items():
        for bn, bs in (("v0.2", a), ("v0.3", b)):
            r = contamination.report(ts, bs)
            cont[f"train_{tn} vs benchmark_{bn}"] = {
                k: r[k] for k in ("n_train", "n_eval", "exact_overlap",
                                  "near_duplicates", "template_overlap", "tol")}
    clean = all(c["exact_overlap"] == 0 and c["near_duplicates"] == 0
                for c in cont.values())
    out = {"what": "Data files behind docs/TRAINED_BASELINE.json. The files "
                   "are regenerated by `trained_baseline.py data`, not committed.",
           "files": files, "contamination": {"clean": clean, "pairs": cont},
           "effort": ef.done()}
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "DATA.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["contamination"], indent=1))
    return 0 if clean else 2


def _v07_file_meta(path: Path, tasks) -> dict:
    from plumb_eval.floors import image_digest, signature_digest
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n": len(tasks),
        "signature_digest": signature_digest(tasks),
        "image_digest": image_digest(tasks),
    }


def _authenticate_v07_train_file_inputs(tpath: Path, train, eval_paths: list[Path], eval_rows: list[list], seeds_file: str | None) -> dict:
    """Fail unless custom train/eval files are exactly the post-freeze artifacts."""
    if not seeds_file:
        raise SystemExit("--train-file requires --seeds-file pointing at the authenticated post-freeze seeds artifact")
    spath = Path(seeds_file)
    if not spath.exists():
        raise SystemExit(f"seeds artifact {spath} does not exist")
    seed_obj = json.loads(spath.read_text())
    if seed_obj.get("schema") != "plumb.v07_seeds/1" or seed_obj.get("benchmark_version") != "0.7":
        raise SystemExit("--seeds-file is not a v0.7 seeds artifact")
    from plumb_eval import v07
    seed_errors = v07.validate_seeds_payload(seed_obj)
    if seed_errors:
        raise SystemExit("--seeds-file is structurally invalid: " + "; ".join(seed_errors))
    if not seed_obj.get("contamination", {}).get("clean"):
        raise SystemExit("--seeds-file does not record a clean post-freeze contamination gate")
    files = seed_obj.get("files")
    if not isinstance(files, dict):
        raise SystemExit("--seeds-file has no post-freeze file digests")
    required_files = {f"eval-{i}.jsonl" for i in range(5)} | {"train-tab.jsonl", "train-text.jsonl", "ornith-spec.jsonl"}
    if set(files) != required_files:
        raise SystemExit("--seeds-file file digest key set differs from the registered v0.7 data files")
    if tpath.name != "train-tab.jsonl":
        raise SystemExit("--train-file must be the authenticated train-tab.jsonl")
    checks = [("train-tab.jsonl", tpath, train)] + [
        (f"eval-{i}.jsonl", path, rows) for i, (path, rows) in enumerate(zip(eval_paths, eval_rows, strict=True))
    ]
    canonical = [f"eval-{i}.jsonl" for i in range(5)]
    if [p.name for p in eval_paths] != canonical:
        raise SystemExit("--train-file mode requires exactly eval-0.jsonl through eval-4.jsonl in canonical order")
    records = {}
    for name, path, rows in checks:
        want = files.get(name)
        if not isinstance(want, dict):
            raise SystemExit(f"seeds artifact has no digest entry for {name}")
        got = _v07_file_meta(path, rows)
        if set(got) != set(want) or any(got[k] != want[k] for k in got):
            raise SystemExit(f"{path} is not the authenticated post-freeze {name} recorded in the seeds artifact")
        records[name] = {"path": str(path), **got}
    return {
        "seeds_file": str(spath),
        "seeds_sha256": hashlib.sha256(spath.read_bytes()).hexdigest(),
        "train": records["train-tab.jsonl"],
        "eval_files": [records[f"eval-{i}.jsonl"] for i in range(5)],
    }


def cmd_train(opts) -> int:
    os.environ["OMP_NUM_THREADS"] = str(opts.threads)
    ef = Effort(threads=opts.threads)
    import numpy as np
    import torch
    import torch.nn as nn
    torch.set_num_threads(opts.threads)
    from plumb_forge.schema import HISTORICAL_EXCEPTION_TYPES
    from plumb_forge.score import summarize
    from plumb_forge.verify import types_of, verify

    from plumb_eval import gap
    from plumb_eval.trained import score_masks
    TYPES = list(HISTORICAL_EXCEPTION_TYPES)
    data_dir = Path(opts.data_dir)
    custom_file = bool(getattr(opts, "train_file", None))
    if bool(opts.train) == custom_file:
        raise SystemExit("pass exactly one of --train {fixed,random} or --train-file")
    if custom_file:
        # v0.7 mode: train the unchanged R8 recipe on an authenticated caller-
        # supplied file and emit v0.7 row objects.  Evaluation files are
        # explicit, or exactly eval-0 through eval-4 beside the train file.
        # No file is invented and no cached v0.2/v0.3
        # benchmark is consulted.
        tpath = Path(opts.train_file)
        if not tpath.exists():
            raise SystemExit(f"train file {tpath} does not exist")
        if not opts.out_dir:
            raise SystemExit("--train-file requires an explicit --out-dir")
        train = _load(tpath)
        if not train or any(t.partition != "train" for t in train):
            raise SystemExit("--train-file rows must all be partition train")
        eval_names = list(opts.eval_file or [])
        if not eval_names:
            eval_names = [str(tpath.parent / f"eval-{i}.jsonl") for i in range(5)]
        eval_paths = [Path(name) for name in eval_names]
        missing = [str(p) for p in eval_paths if not p.exists()]
        if missing:
            raise SystemExit("missing authenticated evaluation files: " + ", ".join(missing))
        eval_rows = []
        eval_tasks = []
        for ep in eval_paths:
            rows = _load(ep)
            eval_rows.append(rows)
            eval_tasks.extend(rows)
        if len({t.task_id for t in eval_tasks}) != len(eval_tasks):
            raise SystemExit("duplicate task ids across evaluation files")
        if {t.benchmark_version for t in eval_tasks} != {"0.7"}:
            raise SystemExit("--train-file mode evaluates only benchmark_version 0.7 rows")
        auth = _authenticate_v07_train_file_inputs(
            tpath, train, eval_paths, eval_rows, getattr(opts, "seeds_file", None),
        )
        eval_file_records = auth["eval_files"]
        sets = {"train": train, "v0.7": eval_tasks}
        data = None
    else:
        data = json.loads((ART / "DATA.json").read_text())
        if not data["contamination"]["clean"]:
            raise SystemExit("contamination check is not clean; refusing to train")
        a, b = gap.benchmark_pair(data_dir, expect=gap.committed_digests())
        tpath = _train_paths(data_dir)[opts.train]
        if hashlib.sha256(tpath.read_bytes()).hexdigest() != \
                data["files"][f"train_{opts.train}"]["sha256"]:
            raise SystemExit(f"{tpath} is not the file recorded in DATA.json")
        train = _load(tpath)
        assert all(t.seed != 777 for t in train)
        sets = {"train": train, "v0.2": a, "v0.3": b}
    assert all(t.expected == verify(t.payapp, t.context) for t in train)

    def slog(x, c=1.0):
        x = np.asarray(x, dtype=np.float64) * c
        return np.sign(x) * np.log1p(np.abs(x))

    def line_feats(ln, c):
        pr = c.prior_cumulative.get(ln.description, 0.0)
        money = [ln.contract_amount, ln.this_period, ln.cumulative, ln.balance, pr]
        # residuals in cents, so a one-cent error is visible after the log
        diffs = [ln.cumulative - ln.contract_amount, ln.this_period - (ln.cumulative - pr)]
        return list(slog(money)) + [ln.percent_complete] + list(slog(diffs, 100.0))

    def summ_feats(t):
        p, c = t.payapp, t.context
        co = c.change_orders[0]
        return list(slog([c.contract_sum, p.completed_stored, p.less_retainage,
                          p.prior_payments, p.current_due, c.waiver_amount,
                          co.approved_amount, co.applied_amount])) + [
            c.retainage_pct, len(p.lines),
            len(p.lines) - len({ln.description for ln in p.lines})]

    def tens(ts):
        n = len(ts)
        L = np.zeros((n, K, 8), np.float32)
        M = np.zeros((n, K), bool)
        S = np.zeros((n, 11), np.float32)
        FI = np.zeros((n, K), np.int64)
        BI = np.zeros((n, K), np.int64)
        for i, t in enumerate(ts):
            nl = len(t.payapp.lines)
            assert nl <= K
            for j, ln in enumerate(t.payapp.lines):
                L[i, j] = line_feats(ln, t.context)
                M[i, j] = True
                FI[i, j] = j
                BI[i, j] = nl - 1 - j
            S[i] = summ_feats(t)
        Y = np.array([[int(ty in types_of(t.expected)) for ty in TYPES]
                      for t in ts], np.float32)
        return L, M, S, FI, BI, Y

    X = {k: tens(v) for k, v in sets.items()}
    Lt, Mt, St = X["train"][0], X["train"][1], X["train"][2]
    lm, ls = Lt[Mt].mean(0), Lt[Mt].std(0) + 1e-6   # train statistics only
    sm, ss = St.mean(0), St.std(0) + 1e-6

    def prep(x):
        L, M, S, FI, BI, Y = x
        L = (L - lm) / ls * M[..., None]
        S = (S - sm) / ss
        return [torch.from_numpy(v) for v in
                (L.astype(np.float32), M, S.astype(np.float32), FI, BI, Y)]

    T = {k: prep(v) for k, v in X.items()}
    d = RECIPE["d_model"]

    class Net(nn.Module):
        def __init__(self, pos: bool):
            super().__init__()
            self.pos = pos
            self.line = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
            self.summ = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d))
            self.fe, self.be = nn.Embedding(K, d), nn.Embedding(K, d)
            self.enc = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, RECIPE["heads"], RECIPE["feed_forward"],
                                           dropout=0.0, batch_first=True,
                                           norm_first=True),
                RECIPE["layers"], enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(TYPES)))

        def forward(self, L, M, S, FI, BI):
            h = self.line(L)
            if self.pos:
                h = h + self.fe(FI) + self.be(BI)
            h = torch.cat([self.summ(S)[:, None], h], 1)
            pad = torch.cat([torch.zeros(len(M), 1, dtype=torch.bool), ~M], 1)
            return self.head(self.enc(h, src_key_padding_mask=pad)[:, 0])

    epochs, bs = RECIPE["epochs"], RECIPE["batch"]
    runs = []
    for seed in opts.seeds:
        w0, c0 = time.time(), time.process_time()
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        net = Net(opts.arch == "pos")
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
        Ltr, Mtr, Str, FItr, BItr, Ytr = T["train"]
        n = len(Ytr)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=2e-3, total_steps=epochs * (n // bs))
        steps = 0
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(Ltr[idx], Mtr[idx], Str[idx], FItr[idx], BItr[idx]), Ytr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                steps += 1
        net.eval()
        masks, point = {}, {}
        raw_logits = None
        with torch.no_grad():
            for name in ("train",) + tuple(k for k in sets if k != "train"):
                logits = net(*T[name][:5])
                if custom_file and name == "v0.7":
                    raw_logits = logits.numpy().astype(np.float32, copy=True)
                P = (logits > 0).numpy().astype(int)
                m = [int(sum(int(bit) << j for j, bit in enumerate(row))) for row in P]
                s = summarize(score_masks(sets[name], m))
                point["train_fit" if name == "train" else "v" + name[1:]] = {
                    k: round(s[k], 4) for k in
                    ("severity_weighted_recall", "verdict_accuracy", "precision")}
                if name != "train":
                    masks[name] = m
        run_row = {"seed": seed,
                   "parameters": sum(p.numel() for p in net.parameters()),
                   "steps": steps,
                   "final_train_loss": round(float(loss.detach()), 5),
                   "wall_s": round(time.time() - w0, 2),
                   "cpu_s": round(time.process_time() - c0, 2),
                   "point_estimates_at_train_time": point,
                   "predicted_type_mask": masks}
        if custom_file:
            if raw_logits is None:
                raise SystemExit("internal error: v0.7 raw logits were not captured")
            run_row["raw_output_v07_f32_hex"] = [row.tobytes().hex() for row in raw_logits]
        runs.append(run_row)
        print(opts.arch, opts.train, seed, point, runs[-1]["cpu_s"], flush=True)
    if custom_file:
        from plumb_forge.verify import _SEV

        def spec_for(mask: int):
            return [[ty.value, _SEV[ty].value, ""]
                    for j, ty in enumerate(TYPES) if mask >> j & 1]

        outdir = Path(opts.out_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        ids_sha = hashlib.sha256("\n".join(t.task_id for t in eval_tasks).encode()).hexdigest()
        arm = opts.arm or outdir.name
        train_sha = hashlib.sha256(tpath.read_bytes()).hexdigest()
        for run in runs:
            mask = run["predicted_type_mask"]["v0.7"]
            pred = [spec_for(int(m)) for m in mask]
            raw_name = f"{arm}-seed{run['seed']}.raw.jsonl"
            raw_path = outdir / raw_name
            with raw_path.open("w") as rawf:
                for task, raw_hex in zip(eval_tasks, run["raw_output_v07_f32_hex"], strict=True):
                    rawf.write(json.dumps({
                        "task_id": task.task_id,
                        # The tabular model's generation-side output is the exact
                        # float32 logit vector bytes, hex-encoded; it is not a text completion.
                        "raw_completion": json.dumps({"logits_f32_hex": raw_hex}, separators=(",", ":")),
                    }, separators=(",", ":")) + "\n")
            raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            row = {
                "schema": "plumb.v07_rows/1",
                "arm": arm,
                "seed": run["seed"],
                "benchmark_version": "0.7",
                "task_ids_sha256": ids_sha,
                "pred": pred,
                "training": {
                    "arch": opts.arch,
                    "train_file": "train-tab.jsonl",
                    "train_file_sha256": train_sha,
                    "seeds_sha256": auth["seeds_sha256"],
                    "steps": run["steps"],
                    "final_train_loss": run["final_train_loss"],
                    "parameters": run["parameters"],
                    "wall_s": run["wall_s"],
                    "cpu_s": run["cpu_s"],
                },
                "eval_files": eval_file_records,
                "raw_completions_file": raw_name,
                "raw_completions_sha256": raw_sha,
            }
            (outdir / f"seed{run['seed']}.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
        meta = {"what": "training metadata for v0.7 tabular rows; predictions are in seed*.json",
                "arch": opts.arch, "arm": arm, "train_file": "train-tab.jsonl",
                "train_file_sha256": train_sha, "seeds_sha256": auth["seeds_sha256"],
                "eval_files": eval_file_records, "recipe": RECIPE,
                "torch": torch.__version__, "numpy": np.__version__,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "runs": [{k: v for k, v in r.items() if k not in {"predicted_type_mask", "raw_output_v07_f32_hex"}} for r in runs],
                "effort": ef.done()}
        (outdir / "_training.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return 0

    out = {"what": "Stored predictions of the trained baseline, one cell. "
                   "predicted_type_mask: per benchmark task, in file order, "
                   "bit j set = type `types[j]` predicted.",
           "arch": opts.arch, "train": opts.train,
           "types": [t.value for t in TYPES], "recipe": RECIPE,
           "train_file_sha256": data["files"][f"train_{opts.train}"]["sha256"],
           "benchmark_signature_digest_sha256": gap.committed_digests(),
           "torch": torch.__version__, "numpy": np.__version__,
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "runs": runs, "effort": ef.done()}
    ART.mkdir(parents=True, exist_ok=True)
    (ART / f"runs-{opts.arch}-{opts.train}.json").write_text(
        json.dumps(out, separators=(",", ":")) + "\n")
    return 0


def cmd_aggregate(opts) -> int:
    from plumb_eval import gap, trained
    floors_json = json.loads((ROOT / "docs" / "FLOORS.json").read_text())
    a, b = gap.benchmark_pair(opts.data_dir, expect=gap.committed_digests())
    data = json.loads((ART / "DATA.json").read_text())
    # The committed aggregation is frozen scorer-2 evidence; reproduce it
    # byte-exactly under the explicit compatibility flag.
    rep = trained.aggregate({"0.2": a, "0.3": b}, trained.load_runs(ART),
                            data, floors_json, legacy_vacuous_precision=True)
    text = json.dumps(rep, indent=2) + "\n"
    out = Path(opts.out)
    if opts.check:
        if not out.exists() or out.read_text() != text:
            print(f"STALE: {out} differs from a fresh aggregation", file=sys.stderr)
            return 1
        print(f"OK: {out} matches a fresh aggregation of the stored predictions")
        return 0
    out.write_text(text)
    print(f"wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p = sub.add_parser("train")
    p.add_argument("--arch", choices=("pos", "nopos"), required=True)
    p.add_argument("--train", choices=("fixed", "random"), required=False)
    p.add_argument("--train-file", help="v0.7/authenticated train JSONL; mutually exclusive with --train")
    p.add_argument("--eval-file", nargs="+", default=[],
                   help="v0.7 evaluation JSONL files for --train-file mode; default exactly eval-0.jsonl through eval-4.jsonl beside it")
    p.add_argument("--out-dir", help="required output directory in --train-file mode")
    p.add_argument("--seeds-file", help="authenticated post-freeze v0.7 seeds/data digest artifact required in --train-file mode")
    p.add_argument("--arm", help="arm name written to v0.7 rows; default basename of --out-dir")
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")],
                   default=list(range(10)))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p = sub.add_parser("aggregate")
    p.add_argument("--data-dir", default=None,
                   help="reuse cached benchmark files (verified); default: generate")
    p.add_argument("--out", default=str(ROOT / "docs" / "TRAINED_BASELINE.json"))
    p.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    if opts.cmd == "train" and bool(opts.train) == bool(opts.train_file):
        ap.error("train: pass exactly one of --train {fixed,random} or --train-file")
    return {"data": cmd_data, "train": cmd_train, "aggregate": cmd_aggregate}[opts.cmd](opts)


if __name__ == "__main__":
    raise SystemExit(main())
