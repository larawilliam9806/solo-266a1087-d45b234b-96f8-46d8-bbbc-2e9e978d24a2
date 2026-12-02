#!/usr/bin/env python3
"""Callable example for the weight-change analysis API.

Two ways to run the same curated batch (``examples/weight_change_analysis.json``):

1. Against a running service started with Docker Compose / uvicorn::

       python scripts/analyze_weight_changes.py --base-url http://127.0.0.1:8000

2. Fully offline, replaying the payload with the shipped weights in-process
   (no server, no decoding re-run)::

       python scripts/analyze_weight_changes.py

The script prints the verdict matrix and the key round-level evidence, and
can save the full JSON response with ``--output``.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_PAYLOAD = REPO_ROOT / "examples" / "weight_change_analysis.json"

CLASS_ZH = {
    "full_reuse": "完整沿用",
    "reuse_with_completion": "沿用补全",
    "rerun_required": "需重跑",
    "invalid": "记录无效",
}


def _post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_http(base_url: str, payload: dict) -> dict:
    return _post_json(
        base_url.rstrip("/") + "/v1/weight-change-analysis", payload
    )


def run_offline(payload: dict) -> dict:
    from app.impact import analyze_batch
    from app.models import load_models

    draft, target = load_models(REPO_ROOT / "weights")
    return analyze_batch(payload, draft, target)


def print_report(result: dict) -> None:
    summary = result["summary"]
    print("=" * 78)
    print(f"analysis_id={result['analysis_id']}  method={result['method']}")
    w = result["weights"]
    print(
        "online weights sha256: "
        f"draft={w['draft_sha256'][:16]}… target={w['target_sha256'][:16]}… "
        f"unchanged={w['online_weights_unchanged']}"
    )
    print(
        f"records={summary['num_records']}  change_sets={summary['num_change_sets']}  "
        f"verdicts={summary['total_verdicts']}"
    )
    print("counts: " + "  ".join(f"{CLASS_ZH[k]}={v}" for k, v in summary["counts"].items()))
    if summary["invalid_record_ids"]:
        print("invalid records: " + ", ".join(str(r) for r in summary["invalid_record_ids"]))
    print("=" * 78)

    record_ids = [r["record_id"] or f"#{i}" for i, r in enumerate(result["records"])]
    header = f"{'change_set':38s} | " + " | ".join(f"{rid:>26s}" for rid in record_ids)
    print(header)
    print("-" * len(header))
    for cs in result["change_sets"]:
        cells = []
        for v in cs["results"]:
            code = v["classification"]
            mark = {
                "full_reuse": "FULL 完整沿用",
                "reuse_with_completion": "COMP 沿用补全",
                "rerun_required": "RERUN 需重跑",
                "invalid": "INVALID 无效",
            }[code]
            rnd = v["earliest_affected_round_index"]
            if rnd is not None:
                mark += f"@r{rnd}"
            cells.append(f"{mark:>26s}")
        print(f"{cs['change_set_id']:38s} | " + " | ".join(cells))

    print("\n关键轮次证据（每条非 FULL 判定的第一条影响）：")
    for cs in result["change_sets"]:
        for v in cs["results"]:
            if v["classification"] == "full_reuse":
                continue
            rid = v["record_id"] or "?"
            tag = f"[{cs['change_set_id']} x {rid}] {CLASS_ZH[v['classification']]}"
            if v["classification"] == "invalid":
                print(f"  {tag}\n    原因: {'; '.join(v['invalid_reasons'])}")
                continue
            if v["earliest_affected_round_index"] is not None:
                print(
                    f"  {tag}  最早受影响轮次 round_index="
                    f"{v['earliest_affected_round_index']}（第 "
                    f"{v['earliest_affected_round_number']} 轮）"
                )
            for imp in v["round_impacts"][:2]:
                for ch in imp["field_changes"]:
                    old = json.dumps(ch["old"], ensure_ascii=False)
                    new = json.dumps(ch["new"], ensure_ascii=False)
                    if len(old) > 40:
                        old = old[:37] + "…"
                    if len(new) > 40:
                        new = new[:37] + "…"
                    print(
                        f"    r{imp['round_index']} field {ch['field']}: "
                        f"{old} -> {new}"
                    )
                for pc in imp["prediction_changes"]:
                    print(
                        f"    r{imp['round_index']} pred@{pc['position']} "
                        f"ctx={pc['context']}: {pc['old_prediction']} -> "
                        f"{pc['new_prediction']}  usage={pc['usage']}"
                    )
            if v["rerun_reason"]:
                print(f"    -> {v['rerun_reason']}")
            if v["completion"]:
                cr = v["completion"]["counterfactual_response"]
                print(
                    f"    -> 补全反事实轨迹 {cr['num_target_model_calls']} 轮 / "
                    f"核验 {cr['total_verified_positions']} 位；"
                    f"原 token 序列沿用（{cr['num_tokens']} tokens, {cr['stop_reason']}）"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, default=DEFAULT_PAYLOAD,
                        help="analysis request JSON (default: examples/weight_change_analysis.json)")
    parser.add_argument("--base-url", default=None,
                        help="service base URL, e.g. http://127.0.0.1:8000; "
                             "when omitted the engine runs in-process offline")
    parser.add_argument("--output", type=Path, default=None,
                        help="write the full JSON response to this path")
    args = parser.parse_args()

    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    if args.base_url:
        print(f"POST {args.base_url}/v1/weight-change-analysis  (payload={args.payload})")
        result = run_http(args.base_url, payload)
    else:
        print(f"Offline replay with shipped weights (payload={args.payload})")
        result = run_offline(payload)

    print_report(result)
    if args.output:
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nFull response written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
