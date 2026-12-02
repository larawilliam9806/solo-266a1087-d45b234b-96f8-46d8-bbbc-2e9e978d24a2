"""Tests for the record-based weight-change analysis API.

Covers the reuse triage semantics from the task:

* ``full_reuse`` / ``reuse_with_completion`` / ``rerun_required`` /
  ``invalid`` classification per change-set x record;
* earliest affected round reporting;
* draft changes matter even when the drafted token is later rejected;
* target changes confined to unused verification predictions (discarded
  positions after divergence, unemitted bonus at EOS / length cap) keep the
  original response reusable and produce a completion artifact;
* incomplete / non-reconstructable records are flagged invalid;
* the engine's verdicts and completion traces agree with a real
  counterfactual ``speculative_decode`` run on patched tables (the endpoint
  itself never does this re-run -- the oracle is test-only).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.decoding import speculative_decode
from app.impact import (
    CLASS_FULL_REUSE,
    CLASS_INVALID,
    CLASS_RERUN_REQUIRED,
    CLASS_REUSE_COMPLETED,
    analyze_batch,
    analyze_one,
    normalize_change_set,
    _replay_record,
)
from app.main import app
from app.models import (
    BOS_ID,
    EOS_ID,
    VOCAB_SIZE,
    DraftModel,
    TargetModel,
    build_tables,
    table_sha256,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_PAYLOAD = REPO_ROOT / "examples" / "weight_change_analysis.json"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def models() -> tuple[DraftModel, TargetModel]:
    draft_table, target_table = build_tables()
    return DraftModel(table=draft_table), TargetModel(table=target_table)


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def make_record(
    models: tuple[DraftModel, TargetModel],
    record_id: str,
    prompt: list[int],
    max_new_tokens: int,
    gamma: int,
) -> dict:
    draft, target = models
    result = speculative_decode(draft, target, prompt, max_new_tokens, gamma)
    return {
        "record_id": record_id,
        "request": {
            "prompt_token_ids": prompt,
            "max_new_tokens": max_new_tokens,
            "max_positions_per_round": gamma,
        },
        "response": {
            "token_ids": result.token_ids,
            "num_tokens": len(result.token_ids),
            "stop_reason": result.stop_reason,
            "num_target_model_calls": result.num_target_model_calls,
            "total_verified_positions": result.total_verified_positions,
            "num_draft_model_calls": result.num_draft_model_calls,
            "rounds": [
                {
                    "round_index": r.round_index,
                    "drafted_token_ids": r.drafted_token_ids,
                    "num_accepted": r.num_accepted,
                    "appended_token_ids": r.appended_token_ids,
                    "verified_positions": r.verified_positions,
                }
                for r in result.rounds
            ],
        },
    }


# The two deterministic README walk records (fixed seed weights):
#   A: prompt=[0], cap=32, gamma=4 -> EOS at 15 tokens, 4 rounds,
#      round0 mid divergence; round3 drafts [27,62,64] ending in EOS.
#   B: prompt=[0,1], cap=12, gamma=4 -> length cap at 12 tokens, 3 rounds,
#      last round k=2 with no bonus room.
@pytest.fixture(scope="module")
def records_ab(models):
    return (
        make_record(models, "rec-eos", [0], 32, 4),
        make_record(models, "rec-cap", [0, 1], 12, 4),
    )


def analyze(records, change_sets, models):
    draft, target = models
    return analyze_batch(
        {"records": records, "change_sets": change_sets}, draft, target
    )


def verdict_of(result: dict, set_id: str, record_id: str) -> dict:
    cs = next(c for c in result["change_sets"] if c["change_set_id"] == set_id)
    return next(v for v in cs["results"] if v["record_id"] == record_id)


# ---------------------------------------------------------------------------
# 1. End-to-end API shape and HTTP validation
# ---------------------------------------------------------------------------


def test_analysis_endpoint_happy_path(client, records_ab):
    payload = {
        "records": list(records_ab),
        "change_sets": [
            {"change_set_id": "s1", "table": "draft",
             "entries": [{"context": [60], "new_token_id": 3}]}
        ],
    }
    resp = client.post("/v1/weight-change-analysis", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["summary"]["num_records"] == 2
    assert body["summary"]["num_change_sets"] == 1
    assert body["summary"]["total_verdicts"] == 2
    assert set(body["summary"]["counts"]) == {
        CLASS_FULL_REUSE,
        CLASS_REUSE_COMPLETED,
        CLASS_RERUN_REQUIRED,
        CLASS_INVALID,
    }
    assert body["weights"]["online_weights_unchanged"] is True
    assert len(body["weights"]["draft_sha256"]) == 64
    assert body["matrix"]["s1"]["rec-eos"] == CLASS_FULL_REUSE
    # alias route works too
    alias = client.post("/v1/weight-impact-analysis", json=payload)
    assert alias.status_code == 200


def test_analysis_openapi_includes_endpoint(client):
    spec = client.get("/openapi.json").json()
    assert "/v1/weight-change-analysis" in spec["paths"]
    operation = spec["paths"]["/v1/weight-change-analysis"]["post"]
    assert operation["summary"] == "按拟改表项判定留存试跑记录的沿用级别"
    # The short alias is registered and callable but hidden from the schema.
    assert "/v1/weight-impact-analysis" not in spec["paths"]
    alias = client.post(
        "/v1/weight-impact-analysis",
        json={
            "records": [
                make_record(
                    (app.state.draft, app.state.target), "alias", [1], 2, 2
                )
            ],
            "change_sets": [
                {"change_set_id": "c", "table": "draft",
                 "entries": [{"context": [1], "new_token_id": 2}]}
            ],
        },
    )
    assert alias.status_code == 200


@pytest.mark.parametrize(
    "payload",
    [
        {"records": [], "change_sets": [{"change_set_id": "c", "table": "draft",
                                         "entries": [{"context": [1], "new_token_id": 2}]}]},
        {"records": [{"prompt_token_ids": [1], "max_new_tokens": 2,
                      "max_positions_per_round": 2}],
         "change_sets": []},
        {"records": [], "change_sets": []},
        {"records": [{"record_id": "r",
                      "request": {"prompt_token_ids": [1], "max_new_tokens": 2,
                                  "max_positions_per_round": 2},
                      "response": {"token_ids": [], "num_tokens": 0,
                                   "stop_reason": "max_new_tokens",
                                   "num_target_model_calls": 0,
                                   "total_verified_positions": 0,
                                   "num_draft_model_calls": 0, "rounds": []}}],
         "change_sets": [{"change_set_id": "c", "table": "xxx",
                          "entries": [{"context": [1], "new_token_id": 2}]}]},
        # target entry needs a 2-token context
        {"records": [{"record_id": "r",
                      "request": {"prompt_token_ids": [1], "max_new_tokens": 2,
                                  "max_positions_per_round": 2},
                      "response": {"token_ids": [3], "num_tokens": 1,
                                   "stop_reason": "max_new_tokens",
                                   "num_target_model_calls": 1,
                                   "total_verified_positions": 1,
                                   "num_draft_model_calls": 1,
                                   "rounds": [{"round_index": 0,
                                               "drafted_token_ids": [3],
                                               "num_accepted": 1,
                                               "appended_token_ids": [3],
                                               "verified_positions": 1}]}}],
         "change_sets": [{"change_set_id": "c", "table": "target",
                          "entries": [{"context": [1], "new_token_id": 2}]}]},
        # new token out of generatable range (BOS=65 is not a table value)
        {"records": [{"record_id": "r",
                      "request": {"prompt_token_ids": [1], "max_new_tokens": 2,
                                  "max_positions_per_round": 2},
                      "response": {"token_ids": [3], "num_tokens": 1,
                                   "stop_reason": "max_new_tokens",
                                   "num_target_model_calls": 1,
                                   "total_verified_positions": 1,
                                   "num_draft_model_calls": 1,
                                   "rounds": [{"round_index": 0,
                                               "drafted_token_ids": [3],
                                               "num_accepted": 1,
                                               "appended_token_ids": [3],
                                               "verified_positions": 1}]}}],
         "change_sets": [{"change_set_id": "c", "table": "draft",
                          "entries": [{"context": [1], "new_token_id": 65}]}]},
    ],
)
def test_analysis_request_validation_errors(client, payload):
    resp = client.post("/v1/weight-change-analysis", json=payload)
    assert resp.status_code == 422, resp.text


def test_compact_changes_and_nested_request_via_api(client, records_ab):
    """Compact ``changes`` mapping and nested ``request`` are accepted."""
    payload = {
        "records": [records_ab[0]],
        "change_sets": [
            {"change_set_id": "compact-target", "table": "target",
             "changes": {"22,45": 62}},
            {"change_set_id": "compact-draft", "table": "draft",
             "changes": {"45": 30}},
        ],
    }
    resp = client.post("/v1/weight-change-analysis", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert verdict_of(body, "compact-target", "rec-eos")["classification"] == \
        CLASS_REUSE_COMPLETED
    assert verdict_of(body, "compact-draft", "rec-eos")["classification"] == \
        CLASS_REUSE_COMPLETED


def test_alternative_payload_key_spellings(client, records_ab):
    """Natural alternative field names (proposals/id/model/new_token) work."""
    payload = {
        "batch": [records_ab[0]],
        "proposals": [
            {
                "id": "alt-target",
                "model": "target-trigram",
                "patches": [{"context": [22, 45], "new_token": 62}],
            },
            {
                "name": "alt-draft",
                "table_name": "draft_bigram",
                "items": [{"context_token_id": 45, "value": 30}],
            },
        ],
    }
    for path in (
        "/v1/weight-change-analysis",
        "/v1/analyze-weight-changes",
    ):
        resp = client.post(path, json=payload)
        assert resp.status_code == 200, (path, resp.text)
        body = resp.json()
        assert verdict_of(body, "alt-target", "rec-eos")["classification"] == \
            CLASS_REUSE_COMPLETED
        assert verdict_of(body, "alt-draft", "rec-eos")["classification"] == \
            CLASS_REUSE_COMPLETED


# ---------------------------------------------------------------------------
# 2. The four reuse outcomes on the deterministic records
# ---------------------------------------------------------------------------


def test_full_reuse_when_patch_has_no_footprint(models, records_ab):
    result = analyze(
        records_ab,
        [{"change_set_id": "unvisited-draft", "table": "draft",
          "entries": [{"context": [60], "new_token_id": 3}]}],
        models,
    )
    for rid in ("rec-eos", "rec-cap"):
        v = verdict_of(result, "unvisited-draft", rid)
        assert v["classification"] == CLASS_FULL_REUSE
        assert v["classification_zh"] == "完整沿用"
        assert v["would_change_response"] is False
        assert v["earliest_affected_round_index"] is None
        assert v["round_impacts"] == []
        assert v["completion"] is None
        assert v["entry_effects"][0]["appears_in_recorded_trajectory"] is False


def test_target_unused_after_divergence_is_completion(models, records_ab):
    """T[22,45] feeds r0 preds[3] (a discarded post-divergence position)."""
    result = analyze(
        records_ab,
        [{"change_set_id": "unused-div", "table": "target",
          "entries": [{"context": [22, 45], "new_token_id": 62}]}],
        models,
    )
    v = verdict_of(result, "unused-div", "rec-eos")
    assert v["classification"] == CLASS_REUSE_COMPLETED
    assert v["classification_zh"] == "沿用补全"
    assert v["earliest_affected_round_index"] == 0
    assert v["earliest_affected_round_number"] == 1
    # The stored response fields (round traces/metrics) are untouched: the
    # changed prediction was never read by the accept rule.
    assert v["would_change_response"] is False
    assert v["earliest_response_change_round_index"] is None
    imp = v["round_impacts"][0]
    assert imp["round_index"] == 0
    assert imp["emitted_chunk_changed"] is False
    pc = imp["prediction_changes"][0]
    assert pc["position"] == 3
    assert pc["context"] == [22, 45]
    assert (pc["old_prediction"], pc["new_prediction"]) == (63, 62)
    assert pc["usage"] == "unused_after_divergence"
    # Completion echoes the original reusable sequence and identical rounds.
    comp = v["completion"]
    rec_a = records_ab[0]["response"]
    assert comp["reused_token_ids"] == rec_a["token_ids"]
    assert comp["counterfactual_response"]["token_ids"] == rec_a["token_ids"]
    assert comp["counterfactual_rounds"] == [
        {
            "round_index": r["round_index"],
            "drafted_token_ids": r["drafted_token_ids"],
            "num_accepted": r["num_accepted"],
            "appended_token_ids": r["appended_token_ids"],
            "verified_positions": r["verified_positions"],
        }
        for r in rec_a["rounds"]
    ]
    # The same cell is never consulted by the cap record -> full reuse there.
    assert verdict_of(result, "unused-div", "rec-cap")["classification"] == \
        CLASS_FULL_REUSE


def test_target_unemitted_bonus_at_length_cap(models, records_ab):
    """T[27,62] feeds the cap record's un-emitted bonus preds[2] at r2."""
    result = analyze(
        records_ab,
        [{"change_set_id": "cap-bonus", "table": "target",
          "entries": [{"context": [27, 62], "new_token_id": 1}]}],
        models,
    )
    v_cap = verdict_of(result, "cap-bonus", "rec-cap")
    assert v_cap["classification"] == CLASS_REUSE_COMPLETED
    assert v_cap["earliest_affected_round_index"] == 2
    pc = v_cap["round_impacts"][0]["prediction_changes"][0]
    assert pc["position"] == 2 and pc["usage"] == "unused_length_cap"
    assert v_cap["completion"]["counterfactual_response"]["token_ids"] == \
        records_ab[1]["response"]["token_ids"]

    # The very same cell is a USED acceptance prediction in the EOS record's
    # round 3 (confirming drafted EOS) -> the response changes -> rerun.
    v_eos = verdict_of(result, "cap-bonus", "rec-eos")
    assert v_eos["classification"] == CLASS_RERUN_REQUIRED
    assert v_eos["earliest_affected_round_index"] == 3
    assert v_eos["earliest_propagation_break_round_index"] == 3
    assert v_eos["would_change_response"] is True
    assert "round_index=3" in v_eos["rerun_reason"]
    break_imp = next(i for i in v_eos["round_impacts"] if i["round_index"] == 3)
    app_change = next(c for c in break_imp["field_changes"]
                      if c["field"] == "appended_token_ids")
    assert app_change["old"] == [27, 62, 64]
    assert app_change["new"] == [27, 62, 1]


def test_target_unemitted_bonus_at_eos_truncation(models, records_ab):
    """T[62,64] feeds r3's bonus EOS dropped by EOS truncation."""
    result = analyze(
        records_ab,
        [{"change_set_id": "eos-bonus", "table": "target",
          "entries": [{"context": [62, 64], "new_token_id": 5}]}],
        models,
    )
    v = verdict_of(result, "eos-bonus", "rec-eos")
    assert v["classification"] == CLASS_REUSE_COMPLETED
    assert v["earliest_affected_round_index"] == 3
    pc = v["round_impacts"][0]["prediction_changes"][0]
    assert pc["context"] == [62, 64]
    assert pc["usage"] == "unused_eos_truncation"
    # The EOS still terminates the round via the accepted drafted EOS.
    assert v["completion"]["counterfactual_response"]["stop_reason"] == "eos"
    assert v["completion"]["counterfactual_rounds"][3]["appended_token_ids"] == \
        [27, 62, 64]


def test_target_used_correction_change_is_rerun_with_earliest_round(models, records_ab):
    """T[0,55] is r0's correction prediction; changing it changes output."""
    result = analyze(
        records_ab,
        [{"change_set_id": "correction", "table": "target",
          "entries": [{"context": [0, 55], "new_token_id": 9}]}],
        models,
    )
    v = verdict_of(result, "correction", "rec-eos")
    assert v["classification"] == CLASS_RERUN_REQUIRED
    assert v["earliest_affected_round_index"] == 0
    assert v["earliest_affected_round_number"] == 1
    assert v["earliest_response_change_round_index"] == 0
    assert v["earliest_propagation_break_round_index"] == 0
    imp = v["round_impacts"][0]
    pc = imp["prediction_changes"][0]
    assert pc["usage"] == "used_correction"
    app_change = next(c for c in imp["field_changes"]
                      if c["field"] == "appended_token_ids")
    assert app_change["old"] == [55, 1] and app_change["new"] == [55, 9]
    assert v["completion"] is None
    # The cap record never visits T[0,55] (its prompt tail is [0,1]).
    assert verdict_of(result, "correction", "rec-cap")["classification"] == \
        CLASS_FULL_REUSE


def test_draft_rejected_tail_still_changes_trajectory_completion(models, records_ab):
    """draft[45] changes r0's last (discarded) candidate; chunk stays equal."""
    result = analyze(
        records_ab,
        [{"change_set_id": "draft-tail", "table": "draft",
          "entries": [{"context": [45], "new_token_id": 30}]}],
        models,
    )
    v = verdict_of(result, "draft-tail", "rec-eos")
    assert v["classification"] == CLASS_REUSE_COMPLETED
    assert v["earliest_affected_round_index"] == 0
    # The stored round trace WOULD differ in a fresh run (drafted list), even
    # though the changed token sits in the discarded tail.
    assert v["would_change_response"] is True
    assert v["earliest_response_change_round_index"] == 0
    imp = v["round_impacts"][0]
    draft_change = next(c for c in imp["field_changes"]
                        if c["field"] == "drafted_token_ids")
    assert draft_change["old"] == [55, 22, 45, 47]
    assert draft_change["new"] == [55, 22, 45, 30]
    assert imp["emitted_chunk_changed"] is False
    assert v["completion"]["counterfactual_rounds"][0]["drafted_token_ids"] == \
        [55, 22, 45, 30]
    assert v["completion"]["counterfactual_rounds"][0]["appended_token_ids"] == [55, 1]


def test_draft_eos_slot_change_completes_with_updated_metrics(models, records_ab):
    """Changing the drafted EOS at r3 makes the walk longer; target restores EOS."""
    result = analyze(
        records_ab,
        [{"change_set_id": "draft-eos", "table": "draft",
          "entries": [{"context": [62], "new_token_id": 5}]}],
        models,
    )
    v = verdict_of(result, "draft-eos", "rec-eos")
    assert v["classification"] == CLASS_REUSE_COMPLETED
    assert v["earliest_affected_round_index"] == 3
    last = v["completion"]["counterfactual_rounds"][3]
    assert last["drafted_token_ids"][:3] == [27, 62, 5]
    assert last["appended_token_ids"] == [27, 62, 64]  # target correction restores EOS
    # One extra candidate position is verified this round -> metrics completed.
    assert v["completion"]["counterfactual_response"]["total_verified_positions"] == 16
    assert v["completion"]["counterfactual_response"]["num_draft_model_calls"] == 16


def test_draft_accepted_first_candidate_breaks_alignment_rerun(models, records_ab):
    """draft[0] changes r0's accepted first token -> round chunks realign."""
    result = analyze(
        records_ab,
        [{"change_set_id": "draft-first", "table": "draft",
          "entries": [{"context": [0], "new_token_id": 9}]}],
        models,
    )
    v = verdict_of(result, "draft-first", "rec-eos")
    assert v["classification"] == CLASS_RERUN_REQUIRED
    assert v["earliest_affected_round_index"] == 0
    assert v["earliest_propagation_break_round_index"] == 0
    imp = v["round_impacts"][0]
    app_change = next(c for c in imp["field_changes"]
                      if c["field"] == "appended_token_ids")
    assert app_change["old"] == [55, 1]
    assert app_change["new"] == [55]
    assert "重跑投机解码" in v["rerun_reason"]


def test_noop_entry_equal_to_current_value_is_full_reuse(models, records_ab):
    result = analyze(
        records_ab,
        [
            {"change_set_id": "noop-draft", "table": "draft",
             "entries": [{"context": [45], "new_token_id": 47}]},
            {"change_set_id": "noop-target", "table": "target",
             "entries": [{"context": [22, 45], "new_token_id": 63}]},
        ],
        models,
    )
    assert verdict_of(result, "noop-draft", "rec-eos")["classification"] == \
        CLASS_FULL_REUSE
    assert verdict_of(result, "noop-target", "rec-eos")["classification"] == \
        CLASS_FULL_REUSE


# ---------------------------------------------------------------------------
# 3. Invalid records
# ---------------------------------------------------------------------------


def _broken_record(kind: str) -> dict:
    draft_t, target_t = build_tables()
    good = make_record(
        (DraftModel(table=draft_t), TargetModel(table=target_t)),
        "broken", [0], 32, 4,
    )
    if kind == "missing_rounds":
        good["record_id"] = "bad-missing"
        good["response"]["rounds"] = []
    elif kind == "concat_mismatch":
        good["record_id"] = "bad-concat"
        # keep only round 0 while claiming the full token sequence
        good["response"]["rounds"] = [good["response"]["rounds"][0]]
    elif kind == "unreplayable":
        good["record_id"] = "bad-unreplay"
        good["response"]["rounds"][0]["appended_token_ids"] = [55, 1, 9]
        good["response"]["token_ids"] = [55, 1, 9]
    return good


@pytest.mark.parametrize("kind", ["missing_rounds", "concat_mismatch", "unreplayable"])
def test_broken_records_flagged_invalid_under_every_set(models, kind):
    broken = _broken_record(kind)
    good = make_record(models, "good", [0, 1], 8, 3)
    payload_records = [good, broken]
    result = analyze(
        payload_records,
        [
            {"change_set_id": "d", "table": "draft",
             "entries": [{"context": [0], "new_token_id": 1}]},
            {"change_set_id": "t", "table": "target",
             "entries": [{"context": [0, 1], "new_token_id": 2}]},
        ],
        models,
    )
    validity = next(r for r in result["records"] if r["record_id"] == broken["record_id"])
    assert validity["valid"] is False
    assert validity["invalid_reasons"]
    assert broken["record_id"] in result["summary"]["invalid_record_ids"]
    for set_id in ("d", "t"):
        v = verdict_of(result, set_id, broken["record_id"])
        assert v["classification"] == CLASS_INVALID
        assert v["classification_zh"] == "记录无效"
        assert v["invalid_reasons"] == validity["invalid_reasons"]
        assert v["round_impacts"] == []
    # the good record is still judged normally in the same batch
    assert verdict_of(result, "d", "good")["classification"] not in (CLASS_INVALID,)


def test_invalid_record_reported_via_api(client):
    resp = client.post(
        "/v1/weight-change-analysis",
        json={
            "records": [_broken_record("missing_rounds")],
            "change_sets": [{"change_set_id": "c", "table": "draft",
                              "entries": [{"context": [1], "new_token_id": 2}]}],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["records"][0]["valid"] is False
    assert body["change_sets"][0]["results"][0]["classification"] == CLASS_INVALID


# ---------------------------------------------------------------------------
# 4. Online weights are never mutated by analysis
# ---------------------------------------------------------------------------


def test_analysis_does_not_mutate_online_weights(client, records_ab):
    draft_before = table_sha256(app.state.draft.table)
    target_before = table_sha256(app.state.target.table)
    payload = {
        "records": list(records_ab),
        "change_sets": [
            {"change_set_id": "big-draft", "table": "draft",
             "entries": [{"context": [i], "new_token_id": (i + 7) % VOCAB_SIZE}
                         for i in range(BOS_ID + 1)]},
            {"change_set_id": "big-target", "table": "target",
             "entries": [{"context": [a, b], "new_token_id": (a + b) % EOS_ID}
                         for a in range(0, 10) for b in range(0, 10)]},
        ],
    }
    resp = client.post("/v1/weight-change-analysis", json=payload)
    assert resp.status_code == 200, resp.text
    assert table_sha256(app.state.draft.table) == draft_before
    assert table_sha256(app.state.target.table) == target_before
    body = resp.json()
    assert body["weights"]["draft_sha256"] == draft_before
    assert body["weights"]["target_sha256"] == target_before


# ---------------------------------------------------------------------------
# 5. Shipped example payload is a valid, branch-covering callable example
# ---------------------------------------------------------------------------


def test_shipped_example_payload_runs_and_covers_all_classes(client):
    payload = json.loads(EXAMPLE_PAYLOAD.read_text(encoding="utf-8"))
    resp = client.post("/v1/weight-change-analysis", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    counts = body["summary"]["counts"]
    assert counts[CLASS_FULL_REUSE] >= 2
    assert counts[CLASS_REUSE_COMPLETED] >= 3
    assert counts[CLASS_RERUN_REQUIRED] >= 1
    assert counts[CLASS_INVALID] >= 1
    # every record in the file is a schema-valid retained record
    assert len(body["records"]) == 3
    # the shell example wrapper references the same file
    wrapper = REPO_ROOT / "examples" / "call_weight_analysis.sh"
    assert wrapper.exists() and "weight_change_analysis.json" in wrapper.read_text()


# ---------------------------------------------------------------------------
# 6. Oracle property test: engine verdicts agree with a real patched decode
#    (test-only re-run; the endpoint/engine never does this)
# ---------------------------------------------------------------------------


def _patched_models(models, cs):
    draft, target = models
    if cs.table == "draft":
        table = draft.table.copy()
        for e in cs.entries:
            table[e.context[0]] = np.uint8(e.new_token_id)
        return DraftModel(table=table), target
    table = target.table.copy()
    for e in cs.entries:
        table[e.context[0], e.context[1]] = np.uint8(e.new_token_id)
    return draft, TargetModel(table=table)


@pytest.mark.parametrize("seed", [101, 202])
def test_verdicts_match_counterfactual_decode_oracle(models, seed):
    rng = random.Random(seed)
    for _ in range(24):
        prompt = [rng.randrange(VOCAB_SIZE) for _ in range(rng.randrange(0, 6))]
        cap = rng.choice([1, 2, 4, 8, 16, 32])
        gamma = rng.choice([1, 2, 4, 8])
        record = make_record(models, "oracle", prompt, cap, gamma)
        rp = _replay_record(record, *models)
        assert rp.valid, rp.reasons

        table_name = rng.choice(["draft", "target"])
        entries = []
        for _ in range(rng.randrange(1, 3)):
            if table_name == "draft":
                ctx = [rng.randrange(BOS_ID + 1)]
                cur = int(models[0].table[ctx[0]])
            else:
                ctx = [rng.randrange(BOS_ID + 1), rng.randrange(BOS_ID + 1)]
                cur = int(models[1].table[ctx[0], ctx[1]])
            new = cur if rng.random() < 0.15 else rng.randrange(EOS_ID + 1)
            entries.append({"context": ctx, "new_token_id": new})
        cs = normalize_change_set(
            {"change_set_id": "oracle-cs", "table": table_name, "entries": entries}
        )
        verdict = analyze_one(rp, cs, *models)

        patched_draft, patched_target = _patched_models(models, cs)
        full = speculative_decode(
            patched_draft, patched_target, prompt, cap, gamma
        )
        orig = speculative_decode(*models, prompt, cap, gamma)
        orig_sig = [
            (r.drafted_token_ids, r.num_accepted, r.appended_token_ids,
             r.verified_positions)
            for r in orig.rounds
        ]
        full_sig = [
            (r.drafted_token_ids, r.num_accepted, r.appended_token_ids,
             r.verified_positions)
            for r in full.rounds
        ]
        first_trace_diff = next(
            (i for i, (o, f) in enumerate(zip(orig_sig, full_sig)) if o != f),
            None,
        )
        first_chunk_diff = next(
            (i for i, (o, f) in enumerate(zip(orig_sig, full_sig))
             if o[2] != f[2]),
            None,
        )
        cls = verdict["classification"]
        if cls == CLASS_FULL_REUSE:
            assert full_sig == orig_sig
            assert first_trace_diff is None
        elif cls == CLASS_REUSE_COMPLETED:
            assert full.token_ids == orig.token_ids
            comp_sig = [
                (c["drafted_token_ids"], c["num_accepted"],
                 c["appended_token_ids"], c["verified_positions"])
                for c in verdict["completion"]["counterfactual_rounds"]
            ]
            assert comp_sig == full_sig
            assert verdict["earliest_response_change_round_index"] == first_trace_diff
            assert first_chunk_diff is None
        else:
            assert cls == CLASS_RERUN_REQUIRED
            bi = verdict["earliest_propagation_break_round_index"]
            assert bi == first_chunk_diff
            assert verdict["earliest_response_change_round_index"] == first_trace_diff
            for i in range(bi):
                assert full_sig[i][2] == orig_sig[i][2]
